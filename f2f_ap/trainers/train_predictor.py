import os
import pathlib
import signal
import sys

project_root = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(project_root / 'third_party'))

import hydra
import lightning
import torch
import wandb
from hydra.core.hydra_config import HydraConfig
from lightning.fabric import Fabric
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from f2f_ap.models import *
from f2f_ap.trainers.dataloader.flow_dataloader import FlowDataset, get_dataloader
from f2f_ap.trainers.utils.logs import BestAvgLoss, MetricLogger, init_wandb
from f2f_ap.trainers.utils.modules import setup_lr_scheduler, setup_optimizer


@hydra.main(config_path=str(project_root / 'configs' / 'predictor'), config_name='flow_transformer', version_base='1.3')
def main(cfg: DictConfig):
    torch.set_float32_matmul_precision('high')
    work_dir = HydraConfig.get().runtime.output_dir
    setup(cfg)
    OmegaConf.save(config=cfg, f=os.path.join(work_dir, 'config.yaml'))

    fabric = Fabric(
        accelerator='cuda',
        devices=list(cfg.train_gpus),
        precision='bf16-mixed' if cfg.mix_precision else None,
        strategy='deepspeed',
    )
    fabric.launch()

    if not cfg.dry and fabric.is_global_zero:
        init_wandb(cfg)

    train_dataset = FlowDataset(lmdb_path=cfg.train_dataset, **cfg.dataset_cfg)
    train_loader = get_dataloader(train_dataset, mode='train', num_workers=cfg.num_workers, batch_size=cfg.batch_size)
    val_dataset = FlowDataset(lmdb_path=cfg.val_dataset, **cfg.dataset_cfg)
    val_loader = get_dataloader(val_dataset, mode='val', num_workers=cfg.num_workers, batch_size=cfg.batch_size * 2)
    val_vis_dataset = FlowDataset(lmdb_path=cfg.val_dataset, **cfg.dataset_cfg)
    val_vis_dataloader = get_dataloader(val_vis_dataset, mode='val', num_workers=1, batch_size=1)

    model_cls = eval(cfg.model_name)
    model = model_cls(**cfg.model_cfg)
    optimizer = setup_optimizer(cfg.optimizer_cfg, model)
    scheduler = setup_lr_scheduler(optimizer, cfg.scheduler_cfg)

    model, optimizer = fabric.setup(model, optimizer)
    train_loader = fabric.setup_dataloaders(train_loader)

    model.mark_forward_method('forward_loss')
    model.mark_forward_method('forward_vis')

    metric_logger = MetricLogger(delimiter=' ')
    best_loss_logger = BestAvgLoss(window_size=5)

    for epoch in metric_logger.log_every(range(cfg.epochs), 1, ''):
        scaled_lbd_img = cfg.lbd_img * (1 - epoch / cfg.epochs) + 1
        train_metrics = run_one_epoch(
            fabric, model, train_loader, optimizer,
            lbd_point=cfg.lbd_point,
            lbd_img=scaled_lbd_img,
            p_img=cfg.p_img,
            scheduler=scheduler,
            clip_grad=cfg.clip_grad,
        )
        train_metrics['train/lr'] = optimizer.param_groups[0]['lr']
        metric_logger.update(**train_metrics)

        if not fabric.is_global_zero:
            continue

        try:
            if not cfg.dry:
                wandb.log(train_metrics, step=epoch)
            if epoch % cfg.save_freq == 0:
                val_metrics = evaluate(fabric, model, val_loader, cfg.lbd_point, scaled_lbd_img, cfg.p_img, tag='val')
                metric_logger.update(**val_metrics)
                if best_loss_logger.update_best(val_metrics['val/loss'], epoch):
                    model.save(f'{work_dir}/model_best.ckpt')
                    with open(f'{work_dir}/best_epoch.txt', 'w', encoding='utf-8') as handle:
                        handle.write(f'Best epoch: {epoch}, Best loss: {best_loss_logger.best_loss:.4f}')
                if not cfg.dry:
                    wandb.log(val_metrics, step=epoch)
            if epoch % cfg.val_freq == 0:
                model.save(f'{work_dir}/model_{epoch}.ckpt')
                vis_dict = visualize(fabric, model, val_vis_dataloader)
                if not cfg.dry:
                    wandb.log({
                        'val/reconstruct_flow': wandb.Image(vis_dict['combined_flow_img'], caption=f'epoch {epoch}'),
                        'val/reconstruct_image': wandb.Image(vis_dict['combined_image'], caption=f'epoch {epoch}'),
                        'val/reconstruct_hm': wandb.Image(vis_dict['combined_hm'], caption=f'epoch {epoch}'),
                    }, step=epoch)
        except Exception as exc:
            print('training loop failed', exc)
            os.killpg(0, signal.SIGKILL)
            raise

    if fabric.is_global_zero:
        model.save(f'{work_dir}/model_final.ckpt')
        if not cfg.dry:
            print(f'finished training in {wandb.run.dir}')
            wandb.finish()


def run_one_epoch(fabric, model, dataloader, optimizer, lbd_point, lbd_img, p_img, scheduler=None, clip_grad=1.0):
    full_loss = hm_loss = off_loss = flow_loss = vid_loss = tot_loss = tot_items = 0
    model.train()
    for batch in tqdm(dataloader, desc=f'{fabric.global_rank}-one_epoch'):
        batch = fabric.to_device(batch)
        batch_size = batch['imgs'].shape[0]
        loss, ret_dict = model.forward_loss(
            batch['imgs'],
            coords_begin=batch['coords_begin'],
            pixel_flow=batch['pixel_flow'],
            lbd_point=lbd_point,
            lbd_img=lbd_img,
            p_img=p_img,
        )
        optimizer.zero_grad()
        fabric.backward(loss)
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        optimizer.step()

        full_loss += ret_dict['full_loss']
        hm_loss += ret_dict['hm_loss']
        off_loss += ret_dict['off_loss']
        flow_loss += ret_dict['flow_loss']
        vid_loss += ret_dict['img_loss']
        tot_loss += ret_dict['loss']
        tot_items += batch_size

    if scheduler is not None:
        scheduler.step()

    return {
        'train/flow_com_loss': full_loss / tot_items,
        'train/hm_loss': hm_loss / tot_items,
        'train/off_loss': off_loss / tot_items,
        'train/flow_loss': flow_loss / tot_items,
        'train/vid_loss': vid_loss / tot_items,
        'train/loss': tot_loss / tot_items,
    }


@torch.no_grad()
def evaluate(fabric, model, dataloader, lbd_point, lbd_img, p_img, tag='val'):
    full_loss = hm_loss = off_loss = flow_loss = vid_loss = tot_loss = tot_items = 0
    model.eval()
    for batch in tqdm(dataloader, desc='evaluate'):
        batch = fabric.to_device(batch)
        batch_size = batch['imgs'].shape[0]
        _, ret_dict = model.forward_loss(
            batch['imgs'],
            coords_begin=batch['coords_begin'],
            pixel_flow=batch['pixel_flow'],
            lbd_point=lbd_point,
            lbd_img=lbd_img,
            p_img=p_img,
        )
        full_loss += ret_dict['full_loss']
        hm_loss += ret_dict['hm_loss']
        off_loss += ret_dict['off_loss']
        flow_loss += ret_dict['flow_loss']
        vid_loss += ret_dict['img_loss']
        tot_loss += ret_dict['loss']
        tot_items += batch_size
    return {
        f'{tag}/flow_com_loss': full_loss / tot_items,
        f'{tag}/hm_loss': hm_loss / tot_items,
        f'{tag}/off_loss': off_loss / tot_items,
        f'{tag}/flow_loss': flow_loss / tot_items,
        f'{tag}/vid_loss': vid_loss / tot_items,
        f'{tag}/loss': tot_loss / tot_items,
    }


@torch.no_grad()
def visualize(fabric, model, dataloader):
    model.eval()
    max_len = len(dataloader)
    if max_len < 1:
        raise ValueError('vis_dataloader is empty')
    idx = torch.randint(0, min(400, max_len), (1,)).item()
    for batch_idx, batch in enumerate(dataloader):
        if batch_idx != idx:
            continue
        batch = fabric.to_device(batch)
        return model.forward_vis(batch['imgs'], coords_begin=batch['coords_begin'], pixel_flow=batch['pixel_flow'], p_img=0)
    raise RuntimeError('Failed to sample a visualization batch')


def setup(cfg):
    import warnings
    warnings.simplefilter('ignore')
    lightning.seed_everything(cfg.seed)


if __name__ == '__main__':
    main()
