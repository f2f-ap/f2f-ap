import argparse
import os
import socket
import subprocess
from pathlib import Path


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('', 0))
        return sock.getsockname()[1]


def normalize_worker_overrides(overrides):
    """Keep PyTorch DataLoader overrides valid for single-process smoke tests."""
    normalized = list(overrides)
    override_keys = {item.split('=', 1)[0] for item in normalized if '=' in item}
    if 'dataloader.num_workers=0' in normalized and 'dataloader.persistent_workers' not in override_keys:
        normalized.append('dataloader.persistent_workers=false')
    if 'val_dataloader.num_workers=0' in normalized and 'val_dataloader.persistent_workers' not in override_keys:
        normalized.append('val_dataloader.persistent_workers=false')
    return normalized


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description='Launch policy training with accelerate.')
    parser.add_argument('--dataset-path', required=True, help='Path to the UMI zarr dataset.')
    parser.add_argument('--gpus', default='0', help='Comma-separated GPU ids.')
    parser.add_argument('--num-processes', type=int, default=1, help='Number of accelerate processes.')
    parser.add_argument('--config-name', default='train_diffusion_unet_timm_umi_workspace', help='Hydra config name.')
    parser.add_argument('overrides', nargs=argparse.REMAINDER, help='Additional Hydra overrides passed to the trainer.')
    args = parser.parse_args()

    port = find_free_port()
    cmd = [
        'accelerate', 'launch',
        '--num_processes', str(args.num_processes),
        '--main_process_port', str(port),
        '-m', 'f2f_ap.trainers.train_policy',
        f'--config-name={args.config_name}',
        f'task.dataset_path={Path(args.dataset_path)}',
    ]
    cmd.extend(normalize_worker_overrides(args.overrides))
    env = dict(os.environ)
    env['CUDA_VISIBLE_DEVICES'] = args.gpus
    print(' '.join(cmd))
    subprocess.run(cmd, check=True, cwd=project_root, env=env)


if __name__ == '__main__':
    main()
