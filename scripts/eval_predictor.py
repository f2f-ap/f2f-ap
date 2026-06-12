import argparse
import glob
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "third_party"))


def load_image_window(img_paths, transform):
    """Load a fixed-length image window as a tensor with shape (1, T, 3, H, W)."""
    imgs = []
    for path in img_paths:
        img = Image.open(path).convert("RGB")
        imgs.append(np.array(transform(img)))

    video = np.stack(imgs, axis=0)
    video = torch.from_numpy(video).float() / 255.0
    return video.permute(0, 3, 1, 2).unsqueeze(0)


def overlay_heatmap_pip(base_img_bgr, heatmap_tensor, pip_scale=0.3, margin=10):
    """Overlay the predicted heatmap as a picture-in-picture panel."""
    heatmap = heatmap_tensor.detach().cpu().float().numpy().squeeze()
    if heatmap.ndim == 3:
        heatmap = np.max(heatmap, axis=0)

    heatmap_uint8 = np.clip(heatmap * 255, 0, 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    height, width = base_img_bgr.shape[:2]
    pip_w = int(width * pip_scale)
    pip_h = int(height * pip_scale)
    heatmap_resized = cv2.resize(heatmap_color, (pip_w, pip_h), interpolation=cv2.INTER_NEAREST)

    y1, y2 = margin, margin + pip_h
    x1, x2 = margin, margin + pip_w
    base_img_bgr[y1:y2, x1:x2] = heatmap_resized
    cv2.rectangle(base_img_bgr, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (255, 255, 255), 2)
    return base_img_bgr


def main():
    parser = argparse.ArgumentParser(description="Run the flow predictor on an image sequence.")
    parser.add_argument("--img_dir", type=str, default="data/mini_demo/predictor/images", help="Input image directory.")
    parser.add_argument("--output", type=str, default="outputs/predictor_eval/flow_output_with_hm.mp4", help="Output video path.")
    parser.add_argument("--load_path", type=str, default="outputs/flow_predictor/model_best.ckpt", help="Model checkpoint path.")
    parser.add_argument("--config_path", type=str, default="configs/predictor/flow_transformer.yaml", help="Predictor config path.")
    parser.add_argument("--fps", type=int, default=30, help="Output video FPS.")
    parser.add_argument("--interval", type=int, default=1, help="Frame interval inside each input window.")
    parser.add_argument("--stride", type=int, default=1, help="Sliding-window stride.")
    args = parser.parse_args()

    global cv2, np, torch, T, OmegaConf, Image, tqdm
    import cv2
    import numpy as np
    import torch
    import torchvision.transforms as T
    from omegaconf import OmegaConf
    from PIL import Image
    from tqdm import tqdm
    import datetime

    from f2f_ap.models.dynamic_predictor import FlowTransformer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = OmegaConf.load(args.config_path)
    try:
        OmegaConf.register_new_resolver("now", lambda pattern: datetime.datetime.now().strftime(pattern))
    except ValueError:
        pass
    OmegaConf.update(cfg, "experiment", "eval", force_add=True)
    model_cfg = OmegaConf.create(OmegaConf.to_container(cfg.model_cfg, resolve=True))

    print("Initializing FlowTransformer...")
    model = FlowTransformer(**model_cfg)
    if args.load_path:
        model.load(args.load_path)
        print(f"Loaded model from {args.load_path}")

    model = model.to(device)
    model.eval()

    image_patterns = ["*.jpg", "*.jpeg", "*.png", "*.bmp"]
    all_img_paths = []
    for pattern in image_patterns:
        all_img_paths.extend(glob.glob(os.path.join(args.img_dir, pattern)))
    all_img_paths = sorted(all_img_paths)
    total_imgs = len(all_img_paths)
    print(f"Found {total_imgs} images in {args.img_dir}")

    window_size = int(cfg.frame_stack)
    required_seq_len = (window_size - 1) * args.interval + 1
    if total_imgs < required_seq_len:
        raise ValueError(f"Need at least {required_seq_len} images, found {total_imgs}")

    transform = T.Compose([
        T.CenterCrop(768),
        T.Resize((cfg.img_size, cfg.img_size)),
    ])

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out_video = cv2.VideoWriter(str(output_path), fourcc, args.fps, (cfg.img_size, cfg.img_size))

    print(f"Running predictor demo. Output FPS: {args.fps}")
    with torch.no_grad():
        for start_idx in tqdm(range(0, total_imgs - required_seq_len + 1, args.stride)):
            window_paths = [all_img_paths[start_idx + i * args.interval] for i in range(window_size)]
            vid_tensor = load_image_window(window_paths, transform).to(device)

            out_vid, heatmap = model.reconstruct_heatmap(vid_tensor)
            out_img = out_vid[0].permute(1, 2, 0).cpu().numpy()
            out_img = (np.clip(out_img, 0, 1) * 255).astype(np.uint8)
            out_img_bgr = cv2.cvtColor(out_img, cv2.COLOR_RGB2BGR)
            final_frame = overlay_heatmap_pip(out_img_bgr, heatmap, pip_scale=0.3)
            out_video.write(final_frame)

    out_video.release()
    print(f"Successfully saved output video to {output_path}")


if __name__ == "__main__":
    main()
