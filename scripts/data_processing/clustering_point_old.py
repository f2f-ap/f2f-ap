import argparse
from pathlib import Path

import numpy as np
import torch
import tqdm
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans


def match_points_hungarian(prev_points: np.ndarray, curr_points: np.ndarray) -> np.ndarray:
    cost = ((prev_points[:, None, :] - curr_points[None, :, :]) ** 2).sum(axis=2)
    _, col_ind = linear_sum_assignment(cost)
    return curr_points[col_ind]


def extract_track_centers(mask: np.ndarray, num_tracks: int, max_points_per_frame: int, previous_centers):
    y, x = np.where(mask > 0)
    if len(x) < num_tracks:
        return previous_centers
    coords = np.stack([x, y], axis=1)
    if len(coords) > max_points_per_frame:
        indices = np.random.choice(len(coords), max_points_per_frame, replace=False)
        coords = coords[indices]
    if previous_centers is not None:
        kmeans = KMeans(n_clusters=num_tracks, n_init=1, random_state=0, max_iter=50, init=previous_centers)
    else:
        kmeans = KMeans(n_clusters=num_tracks, n_init=10, random_state=0, max_iter=50)
    centers = kmeans.fit(coords).cluster_centers_.astype(np.float32)
    if previous_centers is not None:
        centers = match_points_hungarian(previous_centers, centers)
    return centers


def process_sequence(mask_dir: Path, output_path: Path, num_tracks: int, max_points_per_frame: int) -> None:
    previous_centers = None
    tracks = []
    for mask_file in tqdm.tqdm(sorted(mask_dir.glob('*.npy')), desc=mask_dir.parent.name, leave=False):
        mask = np.load(mask_file)
        mask = np.squeeze(mask).astype(np.float32)
        centers = extract_track_centers(mask, num_tracks, max_points_per_frame, previous_centers)
        if centers is None:
            continue
        previous_centers = centers
        tracks.append(torch.tensor(centers, dtype=torch.float32))
    if not tracks:
        raise RuntimeError(f'No valid masks were found in {mask_dir}')
    track_tensor = torch.stack(tracks, dim=0).unsqueeze(0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'pred_tracks': track_tensor}, output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description='Cluster segmentation masks into 2D point tracks.')
    parser.add_argument('--segment-root', required=True, help='Root directory containing per-episode segmentation folders.')
    parser.add_argument('--output-root', required=True, help='Directory to save generated point-track files.')
    parser.add_argument('--mask-dir-name', default='masks', help='Name of the mask folder inside each episode directory.')
    parser.add_argument('--num-tracks', type=int, default=4, help='Number of tracked points per frame.')
    parser.add_argument('--max-points-per-frame', type=int, default=10000, help='Maximum number of mask pixels used by KMeans.')
    parser.add_argument('--skip-pattern', default='gripper', help='Skip directories whose name contains this substring.')
    args = parser.parse_args()

    segment_root = Path(args.segment_root)
    output_root = Path(args.output_root)
    for episode_dir in tqdm.tqdm([d for d in sorted(segment_root.iterdir()) if d.is_dir()], desc='episodes'):
        if args.skip_pattern and args.skip_pattern in episode_dir.name:
            continue
        mask_dir = episode_dir / args.mask_dir_name
        if not mask_dir.exists():
            continue
        process_sequence(mask_dir, output_root / episode_dir.name / 'tracks.pt', args.num_tracks, args.max_points_per_frame)
        print(f'Saved tracks for {episode_dir.name}')


if __name__ == '__main__':
    main()
