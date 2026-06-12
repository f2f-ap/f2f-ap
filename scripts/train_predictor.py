import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description='Launch flow predictor training.')
    parser.add_argument('--train-dataset', required=True, help='Path to the training LMDB dataset.')
    parser.add_argument('--val-dataset', required=True, help='Path to the validation LMDB dataset.')
    parser.add_argument('--epochs', type=int, default=301, help='Number of training epochs.')
    parser.add_argument('--gpus', default='0', help="Comma-separated GPU ids, for example '0,1'.")
    parser.add_argument('--config-name', default='flow_transformer', help='Hydra config name.')
    parser.add_argument('overrides', nargs=argparse.REMAINDER, help='Additional Hydra overrides passed to the trainer.')
    args = parser.parse_args()

    gpu_ids = [gpu.strip() for gpu in args.gpus.split(',') if gpu.strip()]
    cmd = [
        sys.executable,
        '-m',
        'f2f_ap.trainers.train_predictor',
        f'--config-name={args.config_name}',
        f'train_gpus=[{",".join(gpu_ids)}]',
        f'experiment={args.config_name}',
        f'epochs={args.epochs}',
        f'train_dataset={Path(args.train_dataset)}',
        f'val_dataset={Path(args.val_dataset)}',
    ]
    cmd.extend(args.overrides)
    print(' '.join(cmd))
    subprocess.run(cmd, check=True, cwd=project_root)


if __name__ == '__main__':
    main()
