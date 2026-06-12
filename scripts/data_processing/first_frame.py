import argparse
import shutil
from pathlib import Path

SKIP_FOLDERS = {'first_frame', 'gripper_calibration'}


def copy_first_frames(source_dir: Path, output_dir: Path) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    processed = 0
    for item in sorted(source_dir.iterdir()):
        if not item.is_dir() or item.name in SKIP_FOLDERS:
            continue
        frames = sorted([path for path in item.iterdir() if path.is_file()])
        if not frames:
            continue
        target_name = f'{item.name}_1{frames[0].suffix.lower()}'
        shutil.copy2(frames[0], output_dir / target_name)
        processed += 1
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description='Collect the first frame from each episode folder.')
    parser.add_argument('--source-dir', required=True, help='Directory that contains per-episode image folders.')
    parser.add_argument('--output-dir', default=None, help='Output directory. Defaults to <source-dir>/first_frame.')
    args = parser.parse_args()

    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir) if args.output_dir else source_dir / 'first_frame'
    processed = copy_first_frames(source_dir, output_dir)
    print(f'Copied {processed} first-frame images to {output_dir}')


if __name__ == '__main__':
    main()
