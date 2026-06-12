#!/usr/bin/env python3
"""Downsample images in a directory tree in place."""

import argparse
from pathlib import Path

from PIL import Image

VALID_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}


def downsample_image(image_path: Path, factor: int) -> bool:
    try:
        with Image.open(image_path) as image:
            width, height = image.size
            new_size = (max(1, width // factor), max(1, height // factor))
            resized = image.resize(new_size, Image.Resampling.LANCZOS)
            resized.save(image_path)
        return True
    except Exception as exc:
        print(f'Failed to process {image_path}: {exc}')
        return False


def collect_images(root_path: Path, recursive: bool) -> list[Path]:
    iterator = root_path.rglob('*') if recursive else root_path.iterdir()
    return sorted([path for path in iterator if path.is_file() and path.suffix.lower() in VALID_EXTENSIONS])


def main() -> None:
    parser = argparse.ArgumentParser(description='Downsample image files in place.')
    parser.add_argument('path', help='Directory containing images.')
    parser.add_argument('--factor', type=int, default=2, help='Downsampling factor.')
    parser.add_argument('--recursive', action='store_true', help='Process subdirectories recursively.')
    args = parser.parse_args()

    root_path = Path(args.path)
    image_paths = collect_images(root_path, args.recursive)
    if not image_paths:
        print(f'No images found in {root_path}')
        return

    success = sum(downsample_image(path, args.factor) for path in image_paths)
    print(f'Processed {success}/{len(image_paths)} images.')


if __name__ == '__main__':
    main()
