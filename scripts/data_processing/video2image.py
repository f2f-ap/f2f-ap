import argparse
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np

from cv_util import draw_predefined_mask

TAG = [
    np.array([[985.4877, 1494.3782], [1097.2227, 1513.9547], [1067.1509, 1589.2843], [944.035, 1563.7072]], dtype=np.float32),
    np.array([[1607.1508, 1514.4751], [1715.269, 1492.9438], [1759.4296, 1559.8016], [1641.5826, 1588.7681]], dtype=np.float32),
]


def extract_frames(video_path, output_dir, target_fps=60, use_jpeg=False):
    """Extract frames from a video at the requested frame rate."""
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: failed to open video {video_path}")
        return

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Source FPS: {original_fps:.2f}")
    print(f"Total frames: {total_frames}")

    save_every_frame = target_fps <= 0 or abs(target_fps - original_fps) < 0.001
    if save_every_frame:
        print("Extracting every frame.")

    if use_jpeg:
        file_ext = ".jpg"
        compress_params = [cv2.IMWRITE_JPEG_QUALITY, 95]
    else:
        file_ext = ".png"
        compress_params = []

    frame_count = 0
    output_frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if save_every_frame:
            should_save = True
        else:
            step = original_fps / target_fps
            current_target_idx = int(output_frame_count * step)
            should_save = frame_count == current_target_idx

        if should_save:
            img = draw_predefined_mask(frame, color=(0, 0, 0), mirror=True, gripper=True, finger=False)
            frame_filename = os.path.join(output_dir, f"{output_frame_count + 1:04d}{file_ext}")
            cv2.imwrite(frame_filename, img, compress_params)
            output_frame_count += 1

            if output_frame_count % 100 == 0:
                print(f"Extracted {output_frame_count} frames")

            if not save_every_frame:
                step = original_fps / target_fps
                while int(output_frame_count * step) == frame_count:
                    frame_filename = os.path.join(output_dir, f"{output_frame_count + 1:04d}{file_ext}")
                    cv2.imwrite(frame_filename, img, compress_params)
                    output_frame_count += 1

        frame_count += 1

    cap.release()
    print(f"Extracted {output_frame_count} frames from {video_path}")


def process_video_folder(input_folder, output_parent_folder, target_fps=60, use_jpeg=False, max_workers=None):
    """Process all videos in a folder in parallel."""
    os.makedirs(output_parent_folder, exist_ok=True)

    video_extensions = [".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".MP4"]
    video_files = []
    for ext in video_extensions:
        video_files.extend(Path(input_folder).glob(f"*{ext}"))
    video_files = sorted(video_files)

    if not video_files:
        print(f"Error: no video files found in {input_folder}")
        return

    def _process_single(video_path):
        video_name = video_path.stem
        if "mapping" in video_name:
            return f"Skipped: {video_name}"
        output_dir = os.path.join(output_parent_folder, video_name)
        print(f"\nProcessing video: {video_path}")
        print(f"Output directory: {output_dir}")
        extract_frames(str(video_path), output_dir, target_fps, use_jpeg)
        return f"Finished: {video_name}"

    worker_count = max_workers or min(len(video_files), max(1, os.cpu_count() or 1))
    print(f"Worker threads: {worker_count}")

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        futures = [executor.submit(_process_single, video_path) for video_path in video_files]
        for future in as_completed(futures):
            try:
                print(future.result())
            except Exception as exc:
                print(f"Processing failed: {exc}")


def main():
    parser = argparse.ArgumentParser(description="Extract frames from a video or video folder.")
    parser.add_argument("--video", type=str, help="Input video file path.")
    parser.add_argument("--video_folder", type=str, help="Input folder containing videos.")
    parser.add_argument("--output", type=str, default="extracted_frames", help="Output image directory.")
    parser.add_argument("--fps", type=int, default=60, help="Target FPS. Use 0 to keep the source FPS.")
    parser.add_argument("--jpeg", action="store_true", help="Save JPEG files instead of PNG files.")
    parser.add_argument("--workers", type=int, default=None, help="Number of worker threads.")
    args = parser.parse_args()

    if args.video_folder:
        process_video_folder(args.video_folder, args.output, args.fps, args.jpeg, args.workers)
    elif args.video:
        extract_frames(args.video, args.output, args.fps, args.jpeg)
    else:
        parser.error("Either --video or --video_folder is required.")


if __name__ == "__main__":
    main()
