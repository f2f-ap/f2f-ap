import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import torch
from sam2.build_sam import build_sam2, build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor
from tqdm import tqdm
from utils.video_utils import create_video_from_images

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "third_party"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SAM2_CHECKPOINT = "./checkpoints/sam2.1_hiera_large.pt"
SAM2_CONFIG = "configs/sam2.1/sam2.1_hiera_l.yaml"


def load_image(image_path, target_size=1024):
    """Load an image as BGR and downsample it while preserving aspect ratio."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Failed to read image: {image_path}")

    height, width = image.shape[:2]
    if max(height, width) > target_size:
        scale = target_size / max(height, width)
        image = cv2.resize(image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA)
    return image


class InteractiveTracker:
    """SAM2-based object tracker initialized from bounding-box annotations."""

    def __init__(self, boxes_annotation_path):
        print("Initializing SAM2 models...")
        self.sam2_model = build_sam2(SAM2_CONFIG, SAM2_CHECKPOINT)
        self.image_predictor = SAM2ImagePredictor(self.sam2_model)
        self.video_predictor = build_sam2_video_predictor(SAM2_CONFIG, SAM2_CHECKPOINT)

        if torch.cuda.is_available():
            torch.autocast(device_type=DEVICE, dtype=torch.bfloat16).__enter__()
            if torch.cuda.get_device_properties(0).major >= 8:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
                print("Enabled TF32 optimizations for Ampere-or-newer GPUs.")

        self.frame_names = []
        self.target_mask = None
        self.frames_dir = None
        self.current_output_dir = None
        self.bbox_inputs = None
        if boxes_annotation_path and os.path.exists(boxes_annotation_path):
            with open(boxes_annotation_path, "r", encoding="utf-8") as handle:
                self.bbox_inputs = json.load(handle)
        self._confirm_count = 0
        print("SAM2 initialization complete.")

    def load_image_frames(self, frames_dir):
        """Load and sort image frames from a directory."""
        print(f"Loading image frames from: {frames_dir}")
        if not os.path.exists(frames_dir):
            raise ValueError(f"Frame directory does not exist: {frames_dir}")

        image_extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".JPG", ".JPEG", ".PNG", ".BMP", ".TIFF")
        self.frame_names = sorted([name for name in os.listdir(frames_dir) if name.endswith(image_extensions)])
        if not self.frame_names:
            raise ValueError(f"No image files found in {frames_dir}")

        self.frames_dir = frames_dir
        first_image = load_image(os.path.join(frames_dir, self.frame_names[0]))
        height, width = first_image.shape[:2]
        print(f"Image size: {width}x{height}; frames: {len(self.frame_names)}")
        return True

    def get_bbox_input(self, name):
        """Read a bounding box from JSON annotations or from the terminal."""
        print("Bounding-box format: x1,y1,x2,y2")
        while True:
            try:
                if self.bbox_inputs is None:
                    bbox_input = input("Enter bounding box: ")
                else:
                    bbox_input = self.bbox_inputs.get(f"{name}_1.jpg") or self.bbox_inputs.get(name)
                    if bbox_input is None:
                        raise KeyError(f"No bounding box found for {name}")
                coords = [int(x.strip()) for x in bbox_input.split(",")]
                if len(coords) != 4:
                    print("Please enter exactly four values: x1,y1,x2,y2")
                    continue

                x1, y1, x2, y2 = coords
                if x1 >= x2 or y1 >= y2:
                    print("Invalid box: top-left must be above and left of bottom-right.")
                    continue
                if x1 < 0 or y1 < 0:
                    print("Invalid box: coordinates must be non-negative.")
                    continue
                return np.array([x1, y1, x2, y2])
            except ValueError:
                print("Invalid input. Please use numeric coordinates: x1,y1,x2,y2")
            except KeyboardInterrupt:
                print("\nInput cancelled.")
                return None

    def generate_mask_from_bbox(self, bbox):
        """Generate the first-frame object mask from a bounding box prompt."""
        print("Loading the first frame...")
        first_frame_path = os.path.join(self.frames_dir, self.frame_names[0])
        image = load_image(first_frame_path)
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        print(f"Using bounding box: [{bbox[0]}, {bbox[1]}, {bbox[2]}, {bbox[3]}]")

        try:
            self.image_predictor.set_image(image_rgb)
            masks, scores, logits = self.image_predictor.predict(box=bbox, multimask_output=True)
            best_mask_idx = int(np.argmax(scores))
            self.target_mask = masks[best_mask_idx].astype(bool)
            return True
        except Exception as exc:
            print(f"Segmentation failed: {exc}")
            return False

    def visualize_bbox_and_mask(self, bbox):
        """Save a preview of the initial box and generated mask."""
        print("Saving bounding-box and mask preview...")
        if self.target_mask is None:
            print("No generated mask to display.")
            return False

        first_frame_path = os.path.join(self.frames_dir, self.frame_names[0])
        visualization = load_image(first_frame_path).copy().astype(np.float32)

        x1, y1, x2, y2 = bbox
        cv2.rectangle(visualization, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(visualization, "BBox", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        visualization[self.target_mask] = visualization[self.target_mask] * 0.7 + np.array((0, 0, 255)) * 0.3
        visualization = visualization.astype(np.uint8)
        cv2.putText(visualization, "Bounding-box segmentation", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        if not self.current_output_dir:
            raise ValueError("output_dir must be set before visualization.")
        os.makedirs(self.current_output_dir, exist_ok=True)
        output_path = os.path.join(self.current_output_dir, "bbox_segmentation_result.jpg")
        cv2.imwrite(output_path, visualization)
        print(f"Saved segmentation preview to: {output_path}")

        if self._confirm_count < 1:
            input("Press Enter to continue after checking the preview...")
            self._confirm_count += 1
        return True

    def track_target_object(self):
        """Track the target object through all frames."""
        if self.target_mask is None:
            print("No target mask was generated.")
            return None

        print("Starting object tracking...")
        try:
            print("Initializing video predictor state...")
            inference_state = self.video_predictor.init_state(video_path=self.frames_dir)
            print(f"Target mask shape: {self.target_mask.shape}")

            ann_frame_idx = 0
            object_id = 1
            print("Adding tracking target...")
            _, out_obj_ids, out_mask_logits = self.video_predictor.add_new_mask(
                inference_state=inference_state,
                frame_idx=ann_frame_idx,
                obj_id=object_id,
                mask=self.target_mask,
            )
            print(f"Added target ids: {out_obj_ids}")

            print("Propagating masks...")
            video_segments = {}
            for out_frame_idx, out_obj_ids, out_mask_logits in tqdm(
                self.video_predictor.propagate_in_video(inference_state, start_frame_idx=ann_frame_idx, reverse=True),
                desc="Backward propagation",
                total=ann_frame_idx + 1,
            ):
                video_segments[out_frame_idx] = {
                    out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                    for i, out_obj_id in enumerate(out_obj_ids)
                }

            for out_frame_idx, out_obj_ids, out_mask_logits in tqdm(
                self.video_predictor.propagate_in_video(inference_state, start_frame_idx=ann_frame_idx, reverse=False),
                desc="Forward propagation",
                total=len(self.frame_names) - ann_frame_idx,
            ):
                video_segments[out_frame_idx] = {
                    out_obj_id: (out_mask_logits[i] > 0.0).cpu().numpy()
                    for i, out_obj_id in enumerate(out_obj_ids)
                }

            print(f"Tracking complete. Processed {len(video_segments)} frames.")
            return video_segments
        except Exception as exc:
            print(f"Tracking failed: {exc}")
            import traceback

            traceback.print_exc()
            return None

    def visualize_and_save_results(self, video_segments, output_dir):
        """Save annotated frames, masks, and a result video."""
        if video_segments is None:
            print("No tracking results to save.")
            return

        print("Saving tracking results...")
        os.makedirs(output_dir, exist_ok=True)
        masks_dir = os.path.join(output_dir, "masks")
        os.makedirs(masks_dir, exist_ok=True)

        total_frames = len(self.frame_names)
        tracked_frames = len(video_segments)
        print(f"Total frames: {total_frames}; tracked frames: {tracked_frames}")

        for frame_idx, segments in video_segments.items():
            frame_path = os.path.join(self.frames_dir, self.frame_names[frame_idx])
            img = load_image(frame_path)
            object_ids = list(segments.keys())
            masks = list(segments.values())

            if masks:
                processed_masks = []
                for mask in masks:
                    if mask.ndim == 3:
                        mask = mask.squeeze()
                    if mask.ndim == 2:
                        processed_masks.append(mask)
                if not processed_masks:
                    continue

                masks = np.stack(processed_masks, axis=0)
                detections = sv.Detections(
                    xyxy=sv.mask_to_xyxy(masks),
                    mask=masks,
                    class_id=np.array(object_ids, dtype=np.int32),
                )
                annotated_frame = sv.BoxAnnotator().annotate(scene=img.copy(), detections=detections)
                annotated_frame = sv.MaskAnnotator().annotate(scene=annotated_frame, detections=detections)
                np.save(os.path.join(masks_dir, f"mask_{frame_idx:05d}.npy"), masks)
            else:
                annotated_frame = img

            cv2.imwrite(os.path.join(output_dir, f"annotated_frame_{frame_idx:05d}.jpg"), annotated_frame)

        try:
            output_video_path = os.path.join(output_dir, "tracking_result.mp4")
            create_video_from_images(output_dir, output_video_path)
            print(f"Saved tracking video to: {output_video_path}")
            print(f"Saved mask arrays to: {masks_dir}")
            print(f"Tracking success rate: {tracked_frames / total_frames * 100:.1f}%")
        except Exception as exc:
            print(f"Failed to generate result video: {exc}")
            print(f"Annotated frames are available at: {output_dir}")

    def run(self, frames_dir, output_dir):
        """Run the complete tracking pipeline."""
        try:
            self.current_output_dir = output_dir
            os.makedirs(output_dir, exist_ok=True)
            print(f"Results will be saved to: {output_dir}")

            if not os.path.exists(frames_dir):
                print(f"Error: frame directory does not exist: {frames_dir}")
                return

            print("\nStep 1: load image frames")
            self.load_image_frames(frames_dir)

            print("\nStep 2: read target bounding box")
            bbox = self.get_bbox_input(Path(frames_dir).name)
            if bbox is None:
                print("Bounding-box input failed; stopping.")
                return

            print("\nStep 3: generate target mask")
            if not self.generate_mask_from_bbox(bbox):
                print("Mask generation failed; stopping.")
                return

            print("\nStep 4: preview box and mask")
            if not self.visualize_bbox_and_mask(bbox):
                print("Preview generation failed; stopping.")
                return

            print("\nStep 5: track target")
            video_segments = self.track_target_object()
            if video_segments:
                print("\nStep 6: save tracking results")
                self.visualize_and_save_results(video_segments, output_dir)
                print("\nInteractive tracking complete.")
            else:
                print("Tracking failed; no results were generated.")
        except KeyboardInterrupt:
            print("\nExecution interrupted by user.")
        except Exception as exc:
            print(f"Execution failed: {exc}")
            import traceback

            traceback.print_exc()


def main():
    parser = argparse.ArgumentParser(description="Track an object using SAM2 and bounding-box prompts.")
    parser.add_argument("--frames_dir", type=str, required=True, help="Image-frame directory to track.")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory.")
    parser.add_argument("--sam2_checkpoint", type=str, default="./checkpoints/sam2.1_hiera_large.pt", help="SAM2 checkpoint path.")
    parser.add_argument("--sam2_config", type=str, default="configs/sam2.1/sam2.1_hiera_l.yaml", help="SAM2 config path.")
    parser.add_argument("--boxes_path", type=str, default="data/annotations/boxes.json", help="Optional JSON file with bounding boxes.")
    parser.add_argument("--recursion", action="store_true", help="Process subdirectories recursively.")
    args = parser.parse_args()

    global SAM2_CHECKPOINT, SAM2_CONFIG
    SAM2_CHECKPOINT = args.sam2_checkpoint
    SAM2_CONFIG = args.sam2_config

    try:
        tracker = InteractiveTracker(args.boxes_path)
        if args.recursion:
            folder = Path(args.frames_dir)
            for sub in sorted([p for p in folder.iterdir() if p.is_dir()]):
                if sub.name == "first_frame" or "gripper" in sub.name:
                    continue
                tracker.run(str(sub), str(Path(args.output_dir) / sub.name))
        else:
            tracker.run(args.frames_dir, args.output_dir)
    except Exception as exc:
        print(f"Startup failed: {exc}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
