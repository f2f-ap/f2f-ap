import argparse
import json
import os
from pathlib import Path

import cv2


class ImageBoundingBoxAnnotator:
    def __init__(self, image_folder, output_json):
        self.image_folder = Path(image_folder)
        self.output_json = output_json
        self.annotations = {}
        self.current_points = []
        self.current_image = None
        self.current_image_path = None
        self.window_name = "Image Annotation - click top-left and bottom-right"
        self.load_existing_annotations()

    def load_existing_annotations(self):
        """Load an existing annotation JSON file if it exists."""
        if os.path.exists(self.output_json):
            try:
                with open(self.output_json, "r", encoding="utf-8") as handle:
                    self.annotations = json.load(handle)
                print(f"Loaded {len(self.annotations)} existing annotations")
            except Exception as exc:
                print(f"Failed to load existing annotations: {exc}")
                self.annotations = {}

    def save_annotations(self):
        """Save annotations to a JSON file."""
        try:
            with open(self.output_json, "w", encoding="utf-8") as handle:
                json.dump(self.annotations, handle, ensure_ascii=False, indent=2)
            print(f"Annotations saved to: {self.output_json}")
        except Exception as exc:
            print(f"Failed to save annotations: {exc}")

    def mouse_callback(self, event, x, y, flags, param):
        """Collect two mouse clicks and draw a bounding box."""
        if event == cv2.EVENT_LBUTTONDOWN and len(self.current_points) < 2:
            self.current_points.append((x, y))
            print(f"Clicked: ({x}, {y})")
            cv2.circle(self.current_image, (x, y), 3, (0, 255, 0), -1)

            if len(self.current_points) == 2:
                pt1, pt2 = self.current_points
                cv2.rectangle(self.current_image, pt1, pt2, (0, 255, 0), 2)
                cv2.imshow(self.window_name, self.current_image)
                print(f"Bounding box: top-left {pt1} -> bottom-right {pt2}")

    def annotate_image(self, image_path):
        """Annotate a single image."""
        self.current_image_path = image_path
        self.current_points = []

        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Failed to read image: {image_path}")
            return False

        self.current_image = image.copy()
        image_display = image.copy()

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, 800, 600)
        cv2.setMouseCallback(self.window_name, self.mouse_callback)

        print(f"\nAnnotating: {image_path.name}")
        print("Click the top-left point, then click the bottom-right point.")
        print("Press 'r' to reset, 'n' for next image, or 'q' to quit.")

        while True:
            cv2.imshow(self.window_name, image_display)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("r"):
                self.current_points = []
                image_display = image.copy()
                self.current_image = image.copy()
                print("Reset current annotation.")
            elif key == ord("n"):
                if len(self.current_points) == 2:
                    filename = image_path.name
                    self.annotations[filename] = (
                        f"{self.current_points[0][0]},{self.current_points[0][1]},"
                        f"{self.current_points[1][0]},{self.current_points[1][1]}"
                    )
                    print(f"Saved annotation: {filename}")
                cv2.destroyWindow(self.window_name)
                return True
            elif key == ord("q"):
                cv2.destroyAllWindows()
                return False

            if self.current_points:
                image_display = self.current_image.copy()

    def run(self):
        """Run the annotation loop."""
        image_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"]
        image_files = []
        for ext in image_extensions:
            image_files.extend(self.image_folder.glob(f"*{ext}"))
            image_files.extend(self.image_folder.glob(f"*{ext.upper()}"))
        image_files = sorted(image_files)

        if not image_files:
            print(f"No image files found in {self.image_folder}")
            return

        print(f"Found {len(image_files)} images")
        for image_path in image_files:
            if image_path.name in self.annotations:
                print(f"Skipping already annotated image: {image_path.name}")
                continue
            if not self.annotate_image(image_path):
                break

        self.save_annotations()
        print(f"\nAnnotation complete. Total annotated images: {len(self.annotations)}")


def main():
    parser = argparse.ArgumentParser(description="Annotate first-frame bounding boxes.")
    parser.add_argument("--image-folder", required=True, help="Folder containing first-frame images.")
    parser.add_argument("--output-json", required=True, help="Output JSON annotation path.")
    args = parser.parse_args()

    annotator = ImageBoundingBoxAnnotator(args.image_folder, args.output_json)
    annotator.run()


if __name__ == "__main__":
    main()
