import os
import shutil
import math
import argparse
from tqdm import tqdm

def split_folders(parent_dir, threshold=1200):
    """
    Splits subfolders in the parent directory if they contain more images than the threshold.
    """
    if not os.path.exists(parent_dir):
        print(f"Directory not found: {parent_dir}")
        return

    # Get list of subdirectories
    # We take a snapshot of subdirectories to avoid issues if we create new ones during iteration
    try:
        subdirs = [d for d in os.listdir(parent_dir) if os.path.isdir(os.path.join(parent_dir, d))]
    except Exception as e:
        print(f"Error accessing directory {parent_dir}: {e}")
        return
    
    print(f"Found {len(subdirs)} subdirectories in {parent_dir}")

    for subdir in tqdm(subdirs, desc="Processing folders"):
        subdir_path = os.path.join(parent_dir, subdir)
        
        # Get all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
        try:
            images = [f for f in os.listdir(subdir_path) if os.path.splitext(f)[1].lower() in image_extensions]
        except Exception as e:
            print(f"Error reading subdirectory {subdir}: {e}")
            continue
        
        count = len(images)
        if count > threshold:
            print(f"\nFolder '{subdir}' has {count} images. Splitting...")
            
            # Sort images to ensure order
            images.sort()
            
            # Calculate number of chunks
            num_chunks = math.ceil(count / threshold)
            
            for i in range(num_chunks):
                start_idx = i * threshold
                end_idx = min((i + 1) * threshold, count)
                chunk_images = images[start_idx:end_idx]
                
                if not chunk_images:
                    continue
                
                # Get the name of the first image in this chunk (smallest name in the batch)
                first_image = chunk_images[0]
                # Get the last 4 characters of the filename stem
                stem = os.path.splitext(first_image)[0]
                suffix = stem[-4:] if len(stem) >= 4 else stem
                
                new_subdir_name = f"{subdir}_{suffix}"
                new_subdir_path = os.path.join(parent_dir, new_subdir_name)
                
                if not os.path.exists(new_subdir_path):
                    os.makedirs(new_subdir_path)
                    print(f"Created new folder: {new_subdir_name}")
                else:
                    print(f"Folder {new_subdir_name} already exists. Merging/Overwriting...")
                
                # Move images
                for img in chunk_images:
                    src_path = os.path.join(subdir_path, img)
                    dst_path = os.path.join(new_subdir_path, img)
                    try:
                        shutil.move(src_path, dst_path)
                    except Exception as e:
                        print(f"Failed to move {img}: {e}")
            
            print(f"Finished splitting '{subdir}'.")
            
            # Check if original folder is empty and remove it if so
            remaining_files = os.listdir(subdir_path)
            if not remaining_files:
                try:
                    os.rmdir(subdir_path)
                    print(f"Removed empty original folder '{subdir}'.")
                except Exception as e:
                    print(f"Could not remove empty folder {subdir}: {e}")
            else:
                print(f"Original folder '{subdir}' not empty (contains non-image files?). Left as is.")
        else:
            # print(f"Folder '{subdir}' has {count} images (<= {threshold}). Skipping.")
            pass

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split image folders if they exceed a threshold.")
    parser.add_argument("--path", type=str, default="data/source_data", help="Parent directory containing subfolders.")
    parser.add_argument("--threshold", type=int, default=1200, help="Maximum number of images per folder.")
    
    args = parser.parse_args()
    
    print(f"Target path: {args.path}")
    print(f"Threshold: {args.threshold}")
    split_folders(args.path, args.threshold)
