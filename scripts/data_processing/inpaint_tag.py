#!/usr/bin/env python3
import sys
import os

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)
sys.path.insert(0, os.path.join(ROOT_DIR, "third_party"))
os.chdir(ROOT_DIR)

import pathlib
import argparse
import multiprocessing
import concurrent.futures
from tqdm import tqdm
import cv2
import yaml

from umi.common.cv_util import (
    inpaint_tag as inpaint_tag_func,
    parse_aruco_config,
    draw_predefined_mask,
)


ARUCO_YAML_REL = 'third_party/umi/example/calibration/aruco_config.yaml'
TAG_SCALE = 1.4
EXT = 'jpg'


def parse_args():
    parser = argparse.ArgumentParser(description='Batch inpaint ArUco tags from images.')
    parser.add_argument('-i', '--input_dir', required=True)
    return parser.parse_args()


def main(input_dir):
    input_dir = pathlib.Path(os.path.expanduser(input_dir)).absolute()
    output_dir = input_dir.parent.joinpath('_inpainted')
    output_dir.mkdir(parents=True, exist_ok=True)

    num_workers = multiprocessing.cpu_count()
    cv2.setNumThreads(1)

    aruco_yaml = pathlib.Path(ROOT_DIR).joinpath(ARUCO_YAML_REL)
    aruco_config = parse_aruco_config(yaml.safe_load(open(aruco_yaml, 'r')))
    aruco_dict = aruco_config['aruco_dict']

    detector_param = cv2.aruco.DetectorParameters()
    detector_param.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX

    img_paths = sorted(set(input_dir.glob(f'**/*.{EXT}')))

    def process_one(index: int, path: pathlib.Path):
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            return f'skip: {path} is unreadable'

        detect_img = img.copy()
        detect_img = draw_predefined_mask(detect_img, color=(0,0,0), mirror=True, gripper=False, finger=False)

        corners, ids, rejected = cv2.aruco.detectMarkers(image=detect_img, dictionary=aruco_dict, parameters=detector_param)
        if ids is not None and len(corners) > 0:
            for c in corners:
                img = inpaint_tag_func(img, c.squeeze(), tag_scale=TAG_SCALE)

        out_path = output_dir.joinpath(f'img_{index+1}.jpg')
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_path), img)
        return f'done: img_{index+1}.jpg'

    with tqdm(total=len(img_paths)) as pbar:
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            futures = set()
            for i, p in enumerate(img_paths):
                if len(futures) >= num_workers:
                    completed, futures = concurrent.futures.wait(futures, return_when=concurrent.futures.FIRST_COMPLETED)
                    pbar.update(len(completed))
                futures.add(executor.submit(process_one, i, p))
            completed, futures = concurrent.futures.wait(futures)
            pbar.update(len(completed))

    results = [x.result() for x in completed]
    print('\n'.join(results))


if __name__ == '__main__':
    args = parse_args()
    main(args.input_dir)
