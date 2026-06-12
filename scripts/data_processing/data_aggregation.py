import os
import io
import argparse
import lmdb
import pickle
import torch
import numpy as np
from pathlib import Path
from PIL import Image
import torchvision.transforms as T


def create_lmdb(img_dir, flow_dir, lmdb_path):
    length = {}
    try:
        env = lmdb.open(lmdb_path, map_size=int(5e10))
        txn = env.begin(write=True)
        transform = T.Compose([
            T.CenterCrop(768),  # for images of 768*1024
            T.Resize((224, 224)),
        ])

        subdirs = [d for d in Path(img_dir).iterdir() if d.is_dir()]
        for _index, subdir in enumerate(subdirs):
            _index += 1000
            if 'first_frame' in subdir.name or 'gripper' in subdir.name:
                continue
            # if 'GX01071' in subdir.name:
            #     continue
            print(str(subdir), '\n', str(os.path.join(flow_dir, f"{subdir.name}/tracks.pt")))
            img_dir_t = str(subdir)
            img_files = sorted(os.listdir(img_dir_t))
            length[_index] = len(img_files)
            flow = torch.load(os.path.join(flow_dir, f"{subdir.name}/tracks.pt"), map_location="cpu")['pred_tracks'].squeeze(0)
            
            for i, img_file in enumerate(img_files):
                img_path = os.path.join(img_dir_t, img_file)
                with open(img_path, "rb") as f:
                    img_bytes = f.read()  # [H,W,C] binary
                img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                img = transform(img)
                img_tensor = torch.from_numpy(np.array(img))
                key = f"{_index}_img_{i:05d}".encode("ascii")
                txn.put(key, pickle.dumps(img_tensor))
                if (i+1) % 1000 == 0:
                    txn.commit()
                    txn = env.begin(write=True)

            for i, flow_row in enumerate(flow): # [4,2]
                # match with the image cropping
                flow_row[:,0] = flow_row[:,0] - 128
                flow_row = flow_row * 224 / 768
                key = f"{_index}_flow_{i:05d}".encode("ascii")
                txn.put(key, pickle.dumps(flow_row))
                if (i+1) % 1000 == 0:
                    txn.commit()
                    txn = env.begin(write=True)

            txn.commit()
            txn = env.begin(write=True)
        
        key = f"length".encode("ascii")
        txn.put(key, pickle.dumps(length))
        txn.commit()
        env.close()
    except Exception as e:
        print(f"Error during LMDB creation: {e}")
        if txn:
            txn.abort()
        raise
    finally:
        if env:
            env.close()
        print('data aggregation done')

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_dir', default='/data/flowformer/flowformer_data/processed_data/images')
    parser.add_argument('--flow_dir', default='/data/flowformer/flowformer_data/processed_data/flow')
    parser.add_argument('--lmdb_path', default='/data/flowformer/flowformer_data/processed_data/lmdb_data')
    args = parser.parse_args()

    create_lmdb(args.img_dir, args.flow_dir, args.lmdb_path)
