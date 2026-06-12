import argparse
import pickle
import shutil
import sys
from pathlib import Path

import lmdb
import zarr

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "third_party"))

from diffusion_policy.codecs.imagecodecs_numcodecs import register_codecs


def shrink_policy_zarr(src_path: Path, dst_path: Path, num_episodes: int) -> None:
    register_codecs()
    if dst_path.exists():
        dst_path.unlink()

    with zarr.ZipStore(str(src_path), mode="r") as src_store:
        src_root = zarr.group(src_store)
        episode_ends = src_root["meta/episode_ends"][:]
        if num_episodes < 1 or num_episodes > len(episode_ends):
            raise ValueError(f"num_episodes must be in [1, {len(episode_ends)}]")

        keep_frames = int(episode_ends[num_episodes - 1])
        new_episode_ends = episode_ends[:num_episodes]

        with zarr.ZipStore(str(dst_path), mode="w") as dst_store:
            dst_root = zarr.group(dst_store)
            meta_group = dst_root.create_group("meta")
            meta_group.array(
                "episode_ends",
                data=new_episode_ends,
                chunks=(max(1, len(new_episode_ends)),),
                dtype=src_root["meta/episode_ends"].dtype,
                compressor=src_root["meta/episode_ends"].compressor,
                overwrite=True,
            )

            data_group = dst_root.create_group("data")
            for key, src_arr in src_root["data"].items():
                shape = (keep_frames, *src_arr.shape[1:])
                chunks = src_arr.chunks
                if chunks[0] > keep_frames:
                    chunks = (keep_frames, *chunks[1:])
                dst_arr = data_group.empty(
                    key,
                    shape=shape,
                    chunks=chunks,
                    dtype=src_arr.dtype,
                    compressor=src_arr.compressor,
                    filters=src_arr.filters,
                    overwrite=True,
                )
                dst_arr[:] = src_arr[:keep_frames]


def shrink_predictor_lmdb(src_path: Path, dst_path: Path, num_items: int) -> None:
    if dst_path.exists():
        shutil.rmtree(dst_path)
    src_env = lmdb.open(str(src_path), readonly=True, lock=False, readahead=False, meminit=False)
    with src_env.begin(write=False) as src_txn:
        length = pickle.loads(src_txn.get(b"length"))
        dataset_name = sorted(length.keys())[0]
        keep_items = min(num_items, int(length[dataset_name]))
        sample_size = 0
        for idx in range(min(keep_items, 8)):
            for field in ("img", "flow"):
                value = src_txn.get(f"{dataset_name}_{field}_{idx:05d}".encode("ascii"))
                if value is not None:
                    sample_size += len(value)

    map_size = max(16 << 20, int(sample_size / max(1, min(keep_items, 8)) * keep_items * 2 + (4 << 20)))
    dst_path.mkdir(parents=True, exist_ok=True)
    dst_env = lmdb.open(str(dst_path), map_size=map_size)

    with src_env.begin(write=False) as src_txn:
        with dst_env.begin(write=True) as dst_txn:
            dst_txn.put(b"length", pickle.dumps({dataset_name: keep_items}))
            for idx in range(keep_items):
                for field in ("img", "flow"):
                    key = f"{dataset_name}_{field}_{idx:05d}".encode("ascii")
                    value = src_txn.get(key)
                    if value is None:
                        raise KeyError(f"Missing LMDB key: {key!r}")
                    dst_txn.put(key, bytes(value))

    src_env.close()
    dst_env.sync()
    dst_env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Shrink bundled F2F-AP demo datasets.")
    parser.add_argument("--policy-src", type=Path, default=Path("data/mini_demo/policy/dataset.zarr.zip"))
    parser.add_argument("--policy-dst", type=Path, default=Path("data/mini_demo/policy/dataset.small.zarr.zip"))
    parser.add_argument("--policy-episodes", type=int, default=2)
    parser.add_argument("--lmdb-src", type=Path, default=Path("data/mini_demo/predictor/lmdb"))
    parser.add_argument("--lmdb-dst", type=Path, default=Path("data/mini_demo/predictor/lmdb_small"))
    parser.add_argument("--lmdb-items", type=int, default=64)
    args = parser.parse_args()

    shrink_policy_zarr(args.policy_src, args.policy_dst, args.policy_episodes)
    shrink_predictor_lmdb(args.lmdb_src, args.lmdb_dst, args.lmdb_items)


if __name__ == "__main__":
    main()
