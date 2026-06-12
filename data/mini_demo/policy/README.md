# Policy Demo Data

`dataset.zarr.zip` is a compact UMI-style replay-buffer archive for smoke-testing policy training. It contains 2 episodes and is about 18.7 MB. It is not intended to reproduce full paper-scale performance; use it to verify environment setup, dataloader compatibility, and the training entry point.

Run:

```bash
python scripts/train_policy.py --dataset-path data/mini_demo/policy/dataset.zarr.zip --gpus 0 --num-processes 1 training.num_epochs=1 training.max_train_steps=2 dataloader.num_workers=0 val_dataloader.num_workers=0 dataloader.persistent_workers=false val_dataloader.persistent_workers=false logging.mode=offline
```
