# Flow Predictor Demo Data

- `images/`: very small image-window sanity sample.
- `images_gx010632/`: GX010632 image-sequence subset from frames `0060.jpg` to `0099.jpg`.
- `lmdb/`: 23.6 MB LMDB dataset with 64 samples for a one-epoch flow-predictor training or validation smoke test.

Run the image-sequence demo:

```bash
python scripts/eval_predictor.py --img_dir data/mini_demo/predictor/images_gx010632 --load_path outputs/flow_predictor/model_best.ckpt
```

Run a training smoke test:

```bash
python scripts/train_predictor.py --train-dataset data/mini_demo/predictor/lmdb --val-dataset data/mini_demo/predictor/lmdb --epochs 1 --gpus 0 batch_size=2 num_workers=0 dry=true
```
