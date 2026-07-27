#!/usr/bin/env python
"""
Training script for Foundation Model.

Usage:
    python scripts/train.py --config configs/foundation/foundation_model.yaml
"""

import argparse
import os
import sys
import numpy as np
import tensorflow as tf
from pathlib import Path

# Suppress TensorFlow info messages (only show warnings and errors)
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'

# Grow GPU memory on demand instead of pre-allocating the whole device. Without
# this, each TF process grabs ~all GPU memory at startup, so parallel scan jobs
# sharing a GPU OOM immediately. Must run before any GPU is initialized.
for _gpu in tf.config.list_physical_devices('GPU'):
    try:
        tf.config.experimental.set_memory_growth(_gpu, True)
    except RuntimeError:
        pass  # already initialized

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import Config
from src.models.autoencoder import build_model
from src.training import Trainer


def load_datasets(data_dir: str, batch_size: int, train_subsample: float = 1.0):
    """Load preprocessed .npz datasets.

    train_subsample < 1.0 trains on the first fraction of train.npz (already
    shuffled at prepare time, so this is a representative subset) — useful for
    fast scans without re-preparing data. Val/test are always used in full.
    """
    data_dir = Path(data_dir)

    # Load splits
    train_data = np.load(data_dir / "train.npz")
    val_data = np.load(data_dir / "val.npz")
    test_data = np.load(data_dir / "test.npz")

    # Optionally train on a subset of the (pre-shuffled) training events.
    n_train_full = train_data['tracks'].shape[0]
    n_train = n_train_full if train_subsample >= 1.0 else max(1, int(n_train_full * train_subsample))
    if n_train < n_train_full:
        train_data = {'tracks': train_data['tracks'][:n_train],
                      'tracks_masks': train_data['tracks_masks'][:n_train]}
        print(f"Train subsample: {n_train:,}/{n_train_full:,} events ({train_subsample:.0%})")

    # Create TensorFlow datasets.
    # IMPORTANT: build the whole pipeline under /cpu:0 so the full (large)
    # dataset stays in HOST memory and is never placed on the GPU. Only the
    # prefetched mini-batches are streamed to the device each step, so GPU
    # memory holds just the model, optimizer state and activations.
    def create_dataset(data, shuffle=False):
        tracks = data['tracks'].astype(np.float32, copy=False)
        masks = data['tracks_masks']
        with tf.device('/cpu:0'):
            dataset = tf.data.Dataset.from_tensor_slices((tracks, masks))
            if shuffle:
                dataset = dataset.shuffle(
                    min(len(tracks), 100_000), reshuffle_each_iteration=True)
            dataset = dataset.batch(batch_size, drop_remainder=False)
            dataset = dataset.prefetch(tf.data.AUTOTUNE)
        return dataset

    train_dataset = create_dataset(train_data, shuffle=True)
    val_dataset = create_dataset(val_data, shuffle=False)
    test_dataset = create_dataset(test_data, shuffle=False)

    # Get data info
    info = {
        'train_samples': train_data['tracks'].shape[0],
        'val_samples': val_data['tracks'].shape[0],
        'test_samples': test_data['tracks'].shape[0],
        'max_tracks': train_data['tracks'].shape[1],
        'num_features': train_data['tracks'].shape[2],
        'train_batches': int(np.ceil(train_data['tracks'].shape[0] / batch_size)),
        'val_batches': int(np.ceil(val_data['tracks'].shape[0] / batch_size)),
        'test_batches': int(np.ceil(test_data['tracks'].shape[0] / batch_size))
    }

    return train_dataset, val_dataset, test_dataset, info


def main():
    parser = argparse.ArgumentParser(description="Train Foundation Model")
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML')
    parser.add_argument('--resume', type=str, help='Resume from checkpoint directory')
    args = parser.parse_args()

    # Load config
    config = Config.from_yaml(args.config)
    config._config_path = args.config  # Store for later copying
    print(f"\n{'='*80}\nConfig: {config.name}\n{'='*80}\n")

    # Load data
    print("LOADING DATA")
    print("="*80)
    train_dataset, val_dataset, test_dataset, data_info = load_datasets(
        config.output_dir, config.batch_size,
        train_subsample=getattr(config, 'train_subsample', 1.0)
    )

    print(f"Train samples: {data_info['train_samples']:,} ({data_info['train_batches']} batches)")
    print(f"Val samples: {data_info['val_samples']:,} ({data_info['val_batches']} batches)")
    print(f"Test samples: {data_info['test_samples']:,} ({data_info['test_batches']} batches)")
    print(f"Input shape: ({data_info['max_tracks']}, {data_info['num_features']})")

    # Build model
    print(f"\n{'='*80}\nBUILDING MODEL\n{'='*80}\n")

    # Optional mixed precision (set BEFORE building the model). On A100, bfloat16
    # ~halves activation memory and uses tensor cores (faster), with no loss
    # scaling needed. Variables stay float32; the loss is computed in float32.
    mp = getattr(config, 'mixed_precision', None)
    if mp:
        policy = mp if str(mp).startswith('mixed_') else f'mixed_{mp}'
        tf.keras.mixed_precision.set_global_policy(policy)
        print(f"Mixed precision policy: {tf.keras.mixed_precision.global_policy().name}")

    model = build_model(config)

    # Build model by running one forward pass (required before training)
    for x, mask in train_dataset.take(1):
        _ = model((x, mask), training=False)
        break

    print(model.get_model_info())

    # Initialize trainer
    trainer = Trainer(model=model, config=config)

    # Train
    trainer.train(train_data=train_dataset, val_data=val_dataset)

    print(f"\n{'='*80}\nTRAINING COMPLETE\n{'='*80}\n")
    print(f"Results saved to: {trainer.run_dir}")


if __name__ == "__main__":
    main()
