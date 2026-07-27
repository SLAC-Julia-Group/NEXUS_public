#!/usr/bin/env python
"""
Verify model construction and architecture.

This script builds the model from config and verifies:
- Model architecture matches configuration
- Input/output shapes are correct
- Forward pass works with dummy data
- Loss computation works correctly

Usage:
    python scripts/verify_model.py --config configs/foundation/foundation_model.yaml
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import Config
from src.models import build_model


class Tee:
    """Simple class to write to both stdout and a file."""
    def __init__(self, *files):
        self.files = files
    def write(self, obj):
        for f in self.files:
            f.write(obj)
            f.flush()
    def flush(self):
        for f in self.files:
            f.flush()


def print_section(title: str, width: int = 80):
    """Print a section header."""
    print("\n" + "=" * width)
    print(f"  {title}")
    print("=" * width + "\n")


def print_subsection(title: str):
    """Print a subsection header."""
    print(f"\n{title}")
    print("-" * len(title))


def main():
    parser = argparse.ArgumentParser(description="Test model construction and verify architecture")
    parser.add_argument('--config', required=True, help='Path to config file')
    parser.add_argument('--batch-size', type=int, default=4, help='Batch size for dummy data')
    args = parser.parse_args()

    # Load config
    config = Config.from_yaml(args.config)

    # Setup output file - save to runs/{config_name}/model_verification.txt
    checkpoint_dir = getattr(config, 'checkpoint_dir', 'runs')
    output_file = Path(checkpoint_dir) / config.name / "model_verification.txt"
    output_file.parent.mkdir(parents=True, exist_ok=True)

    # Redirect stdout to both console and file
    f = open(output_file, 'w')
    original_stdout = sys.stdout
    sys.stdout = Tee(sys.stdout, f)

    print_section(f"MODEL VERIFICATION: {config.name}")

    # ========== Configuration Summary ==========
    print_subsection("1. Configuration")
    print(f"  Model type: {config.model_type}")
    print(f"  Input features: {config.model_input_features}")
    print(f"  Max tracks: {config.max_tracks}")
    print(f"  Features per track: {len(config.model_input_features)}")
    print(f"  Total input dimension: {config.max_tracks * len(config.model_input_features)}")

    # ========== Model Architecture ==========
    print_subsection("2. Model Architecture")

    # Build model
    model = build_model(config)

    # Build the model to initialize weights
    max_tracks = config.max_tracks
    n_features = len(config.model_input_features)

    # Build encoder and decoder separately (they're Sequential models)
    dummy_input = tf.zeros((1, max_tracks * n_features))
    _ = model.encoder(dummy_input)

    dummy_latent = tf.zeros((1, config.latent_dim))
    _ = model.decoder(dummy_latent)

    # Print architecture details
    model_info = model.get_model_info()
    print(f"  Type: {model_info['type']}")
    print(f"  Input dimension: {model_info['input_dim']}")
    print(f"  Encoder layers: {model_info['encoder_layers']}")
    print(f"  Latent dimension: {model_info['latent_dim']}")
    print(f"  Decoder layers: {model_info['decoder_layers']}")
    print(f"  Activation: {model_info['activation']}")
    print(f"  Dropout: {model_info['dropout']}")
    print(f"  Batch normalization: {model_info['batch_norm']}")
    print(f"  Loss function: {model_info['loss']}")
    print(f"  Total parameters: {model_info['total_parameters']:,}")

    # ========== Device Configuration ==========
    print_subsection("3. Device Configuration")
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"  GPU available: Yes ({len(gpus)} device(s))")
        for i, gpu in enumerate(gpus):
            print(f"    Device {i}: {gpu.name}")
    else:
        print(f"  GPU available: No (using CPU)")
    print(f"  TensorFlow version: {tf.__version__}")

    # ========== Forward Pass Test ==========
    print_subsection("4. Forward Pass Test")

    batch_size = args.batch_size
    max_tracks = config.max_tracks
    n_features = len(config.model_input_features)

    # Create dummy input
    print(f"  Creating dummy input:")
    print(f"    Batch size: {batch_size}")
    print(f"    Tracks per event: {max_tracks}")
    print(f"    Features per track: {n_features}")

    # Random track data
    dummy_tracks = np.random.randn(batch_size, max_tracks, n_features).astype(np.float32)

    # Create realistic masks (some events have fewer tracks)
    dummy_masks = np.ones((batch_size, max_tracks), dtype=bool)
    for i in range(batch_size):
        # Randomly mask 30-50% of tracks
        mask_from = np.random.randint(max_tracks // 2, max_tracks)
        dummy_masks[i, mask_from:] = False

    num_valid_tracks = dummy_masks.sum(axis=1)
    print(f"    Valid tracks per event: {num_valid_tracks.tolist()}")

    # Convert to TensorFlow tensors
    tf_tracks = tf.constant(dummy_tracks)
    tf_masks = tf.constant(dummy_masks)

    # Forward pass
    print(f"\n  Running forward pass...")
    outputs = model((tf_tracks, tf_masks), training=False)

    reconstruction = outputs['reconstruction']
    latent = outputs['latent']

    print(f"  Output shapes:")
    print(f"    Reconstruction: {reconstruction.shape} (expected: [{batch_size}, {max_tracks}, {n_features}])")
    print(f"    Latent: {latent.shape} (expected: [{batch_size}, {config.latent_dim}])")

    # Verify shapes
    assert reconstruction.shape == (batch_size, max_tracks, n_features), "Reconstruction shape mismatch!"
    assert latent.shape == (batch_size, config.latent_dim), "Latent shape mismatch!"
    print(f"  ✓ Output shapes correct")

    # ========== Loss Computation Test ==========
    print_subsection("5. Loss Computation Test")

    # Compute loss
    loss = model.compute_loss(reconstruction, tf_tracks, tf_masks)

    print(f"  Reconstruction loss: {loss.numpy():.6f}")
    print(f"  ✓ Loss computation successful")

    # Check that masked tracks don't contribute to loss
    # Manually compute masked loss to verify
    # IMPORTANT: Use model's actual loss function (MSE/MAE/Huber) from config
    # This ensures verification matches the model, not hardcoded to MSE
    loss_fn = model.loss_fn
    loss_per_element = loss_fn(tf_tracks, reconstruction)
    mask_expanded = tf.expand_dims(tf.cast(tf_masks, tf.float32), axis=-1)
    masked_loss = loss_per_element * mask_expanded
    num_valid = tf.reduce_sum(mask_expanded)
    manual_loss = tf.reduce_sum(masked_loss) / (num_valid + 1e-8)

    print(f"  Manual verification: {manual_loss.numpy():.6f}")

    # Should be very close (allowing for numerical differences)
    assert abs(loss.numpy() - manual_loss.numpy()) < 1e-5, f"Loss mismatch: {loss.numpy():.6f} vs {manual_loss.numpy():.6f}"
    print(f"  ✓ Loss masking correct")

    # ========== Model Summary ==========
    print_subsection("6. Keras Model Summary")

    # Print summary
    print("\n  Encoder:")
    model.encoder.summary(print_fn=lambda x: print(f"    {x}"))

    print("\n  Decoder:")
    model.decoder.summary(print_fn=lambda x: print(f"    {x}"))

    # ========== Final Summary ==========
    print_section("VERIFICATION COMPLETE")

    print("✓ All tests passed successfully!")
    print("\nModel is ready for training:")
    print(f"  - Input: ({config.max_tracks}, {len(config.model_input_features)}) per event")
    print(f"  - Output: ({config.max_tracks}, {len(config.model_input_features)}) per event")
    print(f"  - Latent: {config.latent_dim} dimensions")
    print(f"  - Parameters: {model_info['total_parameters']:,}")
    print(f"  - Loss: {config.loss}")

    print("\nNext steps:")
    print("  1. Prepare training data: python scripts/prepare_data.py --config <config>")
    print("  2. Train the model: python scripts/train.py --config <config>")
    print()

    # Restore stdout and close file
    sys.stdout = original_stdout
    f.close()
    print(f"Verification results saved to: {output_file}")


if __name__ == "__main__":
    main()
