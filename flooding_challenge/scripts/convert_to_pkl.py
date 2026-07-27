"""
Convert best_model.keras to model.pkl for challenge submission.

Supports both classification and regression downstream models.

Uses the same model-building approach as evaluate_downstream.py:
  1. Build encoder via extract_encoder_from_autoencoder()
  2. Build ClassificationModel or RegressionModel with the encoder
  3. Initialize with dummy data
  4. model.load_weights(path)
  5. Extract weights → save as pkl

Head architecture (hidden_layers, activation, etc.) is auto-read from the
run_config_*.yaml found in RUN_DIR — no manual HEAD_CONFIG needed.

Usage:
    cd /path/to/NEXUS_v1
    source gpu_setup.sh
    python flooding_challenge/scripts/convert_to_pkl.py
"""

import glob
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

import tensorflow as tf

# ============================================================================
# CONFIGURATION — edit these to switch models
# ============================================================================

TASK_TYPE = 'regression'   # 'classification' or 'regression'

# Run directory (relative to project root).
# Must contain:  run_config_*.yaml  and  training/best_model.keras
RUN_DIR = (
    'runs/downstream_fraction_scan/'
    'flooding_reg_3m_model_0_hidden_balanced_valtest_train_os_floodthr1_gamma15_200pct/'
    'ft/200.0p/seed45'
)

OUTPUT_PKL = 'flooding_challenge/submission/model.pkl'

# ============================================================================
# ARCHITECTURE METADATA  (backbone — fixed for all runs using this pretrained model)
# ============================================================================

_BACKBONE = {
    'max_tracks': 30,
    'n_features': 6,
    'encoder_layers': [2048, 1024, 512],
    'latent_dim': 128,
    'dropout': [0.0, 0.05, 0.1],
    'activation': 'gelu',
    'batch_norm': False,
}

# Task-specific fields that CANNOT be auto-read from the yaml:
#   classification: output_activation and class_names are implicit / domain labels
#   regression:     decision_threshold_days is a user decision, not a training param
#                   → set to the optimal value found by validate_submission.py --optimize-threshold
_TASK_ARCH = {
    'classification': {
        'output_activation': 'softmax',
        'class_names': ['No Flood (0)', 'Flood (1)'],
        # num_classes → auto-read from config.num_classes
    },
    'regression': {
        # output_dim → auto-set (1 for unbinned, n_bins for binned)
        # output_activation → auto-read from config.head_output_activation (None for binned)
        # regression_mode → auto-read from config.regression_mode
        'decision_threshold_days': 1.0,  # only used for unbinned; binned uses P(bin=0) directly
    },
}


# ============================================================================
# HELPERS
# ============================================================================

def _find_config(run_dir: str) -> str:
    """Find the single run_config_*.yaml inside run_dir."""
    pattern = os.path.join(run_dir, 'run_config_*.yaml')
    matches = glob.glob(pattern)
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected exactly one run_config_*.yaml in '{run_dir}', "
            f"found {len(matches)}: {matches}"
        )
    return matches[0]


def build_and_load_model():
    """
    Build downstream model, load weights, and return (model, arch).

    arch is fully constructed here by merging:
      - _BACKBONE      (fixed hardware/pretrained-model constants)
      - _TASK_ARCH     (task-specific constants not in yaml)
      - head config    (auto-read from run_config_*.yaml)
    """
    from src.models.downstream import (ClassificationModel, RegressionModel,
                                       extract_encoder_from_autoencoder)
    from src.utils.config import Config

    config_path  = _find_config(RUN_DIR)
    weights_path = os.path.join(RUN_DIR, 'training', 'best_model.keras')
    print(f"Config:  {config_path}")
    print(f"Weights: {weights_path}")

    config           = Config.from_yaml(config_path)
    pretrained_config = Config.from_yaml(config.pretrained_config_path)

    # Head config — read directly from yaml (no manual duplication needed)
    head_config = {
        'hidden_layers': config.head_hidden_layers,
        'activation':    getattr(config, 'head_activation', 'relu'),
        'dropout':       getattr(config, 'head_dropout', 0.0),
        'batch_norm':    getattr(config, 'head_batch_norm', False),
    }

    # Build full architecture dict from all sources
    if TASK_TYPE == 'classification':
        task_fields = {
            'num_classes': config.num_classes,   # auto-read
            **_TASK_ARCH['classification'],
        }
    elif TASK_TYPE == 'regression':
        regression_mode = getattr(config, 'regression_mode', 'unbinned')
        head_config['output_activation'] = getattr(config, 'head_output_activation', None)
        if regression_mode == 'binned':
            bin_edges = list(getattr(config, 'bin_edges'))
            output_dim = len(bin_edges) - 1
        else:
            bin_edges = None
            output_dim = 1
        task_fields = {
            **_TASK_ARCH['regression'],
            'regression_mode': regression_mode,
            'output_dim': output_dim,
            'output_activation': head_config['output_activation'],  # None for binned
        }
        if bin_edges is not None:
            task_fields['bin_edges'] = bin_edges
    else:
        raise ValueError(f"Unknown TASK_TYPE: {TASK_TYPE!r}. Use 'classification' or 'regression'.")

    arch = {'task': TASK_TYPE, **_BACKBONE, **task_fields, 'head': head_config}

    print("Building encoder from pretrained backbone...")
    encoder = extract_encoder_from_autoencoder(
        autoencoder_path=config.pretrained_model_path,
        config=pretrained_config,
        reinitialize_weights=False
    )

    dummy_tracks = np.zeros((1, arch['max_tracks'], arch['n_features']), dtype=np.float32)
    dummy_masks  = np.zeros((1, arch['max_tracks']),                      dtype=np.float32)

    if TASK_TYPE == 'classification':
        print("Building ClassificationModel...")
        model = ClassificationModel(
            config=config,
            encoder=encoder,
            num_classes=config.num_classes,
            freeze_encoder=config.freeze_encoder,
            head_config=head_config,
            name="classification_model"
        )
    else:
        print("Building RegressionModel...")
        model = RegressionModel(
            config=config,
            encoder=encoder,
            freeze_encoder=config.freeze_encoder,
            head_config=head_config,
            name="regression_model"
        )

    _ = model((dummy_tracks, dummy_masks), training=False)

    print(f"Loading weights from: {weights_path}")
    model.load_weights(weights_path)
    print(f"  Total parameters: {model.count_params():,}")
    print(f"  Head hidden_layers: {head_config['hidden_layers']}")

    return model, arch


def extract_and_save(model, arch: dict, output_path: str):
    """Extract weights and save as pkl."""
    print("\nExtracting weights...")
    weights = model.get_weights()
    print(f"  Weight arrays: {len(weights)}")
    for i, w in enumerate(weights):
        print(f"    [{i}] shape={w.shape}, dtype={w.dtype}")

    task = arch['task']
    if task == 'classification':
        metadata = {
            'num_classes': arch['num_classes'],
            'class_names': arch.get('class_names', []),
        }
    else:
        metadata = {
            'output_dim':              arch['output_dim'],
            'decision_threshold_days': arch.get('decision_threshold_days', 1.0),
        }

    model_data = {
        'weights':      weights,
        'architecture': arch,
        'metadata':     metadata,
    }

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'wb') as f:
        pickle.dump(model_data, f, protocol=4)

    mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\n✓ Saved: {output_path}  ({mb:.1f} MB)")


def verify_pkl(pkl_path: str):
    """Rebuild the model from pkl and run a test forward pass."""
    print("\nVerifying pkl...")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    arch    = data['architecture']
    weights = data['weights']
    task    = arch.get('task', 'classification')
    head    = arch.get('head', {})

    # --- encoder ---
    tracks_in = tf.keras.Input(shape=(arch['max_tracks'], arch['n_features']))
    x = tf.keras.layers.Flatten()(tracks_in)

    for i, units in enumerate(arch['encoder_layers']):
        x = tf.keras.layers.Dense(units)(x)
        x = tf.keras.layers.Activation(arch['activation'])(x)
        d = arch['dropout'][i] if i < len(arch['dropout']) else 0.0
        if d > 0:
            x = tf.keras.layers.Dropout(d)(x)

    x = tf.keras.layers.Dense(arch['latent_dim'])(x)

    # --- head hidden layers (auto-read from arch['head']) ---
    for units in (head.get('hidden_layers') or []):
        x = tf.keras.layers.Dense(units)(x)
        x = tf.keras.layers.Activation(head.get('activation', 'relu'))(x)

    # --- output layer ---
    if task == 'classification':
        output = tf.keras.layers.Dense(arch['num_classes'])(x)
    else:
        output = tf.keras.layers.Dense(arch.get('output_dim', 1))(x)

    if arch.get('output_activation'):
        output = tf.keras.layers.Activation(arch['output_activation'])(output)

    rebuilt = tf.keras.Model(inputs=tracks_in, outputs=output)
    rebuilt.set_weights(weights)

    dummy = np.random.randn(4, arch['max_tracks'], arch['n_features']).astype(np.float32)
    pred  = rebuilt(dummy, training=False).numpy()

    print(f"  Rebuilt params:  {rebuilt.count_params():,}")
    print(f"  Test prediction: input(4,{arch['max_tracks']},{arch['n_features']}) → {pred.shape}")

    regression_mode = arch.get('regression_mode', 'unbinned')
    if task == 'classification':
        # output_activation='softmax' is already applied in the rebuilt model
        print(f"  y_prob (flood class prob): {pred[:, 1]}")
        print(f"  Row sums (should be ~1.0): {pred.sum(axis=1)}")
    elif regression_mode == 'binned':
        probs = np.exp(pred - pred.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        print(f"  Softmax output shape: {probs.shape}  (n_bins={probs.shape[1]})")
        print(f"  P(bin 0) samples:    {probs[:, 0]}")
        print(f"  y_prob=1-P(bin0):    {1.0 - probs[:, 0]}")
    else:
        print(f"  Predictions (count): {pred.flatten()}")
        print(f"  All non-negative: {(pred >= 0).all()}")

    print("✓ Verification passed!")


def main():
    print("=" * 60)
    print(f"Model → pkl conversion  [{TASK_TYPE}]")
    print("=" * 60)

    model, arch = build_and_load_model()
    extract_and_save(model, arch, OUTPUT_PKL)
    verify_pkl(OUTPUT_PKL)

    print("\n✓ Done:", OUTPUT_PKL)


if __name__ == '__main__':
    main()
