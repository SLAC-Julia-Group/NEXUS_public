"""
Prepare GW anomaly detection datasets.

Transforms raw GW data (2, 200) to track-like format (30, 6) and splits into
train/val/test for background, and test-only for BBH and SGLF anomalies.

Usage:
    python GW_challenge/scripts/prepare_gw_data.py --config GW_challenge/configs/gw_ad_data_prep.yaml
    python GW_challenge/scripts/prepare_gw_data.py --config GW_challenge/configs/gw_ad_data_prep.yaml --stats-only
"""

import sys
import os
import argparse
import numpy as np
from pathlib import Path

# Add parent directory to import project modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from GW_challenge.src.utils import SimpleConfig
from GW_challenge.src.gw_transform import (
    process_gw_dataset,
    get_feature_statistics,
    print_feature_statistics
)


def load_raw_data(config: SimpleConfig) -> dict:
    """Load raw GW data files."""
    data_path = Path(config.data_path)

    print("\n" + "=" * 80)
    print("LOADING RAW DATA")
    print("=" * 80)

    # Load background (NPZ format)
    bg_file = data_path / config.background_file
    print(f"\nLoading background from: {bg_file}")
    background = np.load(bg_file)['data']
    print(f"  Shape: {background.shape}, Total: {len(background):,} samples")

    # Load BBH (NPY format)
    bbh_file = data_path / config.bbh_file
    print(f"\nLoading BBH from: {bbh_file}")
    bbh = np.load(bbh_file)
    print(f"  Shape: {bbh.shape}, Total: {len(bbh):,} samples")

    # Load SGLF (NPY format)
    sglf_file = data_path / config.sglf_file
    print(f"\nLoading SGLF from: {sglf_file}")
    sglf = np.load(sglf_file)
    print(f"  Shape: {sglf.shape}, Total: {len(sglf):,} samples")

    print("\n✓ All data loaded successfully")

    return {'background': background, 'bbh': bbh, 'sglf': sglf}


def split_data(data: np.ndarray,
               signal_name: str,
               split_config: dict,
               global_seed: int) -> dict:
    """
    Split data into train/val/test or test-only based on configuration.

    Args:
        data: Input data array (N, 2, 200)
        signal_name: Name of signal type (for logging)
        split_config: Configuration dict with 'split_mode', fractions, and optional seed
        global_seed: Global random seed (used if split_config['random_seed'] is None)

    Returns:
        Dictionary with split data. Keys depend on split_mode:
        - 'train_val_test': {'train': array, 'val': array, 'test': array}
        - 'test_only': {'test': array}
    """
    print("\n" + "=" * 80)
    print(f"SPLITTING {signal_name.upper()} DATA")
    print("=" * 80)

    n_total = len(data)
    split_mode = split_config.get('split_mode', 'test_only')

    print(f"\nSplit mode: {split_mode}")

    if split_mode == 'test_only':
        # All data goes to test
        print(f"  Total: {n_total:,} → Test: {n_total:,}")
        return {'test': data}

    elif split_mode == 'train_val_test':
        # Split into train/val/test
        train_frac = split_config['train_fraction']
        val_frac = split_config['val_fraction']
        test_frac = split_config['test_fraction']

        # Validate fractions
        assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6, \
            f"Fractions must sum to 1.0, got {train_frac + val_frac + test_frac}"

        # Calculate split indices
        n_train = int(n_total * train_frac)
        n_val = int(n_total * val_frac)
        n_test = n_total - n_train - n_val

        print(f"  Total: {n_total:,} | Train: {n_train:,} | Val: {n_val:,} | Test: {n_test:,}")

        # Set random seed (use signal-specific or global)
        seed = split_config.get('random_seed')
        if seed is None:
            seed = global_seed
        np.random.seed(seed)
        print(f"  Random seed: {seed}")

        # Shuffle and split
        indices = np.arange(n_total)
        np.random.shuffle(indices)

        return {
            'train': data[indices[:n_train]],
            'val': data[indices[n_train:n_train + n_val]],
            'test': data[indices[n_train + n_val:]]
        }

    else:
        raise ValueError(f"Unknown split_mode: {split_mode}")


def process_and_save_dataset(data: np.ndarray,
                             config: SimpleConfig,
                             output_path: Path,
                             dataset_name: str,
                             compute_stats: bool = False) -> dict:
    """Process GW dataset and save to NPZ format."""
    print(f"\n{'=' * 80}")
    print(f"PROCESSING: {dataset_name}")
    print(f"{'=' * 80}")

    # Transform data (pass full config for preprocessing)
    processed = process_gw_dataset(
        data,
        config={
            'n_segments': config.n_segments,
            'segment_length': config.segment_length,
            'sampling_rate': config.sampling_rate,
            'gw_preprocessing': getattr(config, 'gw_preprocessing', None),
            'gw_features': config.gw_features,
            'feature_order': getattr(config, 'feature_order', None)
        },
        verbose=True
    )

    # Compute statistics if requested
    stats = None
    if compute_stats:
        print("\nComputing feature statistics...")
        stats = get_feature_statistics(processed['tracks'], config.gw_features)
        print_feature_statistics(stats)

    # Save to NPZ
    output_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\nSaving to: {output_path}")

    np.savez_compressed(
        output_path,
        tracks=processed['tracks'],
        tracks_masks=processed['tracks_masks']
    )

    # Verify saved file
    saved_size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"✓ Saved {len(processed['tracks']):,} samples ({saved_size_mb:.2f} MB)")

    return stats


def main():
    parser = argparse.ArgumentParser(description='Prepare GW anomaly detection datasets')
    parser.add_argument('--config', type=str,
                        default='GW_challenge/configs/gw_ad_data_prep.yaml',
                        help='Path to config file')
    parser.add_argument('--stats-only', action='store_true',
                        help='Only compute and print statistics without saving')
    args = parser.parse_args()

    # Load configuration
    print("\n" + "=" * 80)
    print("GW ANOMALY DETECTION - DATA PREPARATION")
    print("=" * 80)
    print(f"\nLoading config from: {args.config}")

    config = SimpleConfig.from_yaml(args.config)
    print(f"Config name: {config.name}")

    # Load raw data
    raw_data = load_raw_data(config)

    # If stats-only mode, compute statistics without saving
    if args.stats_only:
        print("\n" + "=" * 80)
        print("STATS-ONLY MODE")
        print("=" * 80)
        print("\nProcessing small sample for statistics...")

        # Use first 1000 background samples
        processed = process_gw_dataset(
            raw_data['background'][:1000],
            config={
                'n_segments': config.n_segments,
                'segment_length': config.segment_length,
                'sampling_rate': config.sampling_rate
            },
            verbose=True
        )

        stats = get_feature_statistics(processed['tracks'], config.gw_features)
        print_feature_statistics(stats)

        print("\n✓ Use these statistics to design preprocessing in config file.")
        return

    # Full processing pipeline
    output_base = Path(config.output_dir)

    # Get split configurations
    split_config = getattr(config, 'split_config', None)
    if split_config is None:
        raise ValueError("split_config not found in config file")

    global_seed = config.random_seed

    # Process all signal types
    signal_types = ['background', 'bbh', 'sglf']
    all_splits = {}
    all_stats = {}

    for signal_type in signal_types:
        print(f"\n{'=' * 80}")
        print(f"PROCESSING: {signal_type.upper()}")
        print(f"{'=' * 80}")

        # Get split configuration for this signal
        if signal_type not in split_config:
            raise ValueError(f"split_config for '{signal_type}' not found in config file")

        signal_split_config = split_config[signal_type]

        # Split data according to configuration
        splits = split_data(
            raw_data[signal_type],
            signal_type,
            signal_split_config,
            global_seed
        )
        all_splits[signal_type] = splits

        # Process and save each split
        for split_name, data_array in splits.items():
            output_path = output_base / signal_type / f'{split_name}.npz'

            # Compute stats only for train split of background
            compute_stats = (signal_type == 'background' and split_name == 'train')

            stats = process_and_save_dataset(
                data_array, config, output_path,
                f'{signal_type.upper()} {split_name.upper()}',
                compute_stats=compute_stats
            )

            if stats is not None:
                all_stats[signal_type] = stats

    # Final summary
    print("\n" + "=" * 80)
    print("DATA PREPARATION COMPLETED")
    print("=" * 80)

    print(f"\nOutput directory: {output_base}")
    print("\nDataset structure:")

    for signal_type in signal_types:
        splits = all_splits[signal_type]
        split_summary = " | ".join([f"{k}: {len(v):,}" for k, v in splits.items()])
        print(f"  {signal_type:12s} - {split_summary}")

    if 'background' in all_stats:
        print_feature_statistics(all_stats['background'])

    print("\n✓ All done!")


if __name__ == '__main__':
    main()
