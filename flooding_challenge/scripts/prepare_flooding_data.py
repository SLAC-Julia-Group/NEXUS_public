"""
Prepare flooding prediction datasets.

Transforms sea level time series (168,) to track-like format (30, 6) and splits into
train/val/test for training stations, and full test + seed intervals for testing stations.

Usage:
    python flooding_challenge/scripts/prepare_flooding_data.py \\
        --config flooding_challenge/configs/flooding_data_prep.yaml

    python flooding_challenge/scripts/prepare_flooding_data.py \\
        --config flooding_challenge/configs/flooding_data_prep.yaml --stats-only
"""

import sys
import os
import argparse
import numpy as np
import scipy.io
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, Tuple, List

# Add parent directory to import project modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from flooding_challenge.src.utils import SimpleConfig
from flooding_challenge.src.flooding_transform import (
    process_flooding_dataset,
    get_feature_statistics,
    print_feature_statistics
)


def load_flooding_data(config: SimpleConfig) -> Dict:
    """
    Load flooding data from .mat files.

    Returns:
        Dictionary with:
        - 'sltg': (n_hours, 12) sea level time series
        - 't': (n_hours,) timestamps
        - 'station_names': (12,) station names
        - 'latitudes': (12,) latitudes
        - 'longitudes': (12,) longitudes
        - 'thresholds': (12,) flooding thresholds
        - 'seed_intervals': List of (start_date, end_date) tuples
    """
    data_path = Path(config.data_path)

    print("\n" + "=" * 80)
    print("LOADING RAW DATA")
    print("=" * 80)

    # Load main data file
    mat_file = data_path / config.mat_file
    print(f"\nLoading main data from: {mat_file}")
    mat_data = scipy.io.loadmat(str(mat_file))

    sltg = mat_data['sltg']  # (n_hours, 12)
    t = mat_data['t'].flatten()  # (n_hours,)
    station_names = [s[0] for s in mat_data['sname'][0]]  # List of 12 names
    latitudes = mat_data['lattg'].flatten()  # (12,)
    longitudes = mat_data['lontg'].flatten()  # (12,)

    print(f"  Time series shape: {sltg.shape}")
    print(f"  Time range: {len(t):,} hours")
    print(f"  Stations: {len(station_names)}")

    # Load thresholds
    threshold_file = data_path / config.threshold_file
    print(f"\nLoading thresholds from: {threshold_file}")
    threshold_data = scipy.io.loadmat(str(threshold_file))
    thresholds = threshold_data['thminor_stnd'].flatten()  # (12,)

    print(f"  Thresholds: {thresholds}")

    # Load seed intervals
    seed_file = data_path / config.seed_intervals_file
    print(f"\nLoading seed intervals from: {seed_file}")
    seed_intervals = []
    with open(seed_file, 'r') as f:
        lines = f.readlines()[1:]  # Skip header
        for line in lines:
            parts = line.strip().split('\t')
            if len(parts) == 2:
                start_date = datetime.strptime(parts[0], '%m/%d/%Y')
                end_date = datetime.strptime(parts[1], '%m/%d/%Y')
                seed_intervals.append((start_date, end_date))

    print(f"  Seed intervals: {len(seed_intervals)}")
    for i, (start, end) in enumerate(seed_intervals[:3]):
        print(f"    Seed {i+1}: {start.strftime('%Y-%m-%d')} to {end.strftime('%Y-%m-%d')}")
    if len(seed_intervals) > 3:
        print(f"    ... ({len(seed_intervals) - 3} more)")

    # Validate data
    print("\nValidating data...")

    # Check for NaN values
    nan_mask = np.isnan(sltg)
    if nan_mask.any():
        n_nan_total = nan_mask.sum()
        pct_nan = 100 * n_nan_total / sltg.size
        print(f"  Found {n_nan_total:,} NaN values ({pct_nan:.2f}% of total)")

        # Per-station NaN statistics
        print(f"  NaN values per station:")
        for i, sname in enumerate(station_names):
            n_nan_station = nan_mask[:, i].sum()
            pct_station = 100 * n_nan_station / len(sltg)
            if n_nan_station > 0:
                print(f"    {sname}: {n_nan_station:,} ({pct_station:.2f}%)")

        # Interpolate NaN values (linear interpolation)
        print(f"\n  Applying linear interpolation to fill NaN values...")
        for i in range(sltg.shape[1]):
            station_data = sltg[:, i]
            nan_indices = np.where(np.isnan(station_data))[0]

            if len(nan_indices) > 0:
                # Find valid (non-NaN) indices
                valid_indices = np.where(~np.isnan(station_data))[0]

                if len(valid_indices) > 0:
                    # Interpolate NaN values using linear interpolation
                    sltg[nan_indices, i] = np.interp(nan_indices, valid_indices, station_data[valid_indices])

        # Verify interpolation worked
        remaining_nan = np.isnan(sltg).sum()
        if remaining_nan > 0:
            print(f"  ⚠ Warning: {remaining_nan} NaN values remain after interpolation")
            # Fill remaining NaNs with station mean (for edge cases)
            for i in range(sltg.shape[1]):
                station_mean = np.nanmean(sltg[:, i])
                sltg[np.isnan(sltg[:, i]), i] = station_mean

        print(f"  ✓ All NaN values filled via interpolation")

    # Check for infinite values
    if np.isinf(sltg).any():
        raise ValueError("Found infinite values in sea level data")

    print("✓ Data validation completed")

    print("\n✓ All data loaded successfully")

    return {
        'sltg': sltg,
        't': t,
        'station_names': station_names,
        'latitudes': latitudes,
        'longitudes': longitudes,
        'thresholds': thresholds,
        'seed_intervals': seed_intervals
    }


def find_seed_interval_indices(timestamps: np.ndarray,
                               seed_intervals: List[Tuple[datetime, datetime]],
                               history_hours: int = 168) -> List[int]:
    """
    Find window start indices corresponding to seed intervals.

    Args:
        timestamps: Array of datetime timestamps
        seed_intervals: List of (start_date, end_date) tuples for 7-day historical windows
        history_hours: History window length (168 hours)

    Returns:
        List of indices where historical windows match seed intervals
    """
    # Convert timestamps to datetime if needed
    if not isinstance(timestamps[0], datetime):
        # Assuming timestamps are in MATLAB datenum format
        # MATLAB datenum starts from Jan 1, 0000 (not Unix epoch)
        base_date = datetime(1970, 1, 1)  # Adjust based on actual timestamp format
        timestamps = [base_date + timedelta(days=t) for t in timestamps]

    indices = []
    for start_date, end_date in seed_intervals:
        # Find the index where the historical window matches
        # The window should start at start_date and end at end_date
        for i, ts in enumerate(timestamps):
            window_start = ts
            window_end = timestamps[min(i + history_hours - 1, len(timestamps) - 1)]

            # Check if this window matches the seed interval (with some tolerance)
            if (abs((window_start - start_date).total_seconds()) < 3600 and
                abs((window_end - end_date).total_seconds()) < 3600):
                indices.append(i)
                break

    return indices


def generate_sliding_windows(timeseries: np.ndarray,
                             timestamps: np.ndarray,
                             history_hours: int = 168,
                             forecast_hours: int = 336,
                             step_size: int = 24) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate sliding windows from time series.

    Args:
        timeseries: (n_hours,) array of sea level values
        timestamps: (n_hours,) array of timestamps (for tracking event start times)
        history_hours: Historical window length (default: 168 = 7 days)
        forecast_hours: Forecast window length (default: 336 = 14 days)
        step_size: Step size between windows in hours (default: 24 = 1 day)

    Returns:
        historical_windows: (n_samples, history_hours) array
        forecast_windows: (n_samples, forecast_hours) array
        start_times: (n_samples,) array of start timestamps for each window
    """
    total_window = history_hours + forecast_hours
    n_samples = (len(timeseries) - total_window) // step_size + 1

    historical_windows = np.zeros((n_samples, history_hours), dtype=np.float32)
    forecast_windows = np.zeros((n_samples, forecast_hours), dtype=np.float32)
    start_times = np.zeros(n_samples, dtype=np.float64)

    for i in range(n_samples):
        start_idx = i * step_size
        hist_end = start_idx + history_hours
        forecast_end = start_idx + total_window

        historical_windows[i] = timeseries[start_idx:hist_end]
        forecast_windows[i] = timeseries[hist_end:forecast_end]
        start_times[i] = timestamps[start_idx]  # Record start time of historical window

    return historical_windows, forecast_windows, start_times


def compute_labels(forecast_windows: np.ndarray,
                  threshold: float,
                  min_exceedance_days: int = 7) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute binary and count labels from forecast windows.

    Per challenge specification: A flooding day has at least ONE (1) hour of flooding event.

    Args:
        forecast_windows: (n_samples, 336) array (14 days × 24 hours)
        threshold: Station-specific flooding threshold
        min_exceedance_days: Minimum days with flooding for binary label=1 (default: 7)

    Returns:
        labels_binary: (n_samples,) int32 array {0, 1}
        labels_count: (n_samples,) int32 array {0-14} - number of flooding days
    """
    n_samples = forecast_windows.shape[0]
    n_days = 14
    hours_per_day = 24

    # Reshape to (n_samples, 14 days, 24 hours)
    daily_data = forecast_windows.reshape(n_samples, n_days, hours_per_day)

    # For each day: check if ANY hour exceeds threshold
    # If any hour > threshold → flooding day
    is_flood_day = np.any(daily_data > threshold, axis=2)  # (n_samples, 14)

    # Count flooding days
    flood_day_count = is_flood_day.sum(axis=1)  # (n_samples,)

    # Binary label: 1 if >= min_exceedance_days, else 0
    labels_binary = (flood_day_count >= min_exceedance_days).astype(np.int32)
    labels_count = flood_day_count.astype(np.int32)

    return labels_binary, labels_count


def stratified_temporal_split(n_samples: int,
                              n_blocks: int = 100,
                              train_frac: float = 0.70,
                              val_frac: float = 0.15,
                              test_frac: float = 0.15,
                              random_seed: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Split data into train/val/test using stratified temporal blocks.

    Ensures:
    - All splits are time-uniform (cover full time range evenly)
    - Minimal overlap between splits (block-wise separation)
    - Avoids temporal bias

    Args:
        n_samples: Total number of samples
        n_blocks: Number of temporal blocks to divide data into
        train_frac, val_frac, test_frac: Fractions for each split
        random_seed: Random seed for reproducibility

    Returns:
        train_indices, val_indices, test_indices
    """
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6, \
        f"Fractions must sum to 1.0, got {train_frac + val_frac + test_frac}"

    block_size = n_samples // n_blocks
    train_idx, val_idx, test_idx = [], [], []

    for block_i in range(n_blocks):
        start = block_i * block_size
        end = start + block_size if block_i < n_blocks - 1 else n_samples

        block_indices = np.arange(start, end)
        n_block = len(block_indices)

        # Within each block: split by fractions
        train_end = int(n_block * train_frac)
        val_end = int(n_block * (train_frac + val_frac))

        train_idx.extend(block_indices[:train_end])
        val_idx.extend(block_indices[train_end:val_end])
        test_idx.extend(block_indices[val_end:])

    return np.array(train_idx), np.array(val_idx), np.array(test_idx)


def process_station(station_idx: int,
                   station_name: str,
                   is_training: bool,
                   data_dict: Dict,
                   config: SimpleConfig) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Process a single station: generate windows, compute features, split data.

    Args:
        station_idx: Station index (0-11)
        station_name: Station name
        is_training: True for training stations, False for testing stations
        data_dict: Dictionary from load_flooding_data()
        config: Configuration object

    Returns:
        Dictionary with splits: {'train': {...}, 'val': {...}, 'test': {...}}
        Each split contains: {'tracks', 'tracks_masks', 'labels_binary', 'targets_labels_count'}

        Testing stations also include 'seed_intervals' split
    """
    print("\n" + "=" * 80)
    print(f"PROCESSING STATION: {station_name} ({'TRAINING' if is_training else 'TESTING'})")
    print("=" * 80)

    # Extract station data
    timeseries = data_dict['sltg'][:, station_idx]
    threshold = data_dict['thresholds'][station_idx]
    longitude = data_dict['longitudes'][station_idx]
    lon_min = data_dict['longitudes'].min()
    lon_max = data_dict['longitudes'].max()

    print(f"\nStation info:")
    print(f"  Longitude: {longitude:.4f}° (normalized dt)")
    print(f"  Threshold: {threshold:.4f} m")
    print(f"  Time series length: {len(timeseries):,} hours")

    # Generate sliding windows
    print(f"\nGenerating sliding windows...")
    timestamps = data_dict['t']  # Get timestamps for tracking event start times
    hist_windows, forecast_windows, start_times = generate_sliding_windows(
        timeseries,
        timestamps,
        history_hours=config.history_days * 24,
        forecast_hours=config.forecast_days * 24,
        step_size=config.step_size_hours
    )

    print(f"  Historical windows: {hist_windows.shape}")
    print(f"  Forecast windows: {forecast_windows.shape}")
    print(f"  Start times: {start_times.shape} (for traceability)")

    # Compute labels
    print(f"\nComputing labels...")
    labels_binary, labels_count = compute_labels(
        forecast_windows,
        threshold,
        min_exceedance_days=config.min_exceedance_days
    )

    n_flood = (labels_binary == 1).sum()
    n_no_flood = (labels_binary == 0).sum()
    print(f"  Binary labels: {labels_binary.shape}")
    print(f"    Class 0 (No Flood): {n_no_flood:,} ({100*n_no_flood/len(labels_binary):.1f}%)")
    print(f"    Class 1 (Flood): {n_flood:,} ({100*n_flood/len(labels_binary):.1f}%)")
    print(f"  Count labels: min={labels_count.min()}, max={labels_count.max()}, mean={labels_count.mean():.2f}")

    # Process windows to tracks
    print(f"\nTransforming to track format...")
    processed = process_flooding_dataset(
        data=hist_windows,
        station_longitude=longitude,
        lon_min=lon_min,
        lon_max=lon_max,
        config=config,
        batch_size=10000,
        verbose=True
    )

    tracks = processed['tracks']
    masks = processed['tracks_masks']

    # Split data
    results = {}
    n_total = len(tracks)

    if is_training:
        # Training station: stratified temporal split
        print(f"\nStratified temporal split (time-uniform, minimal overlap)...")
        train_idx, val_idx, test_idx = stratified_temporal_split(
            n_samples=n_total,
            n_blocks=config.n_temporal_blocks,
            train_frac=config.train_fraction,
            val_frac=config.val_fraction,
            test_frac=config.test_fraction,
            random_seed=config.random_seed
        )

        print(f"  Train: {len(train_idx):,} samples ({100*len(train_idx)/n_total:.1f}%)")
        print(f"  Val:   {len(val_idx):,} samples ({100*len(val_idx)/n_total:.1f}%)")
        print(f"  Test:  {len(test_idx):,} samples ({100*len(test_idx)/n_total:.1f}%)")

        results['train'] = {
            'tracks': tracks[train_idx],
            'tracks_masks': masks[train_idx],
            'labels_binary': labels_binary[train_idx],
            'targets_labels_count': labels_count[train_idx].astype(np.float32),
            'start_times': start_times[train_idx]
        }
        results['val'] = {
            'tracks': tracks[val_idx],
            'tracks_masks': masks[val_idx],
            'labels_binary': labels_binary[val_idx],
            'targets_labels_count': labels_count[val_idx].astype(np.float32),
            'start_times': start_times[val_idx]
        }
        results['test'] = {
            'tracks': tracks[test_idx],
            'tracks_masks': masks[test_idx],
            'labels_binary': labels_binary[test_idx],
            'targets_labels_count': labels_count[test_idx].astype(np.float32),
            'start_times': start_times[test_idx]
        }

        # Note: Training stations do NOT need seed_intervals
        # Per challenge: seed intervals are for TESTING models, not training
        print(f"  Training station: no seed_intervals (can use any time window for training)")

    else:
        # Testing station: full test + seed intervals
        print(f"\nTesting station: saving full test set + seed intervals...")
        print(f"  Full test: {n_total:,} samples")

        results['test'] = {
            'tracks': tracks,
            'tracks_masks': masks,
            'labels_binary': labels_binary,
            'targets_labels_count': labels_count.astype(np.float32),
            'start_times': start_times
        }

        # Extract seed intervals based on actual seed dates
        print(f"  Extracting seed intervals based on seed dates...")
        seed_intervals = data_dict['seed_intervals']
        seed_indices = []

        for seed_start, seed_end in seed_intervals:
            # Find the window that starts closest to seed_start
            time_diffs = np.abs(start_times - seed_start.timestamp())
            closest_idx = np.argmin(time_diffs)
            seed_indices.append(closest_idx)

        seed_indices = np.array(seed_indices)
        print(f"  Seed intervals: {len(seed_indices)} samples matched to seed dates")

        results['seed_intervals'] = {
            'tracks': tracks[seed_indices],
            'tracks_masks': masks[seed_indices],
            'labels_binary': labels_binary[seed_indices],
            'targets_labels_count': labels_count[seed_indices].astype(np.float32),
            'start_times': start_times[seed_indices]
        }

    return results


def save_processed_data(station_name: str,
                       is_training: bool,
                       processed_data: Dict[str, Dict],
                       config: SimpleConfig):
    """Save processed data to NPZ files."""
    output_dir = Path(config.output_dir) / f"station_{station_name}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nSaving processed data to: {output_dir}")

    for split_name, split_data in processed_data.items():
        output_file = output_dir / f"{split_name}.npz"
        np.savez_compressed(
            output_file,
            **split_data
        )
        print(f"  ✓ {split_name}.npz: {split_data['tracks'].shape}")

    print(f"✓ Saved all splits for {station_name}")


def merge_by_label_binary(output_dir: Path, config: SimpleConfig):
    """
    Merge processed station data by binary label (flood/no_flood).

    Reorganizes data for direct use with multi_dataset_loader:
        flooding_by_label/
        ├── flood/
        │   ├── train.npz
        │   ├── val.npz
        │   └── test.npz
        └── no_flood/
            ├── train.npz
            ├── val.npz
            └── test.npz
    """
    print("\n" + "=" * 80)
    print("MERGING DATA BY BINARY LABEL (flood/no_flood)")
    print("=" * 80)

    merged_dir = Path(config.output_dir) / 'flooding_by_label'

    # Create class directories
    flood_dir = merged_dir / 'flood'
    no_flood_dir = merged_dir / 'no_flood'
    flood_dir.mkdir(parents=True, exist_ok=True)
    no_flood_dir.mkdir(parents=True, exist_ok=True)

    # Process each split: train, val, test
    for split_name in ['train', 'val', 'test']:
        print(f"\nProcessing {split_name} split...")

        flood_tracks = []
        flood_masks = []
        flood_labels_binary = []
        flood_targets_labels_count = []
        flood_start_times = []
        flood_station_ids = []

        no_flood_tracks = []
        no_flood_masks = []
        no_flood_labels_binary = []
        no_flood_targets_labels_count = []
        no_flood_start_times = []
        no_flood_station_ids = []

        # Collect from training stations
        for station_id, station_name in enumerate(config.stations['training']):
            station_dir = Path(config.output_dir) / f"station_{station_name}"
            split_file = station_dir / f"{split_name}.npz"

            if not split_file.exists():
                print(f"  ⚠ Warning: {split_file} not found, skipping")
                continue

            data = np.load(split_file)
            flood_mask = data['labels_binary'] == 1
            n_flood = flood_mask.sum()
            n_no_flood = (~flood_mask).sum()

            print(f"  {station_name}: {n_flood:,} flood, {n_no_flood:,} no flood")

            # Collect flood samples
            if n_flood > 0:
                flood_tracks.append(data['tracks'][flood_mask])
                flood_masks.append(data['tracks_masks'][flood_mask])
                flood_labels_binary.append(data['labels_binary'][flood_mask])
                flood_targets_labels_count.append(data['targets_labels_count'][flood_mask])
                flood_start_times.append(data['start_times'][flood_mask])
                flood_station_ids.append(np.full(n_flood, station_id, dtype=np.int32))

            # Collect no flood samples
            if n_no_flood > 0:
                no_flood_tracks.append(data['tracks'][~flood_mask])
                no_flood_masks.append(data['tracks_masks'][~flood_mask])
                no_flood_labels_binary.append(data['labels_binary'][~flood_mask])
                no_flood_targets_labels_count.append(data['targets_labels_count'][~flood_mask])
                no_flood_start_times.append(data['start_times'][~flood_mask])
                no_flood_station_ids.append(np.full(n_no_flood, station_id, dtype=np.int32))

        # Collect from testing stations (test split only)
        if split_name == 'test':
            print(f"  Including testing stations...")
            for station_id, station_name in enumerate(config.stations['testing']):
                station_dir = Path(config.output_dir) / f"station_{station_name}"
                test_file = station_dir / 'test.npz'

                if not test_file.exists():
                    print(f"  ⚠ Warning: {test_file} not found, skipping")
                    continue

                data = np.load(test_file)
                flood_mask = data['labels_binary'] == 1
                n_flood = flood_mask.sum()
                n_no_flood = (~flood_mask).sum()

                print(f"    {station_name}: {n_flood:,} flood, {n_no_flood:,} no flood")

                # Use station_id offset by number of training stations
                station_id_offset = station_id + len(config.stations['training'])

                if n_flood > 0:
                    flood_tracks.append(data['tracks'][flood_mask])
                    flood_masks.append(data['tracks_masks'][flood_mask])
                    flood_labels_binary.append(data['labels_binary'][flood_mask])
                    flood_targets_labels_count.append(data['targets_labels_count'][flood_mask])
                    flood_start_times.append(data['start_times'][flood_mask])
                    flood_station_ids.append(np.full(n_flood, station_id_offset, dtype=np.int32))

                if n_no_flood > 0:
                    no_flood_tracks.append(data['tracks'][~flood_mask])
                    no_flood_masks.append(data['tracks_masks'][~flood_mask])
                    no_flood_labels_binary.append(data['labels_binary'][~flood_mask])
                    no_flood_targets_labels_count.append(data['targets_labels_count'][~flood_mask])
                    no_flood_start_times.append(data['start_times'][~flood_mask])
                    no_flood_station_ids.append(np.full(n_no_flood, station_id_offset, dtype=np.int32))

        # Save flood class
        if flood_tracks:
            flood_file = flood_dir / f'{split_name}.npz'
            np.savez_compressed(
                flood_file,
                tracks=np.concatenate(flood_tracks, axis=0),
                tracks_masks=np.concatenate(flood_masks, axis=0),
                labels_binary=np.concatenate(flood_labels_binary, axis=0),
                targets_labels_count=np.concatenate(flood_targets_labels_count, axis=0),
                start_times=np.concatenate(flood_start_times, axis=0),
                station_ids=np.concatenate(flood_station_ids, axis=0)
            )
            print(f"  ✓ Saved flood/{split_name}.npz: {np.concatenate(flood_tracks, axis=0).shape}")
        else:
            print(f"  ⚠ Warning: No flood samples for {split_name}")

        # Save no_flood class
        if no_flood_tracks:
            no_flood_file = no_flood_dir / f'{split_name}.npz'
            np.savez_compressed(
                no_flood_file,
                tracks=np.concatenate(no_flood_tracks, axis=0),
                tracks_masks=np.concatenate(no_flood_masks, axis=0),
                labels_binary=np.concatenate(no_flood_labels_binary, axis=0),
                targets_labels_count=np.concatenate(no_flood_targets_labels_count, axis=0),
                start_times=np.concatenate(no_flood_start_times, axis=0),
                station_ids=np.concatenate(no_flood_station_ids, axis=0)
            )
            print(f"  ✓ Saved no_flood/{split_name}.npz: {np.concatenate(no_flood_tracks, axis=0).shape}")
        else:
            print(f"  ⚠ Warning: No no_flood samples for {split_name}")

    print(f"\n✓ Binary label merge complete: {merged_dir}")
    print(f"  Structure compatible with multi_dataset_loader configuration")


def main():
    parser = argparse.ArgumentParser(description='Prepare flooding prediction datasets')
    parser.add_argument('--config', required=True, help='Path to config YAML file')
    parser.add_argument('--stats-only', action='store_true',
                       help='Only compute and print statistics (no data processing)')
    parser.add_argument('--merge-by-label', action='store_true',
                       help='Merge processed data by binary labels (flood/no_flood) after processing')
    args = parser.parse_args()

    # Load configuration
    config = SimpleConfig.from_yaml(args.config)

    # Load raw data
    data_dict = load_flooding_data(config)

    if args.stats_only:
        print("\n" + "=" * 80)
        print("STATS-ONLY MODE (no data will be saved)")
        print("=" * 80)
        # TODO: Implement stats-only mode (compute feature statistics on sample data)
        print("\nStats-only mode not yet implemented. Use full processing mode.")
        return

    # Process all stations
    all_stations = config.stations['training'] + config.stations['testing']

    for station_name in all_stations:
        # Find station index
        station_idx = data_dict['station_names'].index(station_name)
        is_training = station_name in config.stations['training']

        # Process station
        processed_data = process_station(
            station_idx=station_idx,
            station_name=station_name,
            is_training=is_training,
            data_dict=data_dict,
            config=config
        )

        # Save processed data
        save_processed_data(
            station_name=station_name,
            is_training=is_training,
            processed_data=processed_data,
            config=config
        )

    print("\n" + "=" * 80)
    print("✓ ALL STATIONS PROCESSED SUCCESSFULLY")
    print("=" * 80)

    # Merge by label if requested
    if args.merge_by_label:
        merge_by_label_binary(Path(config.output_dir), config)

        print("\n" + "=" * 80)
        print("✓ BINARY LABEL MERGING COMPLETE")
        print("=" * 80)


if __name__ == '__main__':
    main()
