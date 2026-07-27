"""
Simplified multi-dataset loader that generates labels on-the-fly.

No need for separate label preparation - just specify datasets in config!

Supports SM MC event weights:
- Auto-detects SM MC data via sm_mc_metadata.json
- Computes physics-correct weights for evaluation
- Returns None for datasets without MC metadata
"""

import json
import numpy as np
import tensorflow as tf
from pathlib import Path
from typing import Dict, List, Tuple, Optional


def _parse_sampling_params(config: dict, split: str) -> Tuple[float, float, float]:
    """
    Parse sampling parameters from dataset config with support for 3 formats.

    Formats supported (in order of precedence):
    1. Per-split detailed (HIGHEST PRIORITY):
       sampling:
         train: {offset: 0.0, limit: 0.1, fraction: 0.5}
         val: {offset: 0.1, limit: 0.1, fraction: 1.0}

    2. Per-split simple:
       sampling:
         train: {fraction: 0.5}
         val: {fraction: 1.0}

    3. Global parameters (BACKWARD COMPATIBLE):
       fraction: 0.5  # Applied to all splits
       data_offset: 0.0  # Applied to all splits
       data_limit: 1.0   # Applied to all splits

    Args:
        config: Dataset configuration dict
        split: Data split ('train', 'val', or 'test')

    Returns:
        (data_offset, data_limit, fraction) tuple
    """
    # Priority 1: Check for per-split sampling config
    if 'sampling' in config and split in config['sampling']:
        split_config = config['sampling'][split]
        offset = split_config.get('offset', 0.0)
        limit = split_config.get('limit', 1.0)
        fraction = split_config.get('fraction', 1.0)
        return offset, limit, fraction

    # Priority 2: Check for global sampling parameters (backward compatible)
    offset = config.get('data_offset', 0.0)
    limit = config.get('data_limit', 1.0)
    fraction = config.get('fraction', 1.0)

    return offset, limit, fraction


def _select_events(
    indices: np.ndarray,
    n_requested: int,
    rng: np.random.RandomState,
    sampling_mode: str,
    allow_oversampling: bool,
    label: str = ""
) -> np.ndarray:
    """
    Core sampling logic: select n_requested events from an index pool.

    Shared by both DSID sampling and event sampling.

    Args:
        indices: Pool of valid indices to select from
        n_requested: Number of events to select
        rng: Random number generator
        sampling_mode: 'random' or 'sequential'
        allow_oversampling: If True, allow replace=True when n_requested > available
        label: Label for error/warning messages

    Returns:
        Array of selected indices

    Raises:
        ValueError: If n_requested > available and allow_oversampling=False
    """
    n_available = len(indices)
    needs_oversampling = n_requested > n_available

    if needs_oversampling and not allow_oversampling:
        raise ValueError(
            f"{label}: Requested {n_requested} events but only {n_available} available. "
            f"Enable allow_oversampling for this split."
        )

    if sampling_mode == 'random':
        selected = rng.choice(indices, size=n_requested, replace=needs_oversampling)
        if needs_oversampling:
            print(f"    ⚠ {label}: Oversampling {n_requested} from {n_available} events (with replacement)")
    elif sampling_mode == 'sequential':
        if needs_oversampling:
            n_repeats = (n_requested // n_available) + 1
            selected = np.tile(indices, n_repeats)[:n_requested]
            print(f"    ⚠ {label}: Oversampling {n_requested} from {n_available} events (cyclic repeat)")
        else:
            selected = indices[:n_requested]
    else:
        raise ValueError(
            f"Invalid sampling_mode '{sampling_mode}'. Must be 'random' or 'sequential'."
        )

    return selected


def _apply_dsid_sampling(
    tracks: np.ndarray,
    masks: np.ndarray,
    dsids: np.ndarray,
    w_raw: np.ndarray,
    w_ss: np.ndarray,
    event_numbers: np.ndarray,
    dsid_sampling: Optional[Dict[str, int]],
    dataset_name: str,
    rng: np.random.RandomState,
    sampling_mode: str = 'random',
    allow_oversampling: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply DSID-level sampling (select N events per DSID).

    Args:
        dsid_sampling: Dict mapping DSID -> num_events (e.g., {'700338': 5000})
        See _select_events for sampling_mode and allow_oversampling details.
    """
    if dsid_sampling is None:
        return tracks, masks, dsids, w_raw, w_ss, event_numbers

    selected_indices = []

    for dsid, n_requested in dsid_sampling.items():
        dsid_indices = np.where(dsids == dsid)[0]

        if len(dsid_indices) == 0:
            raise ValueError(
                f"Dataset '{dataset_name}': DSID '{dsid}' not found in data. "
                f"Available DSIDs: {np.unique(dsids).tolist()}"
            )

        selected = _select_events(
            dsid_indices, n_requested, rng, sampling_mode, allow_oversampling,
            label=f"Dataset '{dataset_name}', DSID '{dsid}'"
        )
        selected_indices.append(selected)

    all_selected = np.concatenate(selected_indices) if selected_indices else np.array([], dtype=int)

    return (
        tracks[all_selected], masks[all_selected], dsids[all_selected],
        w_raw[all_selected], w_ss[all_selected], event_numbers[all_selected]
    )


def _apply_event_sampling(
    tracks: np.ndarray,
    masks: np.ndarray,
    dsids: np.ndarray,
    w_raw: np.ndarray,
    w_ss: np.ndarray,
    event_numbers: np.ndarray,
    n_requested: int,
    dataset_name: str,
    rng: np.random.RandomState,
    sampling_mode: str = 'random',
    allow_oversampling: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Apply event-level sampling (select exactly N events, no DSID grouping).

    Same interface as _apply_dsid_sampling but treats all events as one pool.
    """
    all_indices = np.arange(len(tracks))
    selected = _select_events(
        all_indices, n_requested, rng, sampling_mode, allow_oversampling,
        label=f"Dataset '{dataset_name}'"
    )

    return (
        tracks[selected], masks[selected], dsids[selected],
        w_raw[selected], w_ss[selected], event_numbers[selected]
    )


def _apply_negative_weight_filter(
    tracks: np.ndarray,
    masks: np.ndarray,
    dsids: np.ndarray,
    w_raw: np.ndarray,
    w_ss: np.ndarray,
    event_numbers: np.ndarray,
    should_filter: bool,
    dataset_name: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """
    Filter events with negative weights (for MC only).

    Args:
        tracks, masks, dsids, w_raw, w_ss, event_numbers: Data arrays
        should_filter: If True, remove negative weight events
        dataset_name: Dataset name for logging

    Returns:
        (filtered_tracks, filtered_masks, filtered_dsids, filtered_w_raw,
         filtered_w_ss, filtered_event_numbers, n_before, n_filtered)
    """
    n_before = len(tracks)

    if not should_filter:
        return tracks, masks, dsids, w_raw, w_ss, event_numbers, n_before, 0

    # Filter: keep only events with w_raw >= 0 (or w_raw from real data, which is always 1.0)
    keep_mask = (w_raw >= 0)
    n_filtered = n_before - np.sum(keep_mask)

    return (
        tracks[keep_mask],
        masks[keep_mask],
        dsids[keep_mask],
        w_raw[keep_mask],
        w_ss[keep_mask],
        event_numbers[keep_mask],
        n_before,
        n_filtered
    )


def load_multi_dataset(
    dataset_configs: List[Dict],
    split: str = 'train',
    random_seed: int = 42,
    balance_classes: bool = False,
    load_weights: bool = False,
    train_data_fraction: float = 1.0,
    sampling_mode = None,
    num_classes: Optional[int] = None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Load and combine multiple datasets with automatic label generation.

    Args:
        dataset_configs: List of dataset configurations, each dict with:
            - name: Dataset name (e.g., "background", "signal_ttH")
            - data_dir: Path to processed data directory
            - class_id: Integer class ID (e.g., 0 for background)

            Sampling parameters (3 formats supported):

            Format 1 - Simple (backward compatible):
                fraction: 0.5  # Apply to all splits
                data_offset: 0.0  # Optional, default 0.0
                data_limit: 1.0  # Optional, default 1.0

            Format 2 - Per-split fractions:
                sampling:
                  train: {fraction: 0.5}
                  val: {fraction: 1.0}
                  test: {fraction: 1.0}

            Format 3 - Full control per-split:
                sampling:
                  train: {offset: 0.0, limit: 0.1, fraction: 0.5}
                  val: {offset: 0.1, limit: 0.1, fraction: 1.0}
                  test: {offset: 0.2, limit: 0.1, fraction: 1.0}

        split: Data split ('train', 'val', or 'test')
        random_seed: Random seed for subsampling and shuffling
        balance_classes: If True, subsample to ensure equal class sizes
        load_weights: If True, load and compute MC weights (for evaluation)
        train_data_fraction: Scale factor for train DSID sampling (default: 1.0).
            Only applied when split='train'. All DSID sampling counts are multiplied
            by this factor (floor rounding). For example:
            - 1.0: use full counts (16667 → 16667)
            - 0.5: use 50% (16667 → 8333)
            - 0.2: use 20% (16667 → 3333)

    Returns:
        (tracks, masks, labels, weights)
            tracks: Combined track features (n_events, max_tracks, n_features)
            masks: Combined track masks (n_events, max_tracks)
            labels: One-hot encoded labels (n_events, n_classes)
            weights: MC event weights (n_events,) or None if no SM MC data

    Example (Format 1 - Simple):
        >>> dataset_configs = [
        ...     {'name': 'background', 'data_dir': 'processed_data/bkg', 'fraction': 1.0, 'class_id': 0},
        ...     {'name': 'signal_ttH', 'data_dir': 'processed_data/sig_ttH', 'fraction': 0.5, 'class_id': 1},
        ... ]
        >>> tracks, masks, labels = load_multi_dataset(dataset_configs, split='train')

    Example (Format 3 - Per-split full control):
        >>> dataset_configs = [
        ...     {'name': 'background', 'data_dir': 'processed_data/bkg',
        ...      'sampling': {'train': {'offset': 0.0, 'limit': 0.1, 'fraction': 0.5},
        ...                  'val': {'offset': 0.1, 'limit': 0.05, 'fraction': 1.0}},
        ...      'class_id': 0},
        ...     {'name': 'signal_ttH', 'data_dir': 'processed_data/sig_ttH',
        ...      'sampling': {'train': {'fraction': 1.0}, 'val': {'fraction': 1.0}},
        ...      'class_id': 1}
        ... ]
        >>> tracks, masks, labels = load_multi_dataset(dataset_configs, split='train')
    """
    rng = np.random.RandomState(random_seed)

    # Resolve global sampling mode for this split
    if isinstance(sampling_mode, dict):
        defaults = {'train': 'random', 'val': 'sequential', 'test': 'sequential'}
        resolved_sampling_mode = sampling_mode.get(split, defaults[split])
    elif isinstance(sampling_mode, str):
        resolved_sampling_mode = sampling_mode
    else:
        defaults = {'train': 'random', 'val': 'sequential', 'test': 'sequential'}
        resolved_sampling_mode = defaults[split]

    all_tracks = []
    all_masks = []
    all_labels = []
    all_weights = []
    has_any_weights = False

    # num_classes: use explicit override or infer from dataset count
    # When label_key is used (per-event labels), num_classes must be set explicitly
    if num_classes is None:
        num_classes = len(dataset_configs)

    print(f"\nLoading {split} data from {len(dataset_configs)} datasets...")

    # Load each dataset
    for config in dataset_configs:
        name = config['name']
        data_dir = Path(config['data_dir'])
        # class_id: fixed label for all events in this dataset (standard mode)
        # label_key: per-event label stored in NPZ as targets_{label_key} (b-tag mode)
        class_id = config.get('class_id', None)
        label_key = config.get('label_key', None)
        if class_id is None and label_key is None:
            raise ValueError(f"Dataset '{name}' must specify either 'class_id' or 'label_key'")

        # Parse sampling parameters (supports 3 formats: per-split detailed, per-split simple, global)
        data_offset, data_limit, fraction = _parse_sampling_params(config, split)

        # Load preprocessed data
        data_file = data_dir / f"{split}.npz"
        if not data_file.exists():
            raise FileNotFoundError(
                f"Data file not found: {data_file}\n"
                f"Please run prepare_data.py for dataset '{name}' first."
            )

        data = np.load(data_file, allow_pickle=True)
        tracks = data['tracks']
        masks = data['tracks_masks']

        # Load per-event labels if label_key is specified
        if label_key is not None:
            npz_key = f"targets_{label_key}"
            if npz_key not in data:
                available = [k for k in data.files if k.startswith('targets_')]
                raise KeyError(
                    f"Dataset '{name}': key '{npz_key}' not found in {data_file}.\n"
                    f"Available target keys: {available}\n"
                    f"Make sure prepare_data.py was run with regression_targets "
                    f"containing source: '{label_key}' configured."
                )
            per_event_labels = data[npz_key].astype(np.int32)  # (n_events,) integer class indices
        else:
            per_event_labels = None

        # Load metadata arrays (with backward compatibility for old data format)
        n_events_total = len(tracks)

        if 'dsids' in data:
            # New format: metadata arrays present
            dsids = data['dsids']  # (n_events,) str
            w_raw = data['w_raw']  # (n_events,) float32
            w_ss = data['w_ss']  # (n_events,) float32, nan for train/val
            event_numbers = data['event_numbers']  # (n_events,) int64
        else:
            # Old format: create dummy metadata arrays for backward compatibility
            # Use U50 dtype for cross-version NumPy compatibility
            dsids = np.array(['unknown'] * n_events_total, dtype='U50')
            w_raw = np.ones(n_events_total, dtype=np.float32)
            w_ss = np.full(n_events_total, np.nan, dtype=np.float32)
            event_numbers = np.arange(n_events_total, dtype=np.int64)

        # Check if SM MC data (has sm_mc_metadata.json)
        metadata_file = data_dir / 'sm_mc_metadata.json'
        is_sm_mc = metadata_file.exists()

        # Get DSID sampling config (per split, if specified)
        dsid_sampling = None
        if 'dsid_sampling' in config and split in config['dsid_sampling']:
            dsid_sampling_raw = config['dsid_sampling'][split]

            # Apply train_data_fraction scaling (only for train split)
            if split == 'train' and dsid_sampling_raw is not None and train_data_fraction != 1.0:
                dsid_sampling = {
                    dsid: int(count * train_data_fraction)
                    for dsid, count in dsid_sampling_raw.items()
                }
                print(f"  {name}: Scaling train DSID sampling by {train_data_fraction:.2f}")
            else:
                dsid_sampling = dsid_sampling_raw

        # Get event sampling config (per split, if specified)
        # Like dsid_sampling but without DSID grouping - just specify total event count
        event_sampling_count = None
        if 'event_sampling' in config:
            event_sampling_raw = config['event_sampling']
            if isinstance(event_sampling_raw, dict):
                event_sampling_count = event_sampling_raw.get(split, None)
            elif isinstance(event_sampling_raw, (int, float)):
                event_sampling_count = int(event_sampling_raw)

            # Apply train_data_fraction scaling (only for train split)
            if split == 'train' and event_sampling_count is not None and train_data_fraction != 1.0:
                event_sampling_count = int(event_sampling_count * train_data_fraction)
                print(f"  {name}: Scaling train event sampling by {train_data_fraction:.2f}")

        # Get negative weight filter config (per split, default False)
        filter_negative = False
        if 'filter_negative_weights' in config:
            if isinstance(config['filter_negative_weights'], dict):
                filter_negative = config['filter_negative_weights'].get(split, False)
            else:
                filter_negative = config['filter_negative_weights'] and split == 'train'

        # Get allow_oversampling config (per split, default False)
        allow_oversampling = False
        if 'allow_oversampling' in config:
            if isinstance(config['allow_oversampling'], dict):
                allow_oversampling = config['allow_oversampling'].get(split, False)
            else:
                allow_oversampling = config['allow_oversampling']

        # Step 1: Apply negative weight filtering FIRST (before any sampling)
        # Compute keep_mask before calling helper so we can apply it to per_event_labels too
        label_str = f"label_key={label_key}" if label_key else f"class {class_id}"
        if filter_negative:
            keep_mask = (w_raw >= 0)
            n_before_filter = len(tracks)
            n_filtered = int(np.sum(~keep_mask))
            if per_event_labels is not None:
                per_event_labels = per_event_labels[keep_mask]
        else:
            n_filtered = 0
            n_before_filter = len(tracks)
        tracks, masks, dsids, w_raw, w_ss, event_numbers, _, _ = \
            _apply_negative_weight_filter(
                tracks, masks, dsids, w_raw, w_ss, event_numbers,
                filter_negative, name
            )
        n_events_total = len(tracks)
        if n_filtered > 0:
            print(f"  {name} ({label_str}): Filtered {n_filtered} negative weights: {n_before_filter} → {n_events_total} events")

        # Step 2: Apply count-based sampling (DSID sampling or event sampling, mutually exclusive)
        if dsid_sampling is not None:
            # Pre-compute per_event_labels selection using same RNG state, then let the
            # helper advance RNG identically so downstream random ops stay in sync.
            if per_event_labels is not None:
                rng_state = rng.get_state()
                label_selected = []
                for dsid_val, n_req in dsid_sampling.items():
                    dsid_idx = np.where(dsids == dsid_val)[0]
                    if len(dsid_idx) > 0:
                        sel = _select_events(dsid_idx, n_req, rng, resolved_sampling_mode,
                                             allow_oversampling,
                                             label=f"Dataset '{name}', DSID '{dsid_val}'")
                        label_selected.append(sel)
                label_idx = np.concatenate(label_selected) if label_selected else np.array([], dtype=int)
                per_event_labels = per_event_labels[label_idx]
                rng.set_state(rng_state)  # restore so _apply_dsid_sampling uses same sequence
            tracks, masks, dsids, w_raw, w_ss, event_numbers = _apply_dsid_sampling(
                tracks, masks, dsids, w_raw, w_ss, event_numbers,
                dsid_sampling, name, rng, resolved_sampling_mode, allow_oversampling
            )
            n_after_sampling = len(tracks)
            print(f"  {name} ({label_str}): DSID sampling: {n_events_total} → {n_after_sampling} events")
            n_events_total = n_after_sampling
        elif event_sampling_count is not None:
            if per_event_labels is not None:
                rng_state = rng.get_state()
                all_indices = np.arange(n_events_total)
                label_idx = _select_events(all_indices, event_sampling_count, rng,
                                           resolved_sampling_mode, allow_oversampling,
                                           label=f"Dataset '{name}'")
                per_event_labels = per_event_labels[label_idx]
                rng.set_state(rng_state)
            tracks, masks, dsids, w_raw, w_ss, event_numbers = _apply_event_sampling(
                tracks, masks, dsids, w_raw, w_ss, event_numbers,
                event_sampling_count, name, rng, resolved_sampling_mode, allow_oversampling
            )
            n_after_sampling = len(tracks)
            print(f"  {name} ({label_str}): Event sampling: {n_events_total} → {n_after_sampling} events")
            n_events_total = n_after_sampling

        # Step 3: Apply data_offset and data_limit (range selection, legacy support)
        start_idx = int(n_events_total * data_offset)
        end_idx = min(int(n_events_total * (data_offset + data_limit)), n_events_total)

        tracks = tracks[start_idx:end_idx]
        masks = masks[start_idx:end_idx]
        dsids = dsids[start_idx:end_idx]
        w_raw = w_raw[start_idx:end_idx]
        w_ss = w_ss[start_idx:end_idx]
        event_numbers = event_numbers[start_idx:end_idx]
        if per_event_labels is not None:
            per_event_labels = per_event_labels[start_idx:end_idx]
        n_events_after_range = len(tracks)

        # Step 4: Apply fraction subsampling (random sampling within range)
        if fraction < 1.0:
            n_events = int(n_events_after_range * fraction)
            indices = rng.choice(n_events_after_range, size=n_events, replace=False)
            tracks = tracks[indices]
            masks = masks[indices]
            dsids = dsids[indices]
            w_raw = w_raw[indices]
            w_ss = w_ss[indices]
            event_numbers = event_numbers[indices]
            if per_event_labels is not None:
                per_event_labels = per_event_labels[indices]
        elif fraction > 1.0:
            # Oversampling: fraction > 1.0 means sample with replacement
            n_events = int(n_events_after_range * fraction)
            print(f"  {name} ({label_str}): Oversampling {n_events_after_range} → {n_events} events (fraction={fraction:.1f}x, replace=True)")
            indices = rng.choice(n_events_after_range, size=n_events, replace=True)
            tracks = tracks[indices]
            masks = masks[indices]
            dsids = dsids[indices]
            w_raw = w_raw[indices]
            w_ss = w_ss[indices]
            event_numbers = event_numbers[indices]
            if per_event_labels is not None:
                per_event_labels = per_event_labels[indices]
        else:
            n_events = n_events_after_range

        # Use w_ss as final weights (for test split, nan for train/val)
        # w_ss already contains physics-correct normalization
        dataset_weights = w_ss if load_weights else None

        # Print sampling details (note: negative weight filtering already printed above if applied)
        weight_str = " [using w_ss]" if (load_weights and is_sm_mc and split == 'test') else ""
        print(f"  {name} ({label_str}): Selected {n_events}/{n_events_total} events "
              f"(range: {data_offset:.1%}-{data_offset+data_limit:.1%}, fraction: {fraction:.1%})"
              + weight_str)

        # Generate one-hot labels:
        # - label_key mode: per-event integer labels from NPZ → one-hot
        # - class_id mode: fixed label for all events in this dataset
        if per_event_labels is not None:
            # Per-event labels (e.g., b-tag: 0=non-b, 1=b, 2=no-jet)
            labels = np.eye(num_classes, dtype=np.float32)[per_event_labels]
        else:
            labels = np.zeros((n_events, num_classes), dtype=np.float32)
            labels[:, class_id] = 1.0

        all_tracks.append(tracks)
        all_masks.append(masks)
        all_labels.append(labels)

        # Append weights (use w_ss for test, nan for train/val means no weighting)
        if load_weights:
            # Check if weights are valid (not all nan)
            if not np.all(np.isnan(dataset_weights)):
                all_weights.append(dataset_weights)
                has_any_weights = True
            else:
                # Train/val splits: w_ss is nan, use uniform weights
                all_weights.append(np.ones(n_events, dtype=np.float32))
        else:
            all_weights.append(np.ones(n_events, dtype=np.float32))

    # Combine all datasets
    combined_tracks = np.concatenate(all_tracks, axis=0)
    combined_masks = np.concatenate(all_masks, axis=0)
    combined_labels = np.concatenate(all_labels, axis=0)
    combined_weights = np.concatenate(all_weights, axis=0) if load_weights else None

    # Class balancing (optional)
    if balance_classes:
        print("\nBalancing classes...")
        class_counts = np.sum(combined_labels, axis=0).astype(int)
        min_count = int(np.min(class_counts))

        print(f"  Original: {class_counts}")
        print(f"  Balancing to {min_count} events per class...")

        balanced_indices = []
        for class_id in range(num_classes):
            # Find indices for this class
            class_mask = combined_labels[:, class_id] == 1
            class_indices = np.where(class_mask)[0]

            # Subsample to min_count
            selected = rng.choice(class_indices, size=min_count, replace=False)
            balanced_indices.append(selected)

        # Combine and shuffle
        balanced_indices = np.concatenate(balanced_indices)
        rng.shuffle(balanced_indices)

        combined_tracks = combined_tracks[balanced_indices]
        combined_masks = combined_masks[balanced_indices]
        combined_labels = combined_labels[balanced_indices]
        if combined_weights is not None:
            combined_weights = combined_weights[balanced_indices]

    # Shuffle all data together
    shuffle_indices = np.arange(len(combined_tracks))
    rng.shuffle(shuffle_indices)

    combined_tracks = combined_tracks[shuffle_indices]
    combined_masks = combined_masks[shuffle_indices]
    combined_labels = combined_labels[shuffle_indices]
    if combined_weights is not None:
        combined_weights = combined_weights[shuffle_indices]

    # Print final statistics
    print(f"\nFinal {split} dataset: {len(combined_tracks)} events")
    # When label_key is used, print per-class counts (not per-dataset)
    if any('label_key' in c for c in dataset_configs):
        for cls_idx in range(num_classes):
            count = int(np.sum(combined_labels[:, cls_idx]))
            print(f"  class {cls_idx}: {count} events ({count/len(combined_tracks)*100:.1f}%)")
    else:
        for i, config in enumerate(dataset_configs):
            count = int(np.sum(combined_labels[:, i]))
            print(f"  {config['name']}: {count} events ({count/len(combined_tracks)*100:.1f}%)")

    if load_weights and has_any_weights:
        print(f"  MC weights loaded: min={combined_weights.min():.2e}, max={combined_weights.max():.2e}")

    return combined_tracks, combined_masks, combined_labels, combined_weights


def create_multi_dataset(
    tracks: np.ndarray,
    masks: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
    random_seed: int = 42,
    weights: Optional[np.ndarray] = None
) -> tf.data.Dataset:
    """
    Create TensorFlow dataset from multi-dataset arrays.

    Args:
        tracks: Track features (n_events, max_tracks, n_features)
        masks: Track masks (n_events, max_tracks)
        labels: One-hot labels (n_events, n_classes)
        batch_size: Batch size
        shuffle: Whether to shuffle data
        random_seed: Random seed for shuffling
        weights: Optional MC event weights (n_events,)

    Returns:
        tf.data.Dataset yielding (tracks, masks, labels) for train/val
                      or (tracks, masks, labels, weights) for test with weights
    """
    data_dict = {
        'tracks': tracks.astype(np.float32),
        'masks': masks,
        'labels': labels.astype(np.float32)
    }

    if weights is not None:
        data_dict['weights'] = weights.astype(np.float32)

    with tf.device('/cpu:0'):  # keep full dataset in host memory, not GPU
        dataset = tf.data.Dataset.from_tensor_slices(data_dict)

    if shuffle:
        dataset = dataset.shuffle(
            buffer_size=10000,
            seed=random_seed,
            reshuffle_each_iteration=True
        )

    dataset = dataset.batch(batch_size)

    # Map based on whether weights are present
    if weights is not None:
        dataset = dataset.map(
            lambda d: (d['tracks'], d['masks'], d['labels'], d['weights']),
            num_parallel_calls=tf.data.AUTOTUNE
        )
    else:
        dataset = dataset.map(
            lambda d: (d['tracks'], d['masks'], d['labels']),
            num_parallel_calls=tf.data.AUTOTUNE
        )

    dataset = dataset.cache()
    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset


def load_regression_dataset(
    dataset_configs: List[Dict],
    split: str = 'train',
    random_seed: int = 42,
    balance_datasets: bool = False,
    load_weights: bool = False,
    train_data_fraction: float = 1.0,
    sampling_mode=None
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Load and combine datasets for regression tasks.

    Like load_multi_dataset() but yields continuous targets instead of one-hot labels.
    Each dataset config must specify 'target_key' (the NPZ key suffix, e.g.
    'scalar_sum_pt' loads 'targets_scalar_sum_pt' from the .npz file).

    Sampling parameters (fraction/offset/limit/dsid_sampling/event_sampling/
    filter_negative_weights/allow_oversampling) are identical to load_multi_dataset().

    Returns:
        (tracks, masks, targets, weights)
            tracks:  (n_events, max_tracks, n_features)
            masks:   (n_events, max_tracks)
            targets: (n_events,)  continuous regression targets
            weights: (n_events,) or None
    """
    rng = np.random.RandomState(random_seed)

    if isinstance(sampling_mode, dict):
        defaults = {'train': 'random', 'val': 'sequential', 'test': 'sequential'}
        resolved_sampling_mode = sampling_mode.get(split, defaults[split])
    elif isinstance(sampling_mode, str):
        resolved_sampling_mode = sampling_mode
    else:
        defaults = {'train': 'random', 'val': 'sequential', 'test': 'sequential'}
        resolved_sampling_mode = defaults[split]

    all_tracks, all_masks, all_targets, all_weights = [], [], [], []
    has_any_weights = False

    print(f"\nLoading {split} regression data from {len(dataset_configs)} dataset(s)...")

    for config in dataset_configs:
        name = config['name']
        data_dir = Path(config['data_dir'])
        target_key = config.get('target_key')
        if target_key is None:
            raise ValueError(f"Dataset '{name}' missing 'target_key'")

        npz_key = f"targets_{target_key}"
        data_offset, data_limit, fraction = _parse_sampling_params(config, split)

        data_file = data_dir / f"{split}.npz"
        if not data_file.exists():
            raise FileNotFoundError(
                f"Data file not found: {data_file}\n"
                f"Please run prepare_data.py for dataset '{name}' first."
            )

        data = np.load(data_file, allow_pickle=True)
        tracks = data['tracks']
        masks = data['tracks_masks']

        if npz_key not in data:
            available = [k for k in data.files if k.startswith('targets_')]
            raise KeyError(
                f"Dataset '{name}': key '{npz_key}' not found in {data_file}.\n"
                f"Available target keys: {available}\n"
                f"Make sure prepare_data.py was run with regression_targets configured."
            )
        targets = data[npz_key]  # (n_events,)

        n_events_total = len(tracks)
        if 'dsids' in data:
            dsids = data['dsids']
            w_raw = data['w_raw']
            w_ss = data['w_ss']
            event_numbers = data['event_numbers']
        else:
            dsids = np.array(['unknown'] * n_events_total, dtype='U50')
            w_raw = np.ones(n_events_total, dtype=np.float32)
            w_ss = np.full(n_events_total, np.nan, dtype=np.float32)
            event_numbers = np.arange(n_events_total, dtype=np.int64)

        metadata_file = data_dir / 'sm_mc_metadata.json'
        is_sm_mc = metadata_file.exists()

        # DSID sampling
        dsid_sampling = None
        if 'dsid_sampling' in config and split in config['dsid_sampling']:
            dsid_sampling_raw = config['dsid_sampling'][split]
            if split == 'train' and dsid_sampling_raw is not None and train_data_fraction != 1.0:
                dsid_sampling = {
                    dsid: int(count * train_data_fraction)
                    for dsid, count in dsid_sampling_raw.items()
                }
            else:
                dsid_sampling = dsid_sampling_raw

        event_sampling_count = None
        if 'event_sampling' in config:
            es_raw = config['event_sampling']
            if isinstance(es_raw, dict):
                event_sampling_count = es_raw.get(split, None)
            elif isinstance(es_raw, (int, float)):
                event_sampling_count = int(es_raw)
            if split == 'train' and event_sampling_count is not None and train_data_fraction != 1.0:
                event_sampling_count = int(event_sampling_count * train_data_fraction)

        filter_negative = False
        if 'filter_negative_weights' in config:
            if isinstance(config['filter_negative_weights'], dict):
                filter_negative = config['filter_negative_weights'].get(split, False)
            else:
                filter_negative = config['filter_negative_weights'] and split == 'train'

        allow_oversampling = False
        if 'allow_oversampling' in config:
            if isinstance(config['allow_oversampling'], dict):
                allow_oversampling = config['allow_oversampling'].get(split, False)
            else:
                allow_oversampling = config['allow_oversampling']

        # Step 1: Negative weight filter — compute mask first, apply to all arrays incl. targets
        if filter_negative:
            keep_mask = (w_raw >= 0)
            n_filtered = int(np.sum(~keep_mask))
            if n_filtered > 0:
                tracks = tracks[keep_mask]; masks = masks[keep_mask]
                targets = targets[keep_mask]; dsids = dsids[keep_mask]
                w_raw = w_raw[keep_mask]; w_ss = w_ss[keep_mask]
                event_numbers = event_numbers[keep_mask]
                n_events_total = len(tracks)
                print(f"  {name}: Filtered {n_filtered} negative weights → {n_events_total} events")

        # Step 2: DSID / event sampling — build index first, then apply to targets too
        def _apply_index(idx, *arrays):
            return tuple(a[idx] for a in arrays)

        if dsid_sampling is not None:
            selected_indices = []
            for dsid_val, n_req in dsid_sampling.items():
                dsid_idx = np.where(dsids == dsid_val)[0]
                if len(dsid_idx) == 0:
                    raise ValueError(
                        f"Dataset '{name}': DSID '{dsid_val}' not found. "
                        f"Available: {np.unique(dsids).tolist()}"
                    )
                sel = _select_events(dsid_idx, n_req, rng, resolved_sampling_mode,
                                     allow_oversampling,
                                     label=f"Dataset '{name}', DSID '{dsid_val}'")
                selected_indices.append(sel)
            idx = np.concatenate(selected_indices) if selected_indices else np.array([], dtype=int)
            tracks, masks, dsids, w_raw, w_ss, event_numbers = _apply_index(
                idx, tracks, masks, dsids, w_raw, w_ss, event_numbers)
            targets = targets[idx]
            print(f"  {name}: DSID sampling → {len(tracks)} events")
            n_events_total = len(tracks)
        elif event_sampling_count is not None:
            idx = _select_events(np.arange(n_events_total), event_sampling_count,
                                 rng, resolved_sampling_mode, allow_oversampling,
                                 label=f"Dataset '{name}'")
            tracks, masks, dsids, w_raw, w_ss, event_numbers = _apply_index(
                idx, tracks, masks, dsids, w_raw, w_ss, event_numbers)
            targets = targets[idx]
            print(f"  {name}: Event sampling → {len(tracks)} events")
            n_events_total = len(tracks)

        # Step 3: Range selection
        start_idx = int(n_events_total * data_offset)
        end_idx = min(int(n_events_total * (data_offset + data_limit)), n_events_total)
        tracks = tracks[start_idx:end_idx]
        masks = masks[start_idx:end_idx]
        targets = targets[start_idx:end_idx]
        w_ss = w_ss[start_idx:end_idx]
        n_events_after_range = len(tracks)

        # Step 4: Fraction subsampling
        if fraction < 1.0:
            n_events = int(n_events_after_range * fraction)
            indices = rng.choice(n_events_after_range, size=n_events, replace=False)
            tracks, masks, targets, w_ss = (tracks[indices], masks[indices],
                                            targets[indices], w_ss[indices])
        elif fraction > 1.0:
            n_events = int(n_events_after_range * fraction)
            indices = rng.choice(n_events_after_range, size=n_events, replace=True)
            tracks, masks, targets, w_ss = (tracks[indices], masks[indices],
                                            targets[indices], w_ss[indices])
        else:
            n_events = n_events_after_range

        weight_str = " [using w_ss]" if (load_weights and is_sm_mc and split == 'test') else ""
        print(f"  {name}: {n_events} events (range {data_offset:.1%}-{data_offset+data_limit:.1%}, "
              f"fraction {fraction:.1%})" + weight_str)

        dataset_weights = w_ss if load_weights else None
        all_tracks.append(tracks)
        all_masks.append(masks)
        all_targets.append(targets)

        if load_weights:
            if not np.all(np.isnan(dataset_weights)):
                all_weights.append(dataset_weights)
                has_any_weights = True
            else:
                all_weights.append(np.ones(n_events, dtype=np.float32))
        else:
            all_weights.append(np.ones(n_events, dtype=np.float32))

    # Dataset balancing (optional): subsample each dataset to the smallest dataset size
    if balance_datasets and len(all_tracks) > 1:
        min_count = min(len(t) for t in all_tracks)
        print(f"\nBalancing datasets (min size: {min_count})...")
        for i in range(len(all_tracks)):
            n = len(all_tracks[i])
            if n > min_count:
                idx = rng.choice(n, size=min_count, replace=False)
                all_tracks[i] = all_tracks[i][idx]
                all_masks[i] = all_masks[i][idx]
                all_targets[i] = all_targets[i][idx]
                all_weights[i] = all_weights[i][idx]
                print(f"  Dataset {i}: {n} → {min_count} events")

    combined_tracks = np.concatenate(all_tracks, axis=0)
    combined_masks = np.concatenate(all_masks, axis=0)
    combined_targets = np.concatenate(all_targets, axis=0)
    combined_weights = np.concatenate(all_weights, axis=0) if load_weights else None

    # Shuffle
    shuffle_idx = np.arange(len(combined_tracks))
    rng.shuffle(shuffle_idx)
    combined_tracks = combined_tracks[shuffle_idx]
    combined_masks = combined_masks[shuffle_idx]
    combined_targets = combined_targets[shuffle_idx]
    if combined_weights is not None:
        combined_weights = combined_weights[shuffle_idx]

    print(f"\nFinal {split} regression dataset: {len(combined_tracks)} events")
    print(f"  targets_{target_key}: min={combined_targets.min():.4f}, "
          f"max={combined_targets.max():.4f}, mean={combined_targets.mean():.4f}")

    return combined_tracks, combined_masks, combined_targets, combined_weights


def create_regression_dataset(
    tracks: np.ndarray,
    masks: np.ndarray,
    targets: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
    random_seed: int = 42,
    weights: Optional[np.ndarray] = None
) -> tf.data.Dataset:
    """
    Create TensorFlow dataset for regression.

    Yields (tracks, masks, targets) or (tracks, masks, targets, weights).
    """
    data_dict = {
        'tracks': tracks.astype(np.float32),
        'masks': masks,
        'targets': targets.astype(np.float32)
    }
    if weights is not None:
        data_dict['weights'] = weights.astype(np.float32)

    with tf.device('/cpu:0'):  # keep full dataset in host memory, not GPU
        dataset = tf.data.Dataset.from_tensor_slices(data_dict)

    if shuffle:
        dataset = dataset.shuffle(buffer_size=10000, seed=random_seed,
                                  reshuffle_each_iteration=True)

    dataset = dataset.batch(batch_size)

    if weights is not None:
        dataset = dataset.map(
            lambda d: (d['tracks'], d['masks'], d['targets'], d['weights']),
            num_parallel_calls=tf.data.AUTOTUNE
        )
    else:
        dataset = dataset.map(
            lambda d: (d['tracks'], d['masks'], d['targets']),
            num_parallel_calls=tf.data.AUTOTUNE
        )

    return dataset.cache().prefetch(tf.data.AUTOTUNE)


def load_and_prepare_regression_dataset(
    config,
    splits: Optional[List[str]] = None,
) -> Dict[str, tf.data.Dataset]:
    """
    Convenience function: load regression datasets from config.

    Config fields:
        datasets: list of dataset configs with 'target_key' instead of 'class_id'
        random_seed: int
        batch_size: int
        train_data_fraction: float (optional, default 1.0)
        sampling_mode / dsid_sampling_mode: str or dict (optional)
    splits: Which splits to load (default: ['train', 'val', 'test']).
        Pass ['val', 'test'] to skip loading train (useful for eval-only mode).

    Returns:
        Dict of requested splits as tf.data.Datasets
    """
    dataset_configs = config.datasets
    random_seed = getattr(config, 'random_seed', 42)
    batch_size = config.batch_size
    train_data_fraction = getattr(config, 'train_data_fraction', 1.0)
    sampling_mode = getattr(config, 'sampling_mode',
                            getattr(config, 'dsid_sampling_mode', None))

    # Parse balance_classes (same interface as classification loader)
    balance_classes_config = getattr(config, 'balance_classes', False)
    if isinstance(balance_classes_config, bool):
        balance_map = {'train': balance_classes_config, 'val': False, 'test': False}
    elif isinstance(balance_classes_config, dict):
        balance_map = {
            'train': balance_classes_config.get('train', False),
            'val': balance_classes_config.get('val', False),
            'test': balance_classes_config.get('test', False),
        }
    else:
        balance_map = {'train': False, 'val': False, 'test': False}

    if splits is None:
        splits = ['train', 'val', 'test']

    datasets = {}
    for split in splits:
        load_weights = (split == 'test')
        tracks, masks, targets, weights = load_regression_dataset(
            dataset_configs=dataset_configs,
            split=split,
            random_seed=random_seed,
            balance_datasets=balance_map[split],
            load_weights=load_weights,
            train_data_fraction=train_data_fraction,
            sampling_mode=sampling_mode
        )
        datasets[split] = create_regression_dataset(
            tracks=tracks, masks=masks, targets=targets,
            batch_size=batch_size, shuffle=(split == 'train'),
            random_seed=random_seed, weights=weights
        )

    return datasets


def load_and_prepare_multi_dataset(
    config,
    splits: Optional[List[str]] = None,
) -> Dict[str, tf.data.Dataset]:
    """
    Load and prepare multi-dataset from config (convenience function).

    Args:
        config: Config object with:
            - datasets: List of dataset configs (name, data_dir, fraction, class_id)
            - balance_classes: Bool or Dict (optional, default False)
              - If bool: Apply to train only (backward compatible)
              - If dict: {train: bool, val: bool, test: bool} for per-split control
            - random_seed: Int for data selection/shuffle
            - batch_size: Int
            - train_data_fraction: Float (optional, default 1.0) for scaling train DSID sampling
            - (optional) subsample_fraction: Apply to all datasets
        splits: Which splits to load (default: ['train', 'val', 'test']).
            Pass ['test'] to skip loading train/val (useful for eval-only mode).

    Returns:
        Dictionary with requested splits as tf.data.Datasets

    Example config.yaml (backward compatible - bool):
        data:
          balance_classes: true  # Only balance train (default behavior)

    Example config.yaml (per-split control - dict):
        data:
          balance_classes:
            train: true
            val: false
            test: false

    Example config.yaml (old format):
        data:
          datasets:
            - name: 'background'
              data_dir: 'processed_data/background'
              fraction: 1.0
              class_id: 0
            - name: 'signal_ttH'
              data_dir: 'processed_data/signal_ttH'
              fraction: 0.5
              class_id: 1
          balance_classes: true  # or dict format above
          random_seed: 42
    """
    dataset_configs = config.datasets
    random_seed = getattr(config, 'random_seed', 42)
    batch_size = config.batch_size
    balance_classes_config = getattr(config, 'balance_classes', False)
    train_data_fraction = getattr(config, 'train_data_fraction', 1.0)
    # Accept both 'sampling_mode' (generic) and 'dsid_sampling_mode' (backward compat)
    sampling_mode = getattr(config, 'sampling_mode',
                            getattr(config, 'dsid_sampling_mode', None))

    # Parse balance_classes config (supports bool or dict)
    if isinstance(balance_classes_config, bool):
        # Backward compatible: bool means only balance train
        balance_classes_map = {
            'train': balance_classes_config,
            'val': False,
            'test': False
        }
    elif isinstance(balance_classes_config, dict):
        # Per-split control: dict specifies each split
        balance_classes_map = {
            'train': balance_classes_config.get('train', False),
            'val': balance_classes_config.get('val', False),
            'test': balance_classes_config.get('test', False)
        }
    else:
        # Default: no balancing
        balance_classes_map = {'train': False, 'val': False, 'test': False}

    if splits is None:
        splits = ['train', 'val', 'test']

    datasets = {}

    for split in splits:
        # Load weights only for test split
        load_weights = (split == 'test')

        # Load multi-dataset with per-split balance control
        # Pass num_classes explicitly (required when label_key is used for per-event labels)
        num_classes_override = getattr(config, 'num_classes', None)
        tracks, masks, labels, weights = load_multi_dataset(
            dataset_configs=dataset_configs,
            split=split,
            random_seed=random_seed,
            balance_classes=balance_classes_map[split],
            load_weights=load_weights,
            train_data_fraction=train_data_fraction,
            sampling_mode=sampling_mode,
            num_classes=num_classes_override
        )

        # Create TensorFlow dataset
        shuffle = (split == 'train')
        dataset = create_multi_dataset(
            tracks=tracks,
            masks=masks,
            labels=labels,
            batch_size=batch_size,
            shuffle=shuffle,
            random_seed=random_seed,
            weights=weights  # None for train/val, computed for test
        )

        datasets[split] = dataset

    return datasets


# ═══════════════════════════════════════════════════════════════════════════════
# Multi-task dataset loader (regression + classification from same data)
# ═══════════════════════════════════════════════════════════════════════════════

def load_multitask_dataset(
    dataset_configs: List[dict],
    split: str,
    regression_target_keys: List[str],
    classification_label_key: str,
    num_classes: int,
    random_seed: int = 42,
    load_weights: bool = False,
    train_data_fraction: float = 1.0,
    sampling_mode=None,
    balance_datasets: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Load multi-task dataset: multiple regression targets + classification label.

    Each dataset NPZ must contain targets_{key} for every regression target key
    and targets_{classification_label_key} for the classification label.

    Returns:
        (tracks, masks, regression_targets, classification_labels, weights)
        - regression_targets: (N, len(regression_target_keys)) float32
        - classification_labels: (N, num_classes) float32 one-hot
        - weights: (N,) float32 or None
    """
    rng = np.random.RandomState(random_seed)

    if isinstance(sampling_mode, dict):
        defaults = {'train': 'random', 'val': 'sequential', 'test': 'sequential'}
        resolved_sampling_mode = sampling_mode.get(split, defaults[split])
    elif isinstance(sampling_mode, str):
        resolved_sampling_mode = sampling_mode
    else:
        defaults = {'train': 'random', 'val': 'sequential', 'test': 'sequential'}
        resolved_sampling_mode = defaults[split]

    all_tracks, all_masks = [], []
    all_reg_targets, all_clf_labels, all_weights = [], [], []

    print(f"\nLoading {split} multitask data from {len(dataset_configs)} dataset(s)...")

    for config in dataset_configs:
        name = config['name']
        data_dir = Path(config['data_dir'])
        data_offset, data_limit, fraction = _parse_sampling_params(config, split)

        data_file = data_dir / f"{split}.npz"
        if not data_file.exists():
            raise FileNotFoundError(
                f"Data file not found: {data_file}\n"
                f"Please run prepare_data.py for dataset '{name}' first."
            )

        data = np.load(data_file, allow_pickle=True)
        tracks = data['tracks']
        masks = data['tracks_masks']

        # Load all regression targets
        reg_arrays = []
        for key in regression_target_keys:
            npz_key = f"targets_{key}"
            if npz_key not in data:
                available = [k for k in data.files if k.startswith('targets_')]
                raise KeyError(
                    f"Dataset '{name}': key '{npz_key}' not found in {data_file}.\n"
                    f"Available: {available}"
                )
            reg_arrays.append(data[npz_key].astype(np.float32))
        reg_targets = np.stack(reg_arrays, axis=-1)  # (n_events, n_reg_targets)

        # Load classification label
        clf_npz_key = f"targets_{classification_label_key}"
        if clf_npz_key not in data:
            available = [k for k in data.files if k.startswith('targets_')]
            raise KeyError(
                f"Dataset '{name}': key '{clf_npz_key}' not found in {data_file}.\n"
                f"Available: {available}"
            )
        clf_labels_raw = data[clf_npz_key].astype(np.int32)

        # Metadata
        n_events_total = len(tracks)
        if 'dsids' in data:
            dsids = data['dsids']
            w_raw = data['w_raw']
            w_ss = data['w_ss']
        else:
            dsids = np.array(['unknown'] * n_events_total, dtype='U50')
            w_raw = np.ones(n_events_total, dtype=np.float32)
            w_ss = np.full(n_events_total, np.nan, dtype=np.float32)

        # Apply helper to index all arrays together
        def _apply_idx(idx, tracks=tracks, masks=masks, reg_targets=reg_targets,
                       clf_labels_raw=clf_labels_raw, dsids=dsids, w_raw=w_raw, w_ss=w_ss):
            return (tracks[idx], masks[idx], reg_targets[idx], clf_labels_raw[idx],
                    dsids[idx], w_raw[idx], w_ss[idx])

        # Negative weight filter
        filter_negative = False
        if 'filter_negative_weights' in config:
            if isinstance(config['filter_negative_weights'], dict):
                filter_negative = config['filter_negative_weights'].get(split, False)
            else:
                filter_negative = config['filter_negative_weights'] and split == 'train'

        if filter_negative:
            keep = (w_raw >= 0)
            n_filt = int(np.sum(~keep))
            if n_filt > 0:
                tracks, masks, reg_targets, clf_labels_raw, dsids, w_raw, w_ss = _apply_idx(keep)
                n_events_total = len(tracks)
                print(f"  {name}: Filtered {n_filt} negative weights → {n_events_total} events")

        allow_oversampling = False
        if 'allow_oversampling' in config:
            if isinstance(config['allow_oversampling'], dict):
                allow_oversampling = config['allow_oversampling'].get(split, False)
            else:
                allow_oversampling = config['allow_oversampling']

        # DSID / event sampling
        dsid_sampling = None
        if 'dsid_sampling' in config and split in config['dsid_sampling']:
            dsid_sampling_raw = config['dsid_sampling'][split]
            if split == 'train' and dsid_sampling_raw is not None and train_data_fraction != 1.0:
                dsid_sampling = {
                    d: int(c * train_data_fraction) for d, c in dsid_sampling_raw.items()
                }
            else:
                dsid_sampling = dsid_sampling_raw

        event_sampling_count = None
        if 'event_sampling' in config:
            es_raw = config['event_sampling']
            if isinstance(es_raw, dict):
                event_sampling_count = es_raw.get(split, None)
            elif isinstance(es_raw, (int, float)):
                event_sampling_count = int(es_raw)
            if split == 'train' and event_sampling_count is not None and train_data_fraction != 1.0:
                event_sampling_count = int(event_sampling_count * train_data_fraction)

        if dsid_sampling is not None:
            selected = []
            for dsid_val, n_req in dsid_sampling.items():
                dsid_idx = np.where(dsids == dsid_val)[0]
                if len(dsid_idx) == 0:
                    raise ValueError(
                        f"Dataset '{name}': DSID '{dsid_val}' not found. "
                        f"Available: {np.unique(dsids).tolist()}"
                    )
                sel = _select_events(dsid_idx, n_req, rng, resolved_sampling_mode,
                                     allow_oversampling,
                                     label=f"Dataset '{name}', DSID '{dsid_val}'")
                selected.append(sel)
            idx = np.concatenate(selected) if selected else np.array([], dtype=int)
            tracks, masks, reg_targets, clf_labels_raw, dsids, w_raw, w_ss = _apply_idx(idx)
            n_events_total = len(tracks)
            print(f"  {name}: DSID sampling → {n_events_total} events")
        elif event_sampling_count is not None:
            idx = _select_events(np.arange(n_events_total), event_sampling_count,
                                 rng, resolved_sampling_mode, allow_oversampling,
                                 label=f"Dataset '{name}'")
            tracks, masks, reg_targets, clf_labels_raw, dsids, w_raw, w_ss = _apply_idx(idx)
            n_events_total = len(tracks)
            print(f"  {name}: Event sampling → {n_events_total} events")

        # Range selection
        start_idx = int(n_events_total * data_offset)
        end_idx = min(int(n_events_total * (data_offset + data_limit)), n_events_total)
        tracks = tracks[start_idx:end_idx]; masks = masks[start_idx:end_idx]
        reg_targets = reg_targets[start_idx:end_idx]
        clf_labels_raw = clf_labels_raw[start_idx:end_idx]
        w_ss = w_ss[start_idx:end_idx]
        n_after = len(tracks)

        # Fraction subsampling
        if fraction != 1.0:
            n_sample = int(n_after * fraction)
            idx = rng.choice(n_after, size=n_sample, replace=(fraction > 1.0))
            tracks = tracks[idx]; masks = masks[idx]
            reg_targets = reg_targets[idx]; clf_labels_raw = clf_labels_raw[idx]
            w_ss = w_ss[idx]
            n_after = n_sample

        print(f"  {name}: {n_after} events")

        all_tracks.append(tracks)
        all_masks.append(masks)
        all_reg_targets.append(reg_targets)
        all_clf_labels.append(clf_labels_raw)

        if load_weights and not np.all(np.isnan(w_ss)):
            all_weights.append(w_ss)
        else:
            all_weights.append(np.ones(n_after, dtype=np.float32))

    # Optional balancing
    if balance_datasets and len(all_tracks) > 1:
        min_count = min(len(t) for t in all_tracks)
        for i in range(len(all_tracks)):
            n = len(all_tracks[i])
            if n > min_count:
                idx = rng.choice(n, size=min_count, replace=False)
                all_tracks[i] = all_tracks[i][idx]
                all_masks[i] = all_masks[i][idx]
                all_reg_targets[i] = all_reg_targets[i][idx]
                all_clf_labels[i] = all_clf_labels[i][idx]
                all_weights[i] = all_weights[i][idx]

    combined_tracks = np.concatenate(all_tracks, axis=0)
    combined_masks = np.concatenate(all_masks, axis=0)
    combined_reg = np.concatenate(all_reg_targets, axis=0)
    combined_clf_raw = np.concatenate(all_clf_labels, axis=0)
    combined_weights = np.concatenate(all_weights, axis=0) if load_weights else None

    # One-hot encode classification labels
    combined_clf = np.eye(num_classes, dtype=np.float32)[combined_clf_raw]

    # Shuffle
    shuffle_idx = np.arange(len(combined_tracks))
    rng.shuffle(shuffle_idx)
    combined_tracks = combined_tracks[shuffle_idx]
    combined_masks = combined_masks[shuffle_idx]
    combined_reg = combined_reg[shuffle_idx]
    combined_clf = combined_clf[shuffle_idx]
    if combined_weights is not None:
        combined_weights = combined_weights[shuffle_idx]

    print(f"\nFinal {split} multitask dataset: {len(combined_tracks)} events")
    for i, key in enumerate(regression_target_keys):
        vals = combined_reg[:, i]
        print(f"  {key}: min={vals.min():.4f}, max={vals.max():.4f}, mean={vals.mean():.4f}")
    clf_counts = np.bincount(combined_clf_raw, minlength=num_classes)
    print(f"  {classification_label_key}: {dict(enumerate(clf_counts.tolist()))}")

    return combined_tracks, combined_masks, combined_reg, combined_clf, combined_weights


def create_multitask_dataset(
    tracks: np.ndarray,
    masks: np.ndarray,
    regression_targets: np.ndarray,
    classification_labels: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
    random_seed: int = 42,
    weights: Optional[np.ndarray] = None,
) -> tf.data.Dataset:
    """
    Create TF dataset for multitask learning.

    Yields (tracks, masks, (regression_targets, classification_labels))
    or (tracks, masks, (regression_targets, classification_labels), weights).

    The 3rd element is a tuple — compatible with trainer's 3-element unpack.
    """
    data_dict = {
        'tracks': tracks.astype(np.float32),
        'masks': masks.astype(np.float32),
        'reg_targets': regression_targets.astype(np.float32),
        'clf_labels': classification_labels.astype(np.float32),
    }
    if weights is not None:
        data_dict['weights'] = weights.astype(np.float32)

    with tf.device('/cpu:0'):  # keep full dataset in host memory, not GPU
        dataset = tf.data.Dataset.from_tensor_slices(data_dict)

    if shuffle:
        dataset = dataset.shuffle(buffer_size=min(len(tracks), 100000), seed=random_seed)

    dataset = dataset.batch(batch_size)

    if weights is not None:
        dataset = dataset.map(
            lambda d: (d['tracks'], d['masks'],
                       (d['reg_targets'], d['clf_labels']),
                       d['weights']),
            num_parallel_calls=tf.data.AUTOTUNE
        )
    else:
        dataset = dataset.map(
            lambda d: (d['tracks'], d['masks'],
                       (d['reg_targets'], d['clf_labels'])),
            num_parallel_calls=tf.data.AUTOTUNE
        )

    return dataset.cache().prefetch(tf.data.AUTOTUNE)


def load_and_prepare_multitask_dataset(
    config,
    splits: Optional[List[str]] = None,
) -> Dict[str, tf.data.Dataset]:
    """
    Convenience function: load multitask datasets from config.

    Config fields:
        datasets: list of dataset configs
        regression_target_keys: list of target keys (e.g. ["leading_jet_pt", ...])
        classification_label_key: label key (e.g. "leading_jet_btag")
        num_classes: number of classification classes
        random_seed, batch_size, train_data_fraction, dsid_sampling_mode
    """
    dataset_configs = config.datasets
    random_seed = getattr(config, 'random_seed', 42)
    batch_size = config.batch_size
    train_data_fraction = getattr(config, 'train_data_fraction', 1.0)
    sampling_mode = getattr(config, 'sampling_mode',
                            getattr(config, 'dsid_sampling_mode', None))
    balance_config = getattr(config, 'balance_classes', False)
    if isinstance(balance_config, dict):
        balance_map = balance_config
    elif isinstance(balance_config, bool):
        balance_map = {'train': balance_config, 'val': False, 'test': False}
    else:
        balance_map = {'train': False, 'val': False, 'test': False}

    if splits is None:
        splits = ['train', 'val', 'test']

    datasets = {}
    for split in splits:
        load_weights = (split == 'test')
        tracks, masks, reg_targets, clf_labels, weights = load_multitask_dataset(
            dataset_configs=dataset_configs,
            split=split,
            regression_target_keys=config.regression_target_keys,
            classification_label_key=config.classification_label_key,
            num_classes=config.num_classes,
            random_seed=random_seed,
            load_weights=load_weights,
            train_data_fraction=train_data_fraction,
            sampling_mode=sampling_mode,
            balance_datasets=balance_map.get(split, False),
        )
        datasets[split] = create_multitask_dataset(
            tracks=tracks, masks=masks,
            regression_targets=reg_targets,
            classification_labels=clf_labels,
            batch_size=batch_size,
            shuffle=(split == 'train'),
            random_seed=random_seed,
            weights=weights,
        )

    return datasets
