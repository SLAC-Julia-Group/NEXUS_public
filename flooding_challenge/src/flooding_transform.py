"""
Vectorized flooding data transformation module.

Transforms sea level time series (168,) to track-like format (30, 6).

Key differences from GW_challenge:
1. Input: (N, 168) single-station time series vs GW's (N, 2, 200) two-detector
2. dt feature: Normalized station longitude (static) vs GW's cross-detector time delay
3. 30 segments of 5.6 hours each (168h ÷ 30)
4. Same 6 features as GW: energy_centroid, std, time_centroid, tail_asymmetry, dt, kurtosis_shifted

Performance: Fully vectorized batch processing for efficiency.
"""

import numpy as np
from typing import Dict, Tuple

# Import shared utilities
from .utils import apply_preprocessing, get_feature_statistics, print_feature_statistics

# Re-export for backward compatibility
__all__ = [
    'transform_flooding_batch',
    'process_flooding_dataset',
    'apply_preprocessing',
    'get_feature_statistics',
    'print_feature_statistics',
]


def extract_segments(data: np.ndarray,
                     n_segments: int = 30) -> np.ndarray:
    """
    Extract segments from all samples in vectorized manner.

    Args:
        data: (N, 168) array - N samples, 168 hours (7 days)
        n_segments: Number of segments (default: 30)

    Returns:
        segments: (N, n_segments, segment_length) array
                  segment_length = 168 // 30 ≈ 5.6 hours
    """
    N = data.shape[0]
    n_hours = data.shape[1]
    segment_length = n_hours // n_segments  # 168 // 30 = 5

    # Preallocate output
    segments = np.zeros((N, n_segments, segment_length), dtype=np.float32)

    # Extract segments using slicing (vectorized)
    for seg_idx in range(n_segments):
        start = seg_idx * segment_length
        end = start + segment_length
        if end <= n_hours:
            segments[:, seg_idx, :] = data[:, start:end]

    return segments


def compute_features(segments: np.ndarray,
                     station_longitude: float,
                     lon_min: float,
                     lon_max: float,
                     feature_order: list = None) -> np.ndarray:
    """
    Compute all 6 features for all segments in vectorized manner.

    Features (same as GW):
    - energy_centroid: Normalized position in segment
    - std: Variability
    - time_centroid: Time-weighted centroid
    - tail_asymmetry: Distribution skew
    - dt: **Normalized station longitude** (static, same for all segments)
    - kurtosis_shifted: Tail heaviness

    Args:
        segments: (N, n_segments, segment_length) array
        station_longitude: Station longitude (degrees)
        lon_min, lon_max: Longitude range for normalization
        feature_order: List of feature names specifying output order.
                      Default: ['energy_centroid', 'std', 'time_centroid',
                               'tail_asymmetry', 'dt', 'kurtosis_shifted']

    Returns:
        features: (N, n_segments, 6) array with features in specified order
    """
    N, n_segments, segment_length = segments.shape

    # Default feature order (maintains compatibility with GW)
    if feature_order is None:
        feature_order = ['energy_centroid', 'std', 'time_centroid',
                        'tail_asymmetry', 'dt', 'kurtosis_shifted']

    # Compute mean and std first (needed for multiple features)
    mean = np.mean(segments, axis=-1, keepdims=True)  # (N, n_segments, 1)
    std_values = np.std(segments, axis=-1, keepdims=True) + 1e-10  # Add small epsilon
    normalized = (segments - mean) / std_values
    abs_signal = np.abs(segments)  # (N, n_segments, segment_length)

    # Compute all features and store in dictionary
    feature_dict = {}

    # Feature 1: Energy centroid position (analogous to eta)
    # Range: [-1, 1], centered at 0
    indices = np.arange(segment_length, dtype=np.float32)
    energy_centroid = np.sum(indices * abs_signal, axis=-1) / (np.sum(abs_signal, axis=-1) + 1e-10)
    energy_centroid_normalized = energy_centroid / (segment_length - 1)
    feature_dict['energy_centroid'] = 2.0 * energy_centroid_normalized - 1.0  # (N, n_segments)

    # Feature 2: Std - Signal amplitude/strength (analogous to pt)
    feature_dict['std'] = std_values.squeeze(-1)  # (N, n_segments)

    # Feature 3: Time-weighted centroid (analogous to phi)
    # Range: [-π, π]
    # Simplified for flooding: local time centroid within segment
    time_centroid_in_segment = np.sum(indices * abs_signal, axis=-1) / (np.sum(abs_signal, axis=-1) + 1e-10)
    # Normalize to segment and then to global time
    segment_indices = np.arange(n_segments, dtype=np.float32)
    global_position = (segment_indices[np.newaxis, :] + time_centroid_in_segment / segment_length) / n_segments
    feature_dict['time_centroid'] = 2.0 * np.pi * (global_position - 0.5)  # (N, n_segments)

    # Feature 4: Tail asymmetry (analogous to d0)
    p95 = np.percentile(segments, 95, axis=-1)  # (N, n_segments)
    p5 = np.percentile(segments, 5, axis=-1)
    median = np.percentile(segments, 50, axis=-1)
    feature_dict['tail_asymmetry'] = (p95 - median) - (median - p5)  # (N, n_segments)

    # Feature 5: dt - **REPLACED with normalized station longitude**
    # Same value for all segments (station-level static feature)
    dt_normalized = (station_longitude - lon_min) / (lon_max - lon_min + 1e-10) * 2.0 - 1.0  # [-1, 1]
    feature_dict['dt'] = np.full((N, n_segments), dt_normalized, dtype=np.float32)  # (N, n_segments)

    # Feature 6: Kurtosis shifted (analogous to chiSquared)
    excess_kurtosis = np.mean(normalized ** 4, axis=-1) - 3.0  # (N, n_segments)
    feature_dict['kurtosis_shifted'] = excess_kurtosis + 3.0  # (N, n_segments)

    # Assemble features in specified order
    features = np.zeros((N, n_segments, 6), dtype=np.float32)
    for i, feature_name in enumerate(feature_order):
        if feature_name not in feature_dict:
            raise ValueError(f"Unknown feature: {feature_name}. "
                           f"Available features: {list(feature_dict.keys())}")
        features[:, :, i] = feature_dict[feature_name]

    return features


def sort_by_strength(features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sort segments by strength (std feature).

    Args:
        features: (N, n_segments, 6) array

    Returns:
        sorted_features: (N, n_segments, 6) sorted by std (descending)
        sort_indices: (N, n_segments) indices used for sorting
    """
    N, n_segments, n_features_dim = features.shape

    # Compute strength (std is feature index 1)
    strength = features[:, :, 1]  # (N, n_segments)

    # Get sorting indices (descending order)
    sort_indices = np.argsort(-strength, axis=1)  # (N, n_segments)

    # Apply sorting using np.take_along_axis
    sorted_features = np.zeros_like(features)

    for feature_idx in range(n_features_dim):
        feature_slice = features[:, :, feature_idx]
        sorted_slice = np.take_along_axis(feature_slice, sort_indices, axis=1)
        sorted_features[:, :, feature_idx] = sorted_slice

    return sorted_features, sort_indices


def transform_flooding_batch(data: np.ndarray,
                             station_longitude: float,
                             lon_min: float,
                             lon_max: float,
                             n_segments: int = 30,
                             feature_order: list = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Transform batch of flooding samples (N, 168) to track format (N, 30, 6).

    FULLY VECTORIZED - processes all samples simultaneously.

    IMPORTANT: Always outputs (N, 30, 6) for ATLAS foundation model compatibility.
    - When n_segments < 30: first n_segments filled with data, rest padded with zeros
    - Masks indicate valid segments: True for first n_segments, False for padded

    Args:
        data: (N, 168) array of sea level time series
        station_longitude: Station longitude in degrees
        lon_min, lon_max: Longitude range for normalization
        n_segments: Number of segments to extract (default: 30)
                   Common values: 14 (tidal alignment), 30 (GW compatibility)
        feature_order: List of feature names specifying output order.
                      Default: ['energy_centroid', 'std', 'time_centroid',
                               'tail_asymmetry', 'dt', 'kurtosis_shifted']

    Returns:
        tracks: (N, 30, 6) array of track-like features (padded if n_segments < 30)
        masks: (N, 30) boolean mask (True for valid, False for padded)
    """
    N = data.shape[0]

    # Step 1: Extract segments (N, 30, segment_length)
    segments = extract_segments(data, n_segments)

    # Step 2: Compute features for all segments (N, 30, 6)
    features = compute_features(segments, station_longitude, lon_min, lon_max, feature_order)

    # Step 3: Sort by strength (N, n_segments, 6)
    sorted_features, _ = sort_by_strength(features)

    # Step 4: Pad to max_tracks=30 for ATLAS foundation model compatibility
    # Always output (N, 30, 6) regardless of n_segments setting
    max_tracks = 30
    tracks = np.zeros((N, max_tracks, 6), dtype=np.float32)
    tracks[:, :n_segments, :] = sorted_features  # Fill first n_segments with data

    # Step 5: Create masks (True for valid segments, False for padded)
    masks = np.zeros((N, max_tracks), dtype=bool)
    masks[:, :n_segments] = True  # First n_segments are valid

    return tracks, masks


def process_flooding_dataset(data: np.ndarray,
                             station_longitude: float,
                             lon_min: float,
                             lon_max: float,
                             config: Dict,
                             batch_size: int = 10000,
                             verbose: bool = True) -> Dict[str, np.ndarray]:
    """
    Process entire flooding dataset using vectorized batch processing.

    Args:
        data: (N, 168) array of N sea level time series
        station_longitude: Station longitude in degrees
        lon_min, lon_max: Longitude range for normalization
        config: Configuration dict with processing parameters
        batch_size: Number of samples per batch (default: 10000)
        verbose: Whether to print progress

    Returns:
        processed_data: Dict with 'tracks' (N, 30, 6) and 'tracks_masks' (N, 30)
                       Always padded to 30 for foundation model compatibility
    """
    n_samples = len(data)
    n_segments = config.get('n_segments', 30)

    # Get feature order from config (default maintains compatibility with GW)
    default_feature_order = ['energy_centroid', 'std', 'time_centroid',
                            'tail_asymmetry', 'dt', 'kurtosis_shifted']
    feature_order = config.get('feature_order', default_feature_order)

    # Preallocate output arrays (always 30 tracks for foundation model compatibility)
    max_tracks = 30
    tracks = np.zeros((n_samples, max_tracks, 6), dtype=np.float32)
    masks = np.zeros((n_samples, max_tracks), dtype=bool)

    # Process in batches
    n_batches = (n_samples + batch_size - 1) // batch_size

    if verbose:
        print(f"Processing {n_samples:,} samples in {n_batches} batches...")
        print(f"Feature order: {feature_order}")
        print(f"Station longitude: {station_longitude:.4f}° (normalized dt)")
        print(f"Segments: {n_segments} (padded to {max_tracks} for model compatibility)")

    for batch_idx in range(n_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, n_samples)

        # Process batch (vectorized)
        batch_tracks, batch_masks = transform_flooding_batch(
            data[start_idx:end_idx],
            station_longitude=station_longitude,
            lon_min=lon_min,
            lon_max=lon_max,
            n_segments=n_segments,
            feature_order=feature_order
        )

        # Store results
        tracks[start_idx:end_idx] = batch_tracks
        masks[start_idx:end_idx] = batch_masks

        if verbose:
            pct = 100 * end_idx / n_samples
            print(f"  Batch {batch_idx + 1}/{n_batches}: {end_idx:,}/{n_samples:,} ({pct:.1f}%)")

    if verbose:
        print(f"✓ Completed processing {n_samples:,} samples")
        print(f"  Output shape: tracks={tracks.shape}, masks={masks.shape}")

    # Apply preprocessing if specified in config
    preproc_config = config.get('flooding_preprocessing') if isinstance(config, dict) else getattr(config, 'flooding_preprocessing', None)
    if preproc_config:
        if verbose:
            print(f"\nApplying preprocessing transformations...")
        # Use feature_order for preprocessing (matches actual feature order)
        tracks = apply_preprocessing(tracks, preproc_config, feature_order)
        if verbose:
            print(f"✓ Preprocessing completed")

    return {
        'tracks': tracks,
        'tracks_masks': masks
    }
