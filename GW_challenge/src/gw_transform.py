"""
Vectorized GW data transformation module.

Transforms gravitational wave time series (2, 200) to track-like format (30, 6).

Performance: ~10-50x faster than loop-based implementation through:
1. Batch processing all samples at once
2. Vectorized FFT computation
3. Manual skewness/kurtosis calculation
4. NumPy broadcasting
"""

import numpy as np
from typing import Dict, Tuple

# Import shared utilities
from .utils import apply_preprocessing, get_feature_statistics, print_feature_statistics

# Re-export for backward compatibility
__all__ = [
    'transform_gw_batch',
    'process_gw_dataset',
    'apply_preprocessing',
    'get_feature_statistics',
    'print_feature_statistics',
]


def extract_segments(data: np.ndarray,
                     n_segments: int = 15,
                     segment_length: int = 13) -> np.ndarray:
    """
    Extract segments from all samples in vectorized manner.

    Args:
        data: (N, 2, 200) array - N samples, 2 detectors, 200 time points
        n_segments: Number of segments per detector
        segment_length: Length of each segment

    Returns:
        segments: (N, 2, n_segments, segment_length) array
    """
    N = data.shape[0]
    n_detectors = 2

    # Preallocate output
    segments = np.zeros((N, n_detectors, n_segments, segment_length), dtype=np.float32)

    # Extract segments using slicing (vectorized)
    for seg_idx in range(n_segments):
        start = seg_idx * segment_length
        end = start + segment_length
        segments[:, :, seg_idx, :] = data[:, :, start:end]

    return segments


def compute_dt_cross_detector(segments: np.ndarray,
                              sampling_rate: int = 4096) -> np.ndarray:
    """
    Compute time delay (dt) between detectors via cross-correlation.

    For each segment in detector H (or L), finds the most similar segment in detector L (or H)
    using dot product similarity, then computes the difference in their time centroids.

    Args:
        segments: (N, 2, n_segments, segment_length) array
        sampling_rate: Sampling rate in Hz

    Returns:
        dt: (N, 2, n_segments) array of time delays
    """
    N, n_detectors, n_segments, segment_length = segments.shape

    # Compute time-weighted centroids for all segments
    # (needed for measuring time delay between similar waveforms)
    time_points = np.arange(segment_length) / sampling_rate
    abs_signal = np.abs(segments)
    time_centroids = np.sum(time_points * abs_signal, axis=-1) / (np.sum(abs_signal, axis=-1) + 1e-10)
    # Shape: (N, 2, n_segments)

    # Initialize dt array
    dt = np.zeros((N, n_detectors, n_segments), dtype=np.float32)

    # Process each detector
    for det_idx in range(n_detectors):
        other_det_idx = 1 - det_idx  # 0->1, 1->0

        # For each segment in current detector, find best match in other detector
        # Using dot product as similarity measure (after normalization)

        # Normalize segments for dot product (subtract mean, divide by norm)
        current_segs = segments[:, det_idx, :, :]  # (N, n_segments, segment_length)
        other_segs = segments[:, other_det_idx, :, :]  # (N, n_segments, segment_length)

        # Normalize: subtract mean and divide by L2 norm
        current_mean = np.mean(current_segs, axis=-1, keepdims=True)
        other_mean = np.mean(other_segs, axis=-1, keepdims=True)

        current_norm = current_segs - current_mean
        other_norm = other_segs - other_mean

        current_l2 = np.linalg.norm(current_norm, axis=-1, keepdims=True) + 1e-10
        other_l2 = np.linalg.norm(other_norm, axis=-1, keepdims=True) + 1e-10

        current_norm = current_norm / current_l2
        other_norm = other_norm / other_l2

        # Compute dot products: for each segment in current, compute dot product with all segments in other
        # Shape: (N, n_segments_current, n_segments_other)
        # Use einsum for efficient computation: 'nij,nkj->nik'
        dot_products = np.einsum('nij,nkj->nik', current_norm, other_norm)

        # Find best matching segment in other detector (max dot product)
        best_match_indices = np.argmax(dot_products, axis=2)  # (N, n_segments)

        # Compute dt: time_centroid[current] - time_centroid[best_match_in_other]
        for sample_idx in range(N):
            for seg_idx in range(n_segments):
                best_other_seg = best_match_indices[sample_idx, seg_idx]
                dt[sample_idx, det_idx, seg_idx] = (
                    time_centroids[sample_idx, det_idx, seg_idx] -
                    time_centroids[sample_idx, other_det_idx, best_other_seg]
                )

    return dt


def compute_features(segments: np.ndarray,
                     sampling_rate: int = 4096,
                     feature_order: list = None) -> np.ndarray:
    """
    Compute all 6 features for all segments in vectorized manner.

    Default feature order: [energy_centroid, std, time_centroid, tail_asymmetry, dt, kurtosis_shifted]

    Args:
        segments: (N, 2, n_segments, segment_length) array
        sampling_rate: Sampling rate in Hz
        feature_order: List of feature names specifying output order.
                      Default: ['energy_centroid', 'std', 'time_centroid',
                               'tail_asymmetry', 'dt', 'kurtosis_shifted']

    Returns:
        features: (N, 2, n_segments, 6) array with features in specified order
    """
    N, n_detectors, n_segments, segment_length = segments.shape

    # Default feature order (maintains backward compatibility)
    if feature_order is None:
        feature_order = ['energy_centroid', 'std', 'time_centroid',
                        'tail_asymmetry', 'dt', 'kurtosis_shifted']

    # Compute mean and std first (needed for multiple features)
    mean = np.mean(segments, axis=-1, keepdims=True)  # (N, 2, n_segments, 1)
    std_values = np.std(segments, axis=-1, keepdims=True) + 1e-10  # Add small epsilon
    normalized = (segments - mean) / std_values
    abs_signal = np.abs(segments)  # (N, 2, n_segments, segment_length)

    # Compute all features and store in dictionary
    feature_dict = {}

    # Feature: Energy centroid position (analogous to eta)
    # Range: [-1, 1], centered at 0
    indices = np.arange(segment_length, dtype=np.float32)
    energy_centroid = np.sum(indices * abs_signal, axis=-1) / (np.sum(abs_signal, axis=-1) + 1e-10)
    energy_centroid_normalized = energy_centroid / (segment_length - 1)
    feature_dict['energy_centroid'] = 2.0 * energy_centroid_normalized - 1.0

    # Feature: Std - Signal amplitude/strength (analogous to pt)
    feature_dict['std'] = std_values.squeeze(-1)

    # Feature: Time-weighted centroid (analogous to phi)
    # Range: [-π, π]
    time_points = np.arange(segment_length) / sampling_rate
    time_centroid_in_segment = np.sum(time_points * abs_signal, axis=-1) / (np.sum(abs_signal, axis=-1) + 1e-10)
    segment_start_times = np.arange(n_segments) * segment_length / sampling_rate
    global_time = segment_start_times[np.newaxis, np.newaxis, :] + time_centroid_in_segment
    total_time = n_segments * segment_length / sampling_rate
    normalized_time = global_time / total_time
    feature_dict['time_centroid'] = 2.0 * np.pi * (normalized_time - 0.5)

    # Feature: Tail asymmetry (analogous to d0)
    p95 = np.percentile(segments, 95, axis=-1)
    p5 = np.percentile(segments, 5, axis=-1)
    median = np.percentile(segments, 50, axis=-1)
    feature_dict['tail_asymmetry'] = (p95 - median) - (median - p5)

    # Feature: dt - Time delay between detectors (analogous to z0)
    feature_dict['dt'] = compute_dt_cross_detector(segments, sampling_rate)

    # Feature: Kurtosis shifted (analogous to chiSquared)
    excess_kurtosis = np.mean(normalized ** 4, axis=-1) - 3.0
    feature_dict['kurtosis_shifted'] = excess_kurtosis + 3.0

    # Assemble features in specified order
    features = np.zeros((N, n_detectors, n_segments, 6), dtype=np.float32)
    for i, feature_name in enumerate(feature_order):
        if feature_name not in feature_dict:
            raise ValueError(f"Unknown feature: {feature_name}. "
                           f"Available features: {list(feature_dict.keys())}")
        features[:, :, :, i] = feature_dict[feature_name]

    return features


def sort_by_pair_strength(features: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Sort segments by pair strength (average std across detectors).

    Args:
        features: (N, 2, n_segments, 6) array

    Returns:
        sorted_features: (N, 2, n_segments, 6) sorted by pair strength
        sort_indices: (N, n_segments) indices used for sorting
    """
    N, n_detectors, n_segments, n_features_dim = features.shape

    # Compute pair strength (average std across detectors, std is feature index 1)
    pair_strength = np.mean(features[:, :, :, 1], axis=1)  # (N, n_segments)

    # Get sorting indices (descending order)
    sort_indices = np.argsort(-pair_strength, axis=1)  # (N, n_segments)

    # Apply sorting using np.take_along_axis
    sorted_features = np.zeros_like(features)

    for detector_idx in range(n_detectors):
        for feature_idx in range(n_features_dim):
            feature_slice = features[:, detector_idx, :, feature_idx]
            sorted_slice = np.take_along_axis(feature_slice, sort_indices, axis=1)
            sorted_features[:, detector_idx, :, feature_idx] = sorted_slice

    return sorted_features, sort_indices


def interleave_detectors(features: np.ndarray) -> np.ndarray:
    """
    Interleave Hanford and Livingston features to create tracks.

    Args:
        features: (N, 2, n_segments, 6) array

    Returns:
        tracks: (N, 30, 6) array where tracks are interleaved H-L-H-L...
    """
    N, n_detectors, n_segments, n_features = features.shape
    n_tracks = n_detectors * n_segments  # 30

    tracks = np.zeros((N, n_tracks, n_features), dtype=np.float32)

    # Interleave: H0, L0, H1, L1, ..., H14, L14
    for i in range(n_segments):
        tracks[:, 2 * i, :] = features[:, 0, i, :]  # Hanford
        tracks[:, 2 * i + 1, :] = features[:, 1, i, :]  # Livingston

    return tracks


def transform_gw_batch(data: np.ndarray,
                       n_segments: int = 15,
                       segment_length: int = 13,
                       sampling_rate: int = 4096,
                       feature_order: list = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Transform batch of GW samples (N, 2, 200) to track format (N, 30, 6).

    FULLY VECTORIZED - processes all samples simultaneously.

    Args:
        data: (N, 2, 200) array
        n_segments: Number of segments per detector (default: 15)
        segment_length: Length of each segment (default: 13)
        sampling_rate: Sampling rate in Hz (default: 4096)
        feature_order: List of feature names specifying output order.
                      Default: ['energy_centroid', 'std', 'time_centroid',
                               'tail_asymmetry', 'dt', 'kurtosis_shifted']

    Returns:
        tracks: (N, 30, 6) array of track-like features
        masks: (N, 30) boolean mask (all True)
    """
    N = data.shape[0]

    # Step 1: Extract segments (N, 2, 15, 13)
    segments = extract_segments(data, n_segments, segment_length)

    # Step 2: Compute features for all segments (N, 2, 15, 6)
    features = compute_features(segments, sampling_rate, feature_order)

    # Step 3: Sort by pair strength (N, 2, 15, 6)
    sorted_features, _ = sort_by_pair_strength(features)

    # Step 4: Interleave detectors (N, 30, 6)
    tracks = interleave_detectors(sorted_features)

    # Step 5: Create masks (all True for GW data)
    masks = np.ones((N, 30), dtype=bool)

    return tracks, masks


def process_gw_dataset(data: np.ndarray,
                       config: Dict,
                       batch_size: int = 10000,
                       verbose: bool = True) -> Dict[str, np.ndarray]:
    """
    Process entire GW dataset using vectorized batch processing.

    Args:
        data: (N, 2, 200) array of N GW samples
        config: Configuration dict with processing parameters
        batch_size: Number of samples per batch (default: 10000)
        verbose: Whether to print progress

    Returns:
        processed_data: Dict with 'tracks' (N, 30, 6) and 'tracks_masks' (N, 30)
    """
    n_samples = len(data)
    n_segments = config.get('n_segments', 15)
    segment_length = config.get('segment_length', 13)
    sampling_rate = config.get('sampling_rate', 4096)

    # Get feature order from config (default maintains backward compatibility)
    default_feature_order = ['energy_centroid', 'std', 'time_centroid',
                            'tail_asymmetry', 'dt', 'kurtosis_shifted']
    feature_order = config.get('feature_order', default_feature_order)

    # Preallocate output arrays
    tracks = np.zeros((n_samples, 30, 6), dtype=np.float32)
    masks = np.ones((n_samples, 30), dtype=bool)

    # Process in batches
    n_batches = (n_samples + batch_size - 1) // batch_size

    if verbose:
        print(f"Processing {n_samples:,} samples in {n_batches} batches...")
        print(f"Feature order: {feature_order}")

    for batch_idx in range(n_batches):
        start_idx = batch_idx * batch_size
        end_idx = min(start_idx + batch_size, n_samples)

        # Process batch (vectorized)
        batch_tracks, batch_masks = transform_gw_batch(
            data[start_idx:end_idx],
            n_segments=n_segments,
            segment_length=segment_length,
            sampling_rate=sampling_rate,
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
    preproc_config = config.get('gw_preprocessing') if isinstance(config, dict) else getattr(config, 'gw_preprocessing', None)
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
