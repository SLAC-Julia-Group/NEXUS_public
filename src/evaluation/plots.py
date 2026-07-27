"""
Plotting utilities for model evaluation.
"""

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np


def plot_feature_histograms(
    predictions: Dict,
    feature_names: List[str],
    output_dir: Path,
    bins: int = 100,
    alpha: float = 0.6,
    features_to_plot: Optional[List[str]] = None,
    x_ranges: Optional[Dict[str, List[float]]] = None
):
    """
    Plot histograms comparing input vs output for all features.

    Args:
        predictions: Dictionary with inputs, outputs, masks
        feature_names: List of feature names
        output_dir: Directory to save plots
        bins: Number of histogram bins
        alpha: Transparency for overlapping histograms
        features_to_plot: Subset of features to plot (default: all)
        x_ranges: Dictionary mapping feature names to [min, max] ranges (optional)
    """
    inputs = predictions['inputs']
    outputs = predictions['outputs']
    masks = predictions['masks']

    if features_to_plot is None:
        features_to_plot = feature_names

    # Create output directory
    plot_dir = output_dir / "feature_histograms"
    plot_dir.mkdir(parents=True, exist_ok=True)

    # Count events and tracks for legend
    n_events = len(inputs)
    n_tracks = int(masks.sum())

    print(f"\nGenerating feature histograms...")

    for feat_idx, feat_name in enumerate(feature_names):
        if feat_name not in features_to_plot:
            continue

        # Extract feature values
        input_feat = inputs[:, :, feat_idx]
        output_feat = outputs[:, :, feat_idx]

        # Apply mask to get valid tracks only
        input_masked = input_feat[masks]
        output_masked = output_feat[masks]

        # Calculate residuals
        residuals = input_masked - output_masked

        # Get x-axis range for this feature if specified
        x_range = None
        if x_ranges and feat_name in x_ranges:
            range_value = x_ranges[feat_name]
            if range_value is not None:  # Check if not explicitly set to null
                x_range = tuple(range_value)  # Convert to tuple

        # Create plot with 3 subplots (1 row, 3 columns)
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 6))

        # Count tracks for input and output (should be the same)
        n_input_tracks = len(input_masked)
        n_output_tracks = len(output_masked)

        # First subplot: Input vs Output (linear scale)
        ax1.hist(input_masked, bins=bins, alpha=alpha, label=f'Input (Truth) - {n_input_tracks:,} tracks',
                 color='blue', range=x_range)
        ax1.hist(output_masked, bins=bins, alpha=alpha, label=f'Output (Reconstruction) - {n_output_tracks:,} tracks',
                 color='red', range=x_range)
        ax1.set_xlabel(feat_name, fontsize=12)
        ax1.set_ylabel('Counts', fontsize=12)
        ax1.set_title(f'Feature Reconstruction (Linear): {feat_name}', fontsize=14, fontweight='bold')
        ax1.legend([f'Input (Truth) - {n_input_tracks:,} tracks',
                    f'Output (Reconstruction) - {n_output_tracks:,} tracks',
                    f'Events: {n_events:,}'],
                   fontsize=10, loc='best')
        ax1.grid(True, alpha=0.3)
        if x_range is not None:
            ax1.set_xlim(x_range)

        # Second subplot: Input vs Output (log scale)
        ax2.hist(input_masked, bins=bins, alpha=alpha, label=f'Input (Truth) - {n_input_tracks:,} tracks',
                 color='blue', range=x_range)
        ax2.hist(output_masked, bins=bins, alpha=alpha, label=f'Output (Reconstruction) - {n_output_tracks:,} tracks',
                 color='red', range=x_range)
        ax2.set_xlabel(feat_name, fontsize=12)
        ax2.set_ylabel('Counts (log scale)', fontsize=12)
        ax2.set_yscale('log')  # Set y-axis to log scale
        ax2.set_title(f'Feature Reconstruction (Log): {feat_name}', fontsize=14, fontweight='bold')
        ax2.legend([f'Input (Truth) - {n_input_tracks:,} tracks',
                    f'Output (Reconstruction) - {n_output_tracks:,} tracks',
                    f'Events: {n_events:,}'],
                   fontsize=10, loc='best')
        ax2.grid(True, alpha=0.3)
        if x_range is not None:
            ax2.set_xlim(x_range)

        # Third subplot: Residuals
        ax3.hist(residuals, bins=bins, alpha=0.7, color='green')
        ax3.set_xlabel(f'{feat_name} Residual', fontsize=12)
        ax3.set_ylabel('Counts (log scale)', fontsize=12)
        ax3.set_yscale('log')  # Set y-axis to log scale
        ax3.set_title(f'Residuals: {feat_name}', fontsize=14, fontweight='bold')
        ax3.legend([f'Residuals (Input - Output)',
                    f'Events: {n_events:,} | Tracks: {n_tracks:,}'],
                   fontsize=10, loc='best')
        ax3.grid(True, alpha=0.3)
        ax3.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5)

        # Save plot
        plot_path = plot_dir / f"{feat_name}_histogram.png"
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()

    print(f"Feature histograms saved to: {plot_dir}")


def plot_track_comparison(
    predictions: Dict,
    feature_names: List[str],
    output_dir: Path,
    track_selection: str = "leading",
    bins: int = 100,
    alpha: float = 0.6,
    features_to_plot: Optional[List[str]] = None,
    x_ranges: Optional[Dict[str, List[float]]] = None
):
    """
    Plot histograms for specific track selection (leading or subleading pT).

    Args:
        predictions: Dictionary with inputs, outputs, masks
        feature_names: List of feature names
        output_dir: Directory to save plots
        track_selection: "leading" for highest pT, "subleading" for 2nd highest
        bins: Number of histogram bins
        alpha: Transparency for overlapping histograms
        features_to_plot: Subset of features to plot (default: all)
        x_ranges: Dictionary mapping feature names to [min, max] ranges (optional)
    """
    inputs = predictions['inputs']
    outputs = predictions['outputs']
    masks = predictions['masks']

    if features_to_plot is None:
        features_to_plot = feature_names

    # Find pT feature index (assuming it's in the feature list)
    try:
        pt_idx = feature_names.index('pt')
    except ValueError:
        print(f"Warning: 'pt' feature not found, cannot select {track_selection} track")
        return

    # Select tracks based on pT
    n_total_events = inputs.shape[0]
    selected_inputs = []
    selected_outputs = []

    print(f"\nSelecting {track_selection} pT tracks...")

    for i in range(n_total_events):
        # Get valid tracks for this event
        valid_mask = masks[i]
        if not valid_mask.any():
            continue

        # Get pT values for valid tracks
        pt_values = inputs[i, :, pt_idx]
        pt_valid = pt_values[valid_mask]

        # Sort by pT (descending)
        sorted_indices = np.argsort(pt_valid)[::-1]

        # Select track
        if track_selection == "leading":
            if len(sorted_indices) >= 1:
                track_idx = sorted_indices[0]
        elif track_selection == "subleading":
            if len(sorted_indices) >= 2:
                track_idx = sorted_indices[1]
            else:
                continue
        else:
            raise ValueError(f"Unknown track_selection: {track_selection}")

        # Get original index in the padded array
        valid_indices = np.where(valid_mask)[0]
        original_idx = valid_indices[track_idx]

        # Extract features for selected track
        selected_inputs.append(inputs[i, original_idx, :])
        selected_outputs.append(outputs[i, original_idx, :])

    if len(selected_inputs) == 0:
        print(f"Warning: No {track_selection} tracks found")
        return

    selected_inputs = np.array(selected_inputs)
    selected_outputs = np.array(selected_outputs)

    # Count successful events (1 track per successful event)
    n_events = len(selected_inputs)
    n_tracks = n_events

    print(f"Found {n_events}/{n_total_events} events with {track_selection} track ({100*n_events/n_total_events:.1f}%)")

    # Create output directory
    plot_dir = output_dir / f"{track_selection}_track"
    plot_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating {track_selection} track histograms...")

    # Plot each feature
    for feat_idx, feat_name in enumerate(feature_names):
        if feat_name not in features_to_plot:
            continue

        input_feat = selected_inputs[:, feat_idx]
        output_feat = selected_outputs[:, feat_idx]

        # Calculate residuals
        residuals = input_feat - output_feat

        # Get x-axis range for this feature if specified
        x_range = None
        if x_ranges and feat_name in x_ranges:
            range_value = x_ranges[feat_name]
            if range_value is not None:  # Check if not explicitly set to null
                x_range = tuple(range_value)  # Convert to tuple

        # Create plot with 2x2 subplots
        fig = plt.figure(figsize=(16, 12))
        ax1 = plt.subplot(2, 2, 1)
        ax2 = plt.subplot(2, 2, 2)
        ax3 = plt.subplot(2, 2, 3)
        ax4 = plt.subplot(2, 2, 4)

        # Track counts
        n_input_tracks = len(input_feat)
        n_output_tracks = len(output_feat)

        # Top-left subplot: Input vs Output histogram (linear scale)
        ax1.hist(input_feat, bins=bins, alpha=alpha, label=f'Input (Truth) - {n_input_tracks:,} tracks',
                 color='blue', range=x_range)
        ax1.hist(output_feat, bins=bins, alpha=alpha, label=f'Output (Reconstruction) - {n_output_tracks:,} tracks',
                 color='red', range=x_range)
        ax1.set_xlabel(feat_name, fontsize=12)
        ax1.set_ylabel('Counts', fontsize=12)
        title = f'{track_selection.capitalize()} pT Track (Linear): {feat_name}'
        ax1.set_title(title, fontsize=14, fontweight='bold')
        ax1.legend([f'Input (Truth) - {n_input_tracks:,} tracks',
                    f'Output (Reconstruction) - {n_output_tracks:,} tracks',
                    f'Events: {n_events:,}'],
                   fontsize=10, loc='best')
        ax1.grid(True, alpha=0.3)
        if x_range is not None:
            ax1.set_xlim(x_range)

        # Top-right subplot: Input vs Output histogram (log scale)
        ax2.hist(input_feat, bins=bins, alpha=alpha, label=f'Input (Truth) - {n_input_tracks:,} tracks',
                 color='blue', range=x_range)
        ax2.hist(output_feat, bins=bins, alpha=alpha, label=f'Output (Reconstruction) - {n_output_tracks:,} tracks',
                 color='red', range=x_range)
        ax2.set_xlabel(feat_name, fontsize=12)
        ax2.set_ylabel('Counts (log scale)', fontsize=12)
        ax2.set_yscale('log')  # Set y-axis to log scale
        title_log = f'{track_selection.capitalize()} pT Track (Log): {feat_name}'
        ax2.set_title(title_log, fontweight='bold')
        ax2.legend([f'Input (Truth) - {n_input_tracks:,} tracks',
                    f'Output (Reconstruction) - {n_output_tracks:,} tracks',
                    f'Events: {n_events:,}'],
                   fontsize=10, loc='best')
        ax2.grid(True, alpha=0.3)
        if x_range is not None:
            ax2.set_xlim(x_range)

        # Bottom-right subplot: Residuals histogram
        ax4.hist(residuals, bins=bins, alpha=0.7, color='green')
        ax4.set_xlabel(f'{feat_name} Residual', fontsize=12)
        ax4.set_ylabel('Counts (log scale)', fontsize=12)
        ax4.set_yscale('log')  # Set y-axis to log scale
        title_res = f'{track_selection.capitalize()} pT Track Residuals: {feat_name}'
        ax4.set_title(title_res, fontsize=14, fontweight='bold')
        ax4.legend([f'Residuals (Input - Output)',
                    f'Events: {n_events:,} | Tracks: {n_tracks:,}'],
                   fontsize=10, loc='best')
        ax4.grid(True, alpha=0.3)
        ax4.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5)

        # Bottom-left subplot: 2D histogram (Input vs Output) with white background
        # Ensure x and y ranges are the same for 2D histogram
        if x_range is not None:
            # Use the specified range for both x and y axes
            hist_range = [list(x_range), list(x_range)]
        else:
            # Auto-range: use the same range for both axes (min to max of both input and output)
            data_min = min(input_feat.min(), output_feat.min())
            data_max = max(input_feat.max(), output_feat.max())
            hist_range = [[data_min, data_max], [data_min, data_max]]

        # Create custom colormap with white background (for zero values)
        from matplotlib.colors import LinearSegmentedColormap
        viridis = plt.cm.viridis
        colors = viridis(np.linspace(0, 1, 256))
        colors[0] = [1, 1, 1, 1]  # Set first color (0 count) to white
        custom_cmap = LinearSegmentedColormap.from_list('viridis_white', colors)

        h = ax3.hist2d(input_feat, output_feat, bins=bins, range=hist_range, cmap=custom_cmap)
        ax3.set_xlabel(f'{feat_name} Input (Truth)', fontsize=12)
        ax3.set_ylabel(f'{feat_name} Output (Reconstruction)', fontsize=12)
        ax3.set_title(f'2D Correlation: {feat_name}', fontsize=14, fontweight='bold')

        # Set axis limits to match the histogram range (ensures square plot with same x/y scale)
        ax3.set_xlim(hist_range[0])
        ax3.set_ylim(hist_range[1])
        ax3.set_aspect('equal', adjustable='box')  # Force square aspect ratio

        # Add diagonal line (perfect reconstruction)
        ax3.plot(hist_range[0], hist_range[1], 'r--', linewidth=2, alpha=0.7, label='Perfect Reconstruction')
        ax3.legend(fontsize=10, loc='best')
        ax3.grid(True, alpha=0.3)
        # Add colorbar
        cbar = plt.colorbar(h[3], ax=ax3)
        cbar.set_label('Counts', fontsize=12)

        # Save plot
        plot_path = plot_dir / f"{feat_name}_histogram.png"
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()

    print(f"{track_selection.capitalize()} track histograms saved to: {plot_dir}")


def compute_event_features(predictions: Dict, feature_names: List[str]) -> Dict:
    """
    Compute event-level features from track-level data.

    Args:
        predictions: Dictionary with inputs, outputs, masks
        feature_names: List of feature names

    Returns:
        Dictionary with event-level features for both input and output
    """
    inputs = predictions['inputs']
    outputs = predictions['outputs']
    masks = predictions['masks']

    # Find feature indices
    try:
        pt_idx = feature_names.index('pt')
        eta_idx = feature_names.index('eta')
        phi_idx = feature_names.index('phi')
    except ValueError as e:
        raise ValueError(f"Required features (pt, eta, phi) not found: {e}")

    n_events = inputs.shape[0]

    # Initialize result arrays
    event_features = {
        'input': {},
        'output': {}
    }

    for data_type, data in [('input', inputs), ('output', outputs)]:
        vector_sum_pt = np.zeros(n_events)
        scalar_sum_pt = np.zeros(n_events)
        scalar_sum_p = np.zeros(n_events)

        for i in range(n_events):
            # Get valid tracks for this event
            valid_mask = masks[i]

            # Extract features for valid tracks
            pt = data[i, valid_mask, pt_idx]
            eta = data[i, valid_mask, eta_idx]
            phi = data[i, valid_mask, phi_idx]

            # 1. Scalar sum pt: sum of pt magnitudes
            scalar_sum_pt[i] = np.sum(pt)

            # 2. Vector sum pt: |sum of (px, py)|
            # px = pt * cos(phi), py = pt * sin(phi)
            px = pt * np.cos(phi)
            py = pt * np.sin(phi)
            px_sum = np.sum(px)
            py_sum = np.sum(py)
            vector_sum_pt[i] = np.sqrt(px_sum**2 + py_sum**2)

            # 3. Scalar sum p: |sum of (px, py, pz)|
            # pz = pt * sinh(eta)
            pz = pt * np.sinh(eta)
            pz_sum = np.sum(pz)
            scalar_sum_p[i] = np.sqrt(px_sum**2 + py_sum**2 + pz_sum**2)

        event_features[data_type] = {
            'vector_sum_pt': vector_sum_pt,
            'scalar_sum_pt': scalar_sum_pt,
            'scalar_sum_p': scalar_sum_p
        }

    return event_features


def plot_event_features(
    predictions: Dict,
    feature_names: List[str],
    output_dir: Path,
    bins: int = 100,
    alpha: float = 0.6,
    x_ranges: Optional[Dict[str, List[float]]] = None
):
    """
    Plot event-level features (vector sum pt, scalar sum pt, scalar sum p).

    Args:
        predictions: Dictionary with inputs, outputs, masks
        feature_names: List of track feature names
        output_dir: Directory to save plots
        bins: Number of histogram bins
        alpha: Transparency for overlapping histograms
        x_ranges: Dictionary mapping feature names to [min, max] ranges (optional)
    """
    print("\nGenerating event-level feature plots...")

    # Compute event-level features
    event_features = compute_event_features(predictions, feature_names)

    # Create output directory
    plot_dir = output_dir / "event_features"
    plot_dir.mkdir(parents=True, exist_ok=True)

    n_events = len(predictions['inputs'])

    # Define features to plot with their descriptions
    # Note: Units removed because data is normalized
    features_info = {
        'vector_sum_pt': {
            'label': 'Vector Sum pT',
            'description': 'Vector Sum pT = |Σ(pT·cos(φ), pT·sin(φ))|'
        },
        'scalar_sum_pt': {
            'label': 'Scalar Sum pT',
            'description': 'Scalar Sum pT = Σ|pT|'
        },
        'scalar_sum_p': {
            'label': 'Scalar Sum p',
            'description': 'Scalar Sum p = |Σ(pT·cos(φ), pT·sin(φ), pT·sinh(η))|'
        }
    }

    for feat_name, feat_info in features_info.items():
        input_feat = event_features['input'][feat_name]
        output_feat = event_features['output'][feat_name]
        residuals = input_feat - output_feat

        # Get x-axis range if specified
        x_range = None
        if x_ranges and feat_name in x_ranges:
            range_value = x_ranges[feat_name]
            if range_value is not None:
                x_range = tuple(range_value)

        # Create plot with 3 subplots (1 row, 3 columns)
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(24, 6))

        # Main title with description
        fig.suptitle(f"{feat_info['label']}: {feat_info['description']}",
                     fontsize=16, fontweight='bold', y=1.02)

        # First subplot: Input vs Output (linear scale)
        ax1.hist(input_feat, bins=bins, alpha=alpha, label=f'Input (Truth)',
                 color='blue', range=x_range)
        ax1.hist(output_feat, bins=bins, alpha=alpha, label=f'Output (Reconstruction)',
                 color='red', range=x_range)
        ax1.set_xlabel(f"{feat_info['label']} (normalized)", fontsize=12)
        ax1.set_ylabel('Counts', fontsize=12)
        ax1.set_title(f'{feat_info["label"]} (Linear Scale)', fontsize=14, fontweight='bold')
        ax1.legend([f'Input (Truth)', f'Output (Reconstruction)', f'Events: {n_events:,}'],
                   fontsize=10, loc='best')
        ax1.grid(True, alpha=0.3)
        if x_range is not None:
            ax1.set_xlim(x_range)

        # Second subplot: Input vs Output (log scale)
        ax2.hist(input_feat, bins=bins, alpha=alpha, label=f'Input (Truth)',
                 color='blue', range=x_range)
        ax2.hist(output_feat, bins=bins, alpha=alpha, label=f'Output (Reconstruction)',
                 color='red', range=x_range)
        ax2.set_xlabel(f"{feat_info['label']} (normalized)", fontsize=12)
        ax2.set_ylabel('Counts (log scale)', fontsize=12)
        ax2.set_yscale('log')
        ax2.set_title(f'{feat_info["label"]} (Log Scale)', fontsize=14, fontweight='bold')
        ax2.legend([f'Input (Truth)', f'Output (Reconstruction)', f'Events: {n_events:,}'],
                   fontsize=10, loc='best')
        ax2.grid(True, alpha=0.3)
        if x_range is not None:
            ax2.set_xlim(x_range)

        # Third subplot: Residuals
        ax3.hist(residuals, bins=bins, alpha=0.7, color='green')
        ax3.set_xlabel(f'{feat_info["label"]} Residual (normalized)', fontsize=12)
        ax3.set_ylabel('Counts (log scale)', fontsize=12)
        ax3.set_yscale('log')
        ax3.set_title(f'Residuals: {feat_info["label"]}', fontsize=14, fontweight='bold')
        ax3.legend([f'Residuals (Input - Output)', f'Events: {n_events:,}'],
                   fontsize=10, loc='best')
        ax3.grid(True, alpha=0.3)
        ax3.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5)

        # Save plot
        plot_path = plot_dir / f"{feat_name}_histogram.png"
        plt.tight_layout()
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()

    print(f"Event-level feature plots saved to: {plot_dir}")
