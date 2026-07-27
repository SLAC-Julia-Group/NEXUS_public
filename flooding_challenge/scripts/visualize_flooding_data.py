"""
Visualize flooding prediction data.

Generates 2-stage comparison plots:
1. Extracted features (before preprocessing)
2. Preprocessed features (after config transformations)

Usage:
    python flooding_challenge/scripts/visualize_flooding_data.py \\
        --config flooding_challenge/configs/flooding_data_prep.yaml
    python flooding_challenge/scripts/visualize_flooding_data.py \\
        --config flooding_challenge/configs/flooding_data_prep.yaml --max-samples 10000
"""

import sys
import os
import argparse
import numpy as np
import scipy.io
import matplotlib.pyplot as plt
from pathlib import Path

# Add parent directory to import project modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from flooding_challenge.src.utils import SimpleConfig
from flooding_challenge.src.flooding_transform import transform_flooding_batch, apply_preprocessing


def plot_histogram_with_edge(ax, data, bins, color, alpha_fill, label):
    """Plot histogram with filled bars and darker edge lines (ATLAS style)."""
    # Plot filled histogram
    n, bins_edges, patches = ax.hist(data, bins=bins, alpha=alpha_fill,
                                     color=color, label=label, density=True)

    # Extract face color and create darker edge color
    face_color = patches[0].get_facecolor()
    edge_color = tuple(max(0, c * 0.7) for c in face_color[:3]) + (1.0,)

    # Plot edge lines
    ax.hist(data, bins=bins, histtype='step', color=edge_color,
           linewidth=1.5, density=True)


def load_and_visualize(config: SimpleConfig, max_samples: int = None):
    """Load data, extract features, and create visualization plots."""
    data_path = Path(config.data_path)
    mat_file = data_path / config.mat_file

    print(f"\nLoading sample data from: {mat_file}")
    mat_data = scipy.io.loadmat(str(mat_file))

    # Load data from ALL training stations
    training_stations = config.stations['training']
    n_stations = len(training_stations)
    print(f"  Loading {n_stations} training stations...")

    all_station_names = [s[0] for s in mat_data['sname'][0]]
    lon_min = mat_data['lontg'].flatten().min()
    lon_max = mat_data['lontg'].flatten().max()

    # Storage for all stations
    all_raw_tracks = []
    all_raw_masks = []
    all_preprocessed_tracks = []
    station_labels = []

    for station_name in training_stations:
        station_idx = all_station_names.index(station_name)
        timeseries = mat_data['sltg'][:, station_idx]
        longitude = mat_data['lontg'].flatten()[station_idx]

        # Generate sliding windows
        history_hours = config.history_days * 24
        step_size = config.step_size_hours
        n_samples_max = (len(timeseries) - history_hours) // step_size

        # Use fewer samples per station to keep total reasonable
        samples_per_station = max_samples // n_stations if max_samples else min(n_samples_max, 2000)
        n_samples = min(n_samples_max, samples_per_station)

        data = np.zeros((n_samples, history_hours), dtype=np.float32)
        for i in range(n_samples):
            start_idx = i * step_size
            data[i] = timeseries[start_idx:start_idx + history_hours]

        print(f"    {station_name}: {n_samples:,} samples")

        # Extract raw features
        feature_order = config.flooding_features
        raw_tracks, raw_masks = transform_flooding_batch(
            data, longitude, lon_min, lon_max,
            n_segments=config.n_segments,
            feature_order=feature_order
        )

        # Apply preprocessing
        preprocessed_tracks = apply_preprocessing(
            raw_tracks.copy(),
            config.flooding_preprocessing,
            feature_order
        )

        all_raw_tracks.append(raw_tracks)
        all_raw_masks.append(raw_masks)
        all_preprocessed_tracks.append(preprocessed_tracks)
        station_labels.append(station_name)

    # Create plots with all stations
    output_dir = Path('flooding_challenge') / 'plots'
    output_dir.mkdir(parents=True, exist_ok=True)

    # Color palette for stations
    colors = plt.cm.tab10(np.linspace(0, 1, n_stations))

    # Plot 1: Raw features (all stations)
    print("\nPlotting raw features (all stations)...")
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Sea Level Flooding Features - All Training Stations (Extracted, Before Preprocessing)',
                 fontsize=16, fontweight='bold')

    for i, feat_name in enumerate(feature_order):
        ax = axes[i // 3, i % 3]

        # Plot each station with different color
        for j, (raw_tracks, raw_masks, sname) in enumerate(zip(all_raw_tracks, all_raw_masks, station_labels)):
            # Only plot valid tracks (mask=True), exclude padded tracks
            feat_data = raw_tracks[:, :, i][raw_masks]
            n_tracks = len(feat_data)
            label = f"{sname} ({n_tracks:,} tracks)"
            ax.hist(feat_data, bins=80, alpha=0.4, color=colors[j],
                   label=label, histtype='stepfilled')

        ax.set_xlabel(feat_name, fontsize=11)
        ax.set_ylabel('Counts (log scale)', fontsize=11)
        ax.set_yscale('log')
        ax.legend(fontsize=8, loc='best', ncol=2)
        ax.grid(alpha=0.3)
        ax.set_title(f'{feat_name}', fontsize=12)

    plt.tight_layout()
    raw_plot = output_dir / 'extracted_features.png'
    plt.savefig(raw_plot, dpi=150, bbox_inches='tight')
    print(f"  Saved: {raw_plot}")
    plt.close()

    # Plot 2: Preprocessed features (all stations)
    print("Plotting preprocessed features (all stations)...")
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('Sea Level Flooding Features - All Training Stations (Preprocessed)',
                 fontsize=16, fontweight='bold')

    for i, feat_name in enumerate(feature_order):
        ax = axes[i // 3, i % 3]

        # Plot each station with different color
        for j, (preproc_tracks, preproc_masks, sname) in enumerate(zip(all_preprocessed_tracks, all_raw_masks, station_labels)):
            # Only plot valid tracks (mask=True), exclude padded tracks
            feat_data = preproc_tracks[:, :, i][preproc_masks]
            n_tracks = len(feat_data)
            label = f"{sname} ({n_tracks:,} tracks)"
            ax.hist(feat_data, bins=80, alpha=0.4, color=colors[j],
                   label=label, histtype='stepfilled')

        ax.set_xlabel(feat_name, fontsize=11)
        ax.set_ylabel('Counts (log scale)', fontsize=11)
        ax.set_yscale('log')
        ax.legend(fontsize=8, loc='best', ncol=2)
        ax.grid(alpha=0.3)
        ax.set_title(f'{feat_name}', fontsize=12)

    plt.tight_layout()
    preproc_plot = output_dir / 'preprocessed_features.png'
    plt.savefig(preproc_plot, dpi=150, bbox_inches='tight')
    print(f"  Saved: {preproc_plot}")
    plt.close()

    print(f"\n✓ Visualization complete for {n_stations} stations")


def main():
    parser = argparse.ArgumentParser(description='Visualize flooding prediction data')
    parser.add_argument('--config', required=True, help='Path to config YAML file')
    parser.add_argument('--max-samples', type=int, default=None,
                       help='Maximum number of samples to visualize (default: all)')
    args = parser.parse_args()

    config = SimpleConfig.from_yaml(args.config)
    load_and_visualize(config, max_samples=args.max_samples)


if __name__ == '__main__':
    main()
