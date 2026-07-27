"""
Visualize GW data distributions: extracted vs preprocessed features.

Generates two comparison figures showing background, BBH, and SGLF distributions:
- Figure 1: Extracted features (raw features after extraction, no preprocessing)
- Figure 2: Preprocessed features (after applying gw_preprocessing transforms)

This script loads RAW GW data and processes it through both stages to show
the effect of preprocessing transformations.

Usage:
    python GW_challenge/scripts/visualize_gw_data.py --config GW_challenge/configs/gw_ad_data_prep.yaml
    python GW_challenge/scripts/visualize_gw_data.py --config GW_challenge/configs/gw_ad_data_prep.yaml --max-samples 10000
"""

import sys
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Add parent directory to import project modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from GW_challenge.src.utils import SimpleConfig, apply_preprocessing
from GW_challenge.src.gw_transform import transform_gw_batch


def plot_histogram_with_edge(ax, values, label, bins=50, alpha_fill=0.3, alpha_edge=1.0):
    """Plot histogram with matching edge line for better visibility (ATLAS style)."""
    counts, bin_edges, patches = ax.hist(values, bins=bins, alpha=alpha_fill,
                                         label=label, density=False)

    # Darker edge color
    face_color = patches[0].get_facecolor()
    edge_color = (face_color[0] * 0.7, face_color[1] * 0.7, face_color[2] * 0.7)

    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    ax.plot(bin_centers, counts, color=edge_color, linewidth=1.5, alpha=alpha_edge)


def load_raw_data(config: SimpleConfig, max_samples: int = None) -> dict:
    """Load raw GW data files (before any processing)."""
    data_path = Path(config.data_path)
    datasets = {}

    for name, filename, fmt in [
        ('Background', config.background_file, 'npz'),
        ('BBH', config.bbh_file, 'npy'),
        ('SGLF', config.sglf_file, 'npy')
    ]:
        filepath = data_path / filename
        if filepath.exists():
            print(f"Loading {name} from: {filepath}")
            data = np.load(filepath)['data'] if fmt == 'npz' else np.load(filepath)
            if max_samples and len(data) > max_samples:
                data = data[:max_samples]
            datasets[name] = data
            print(f"  Loaded {len(data):,} samples")
        else:
            print(f"⚠ {name} not found: {filepath}")

    return datasets


def extract_features_from_tracks(tracks, masks, feature_names):
    """Extract all features from tracks, flattening across samples and tracks."""
    features = {}
    for i, feat_name in enumerate(feature_names):
        feature_data = tracks[:, :, i]  # (N, 30)
        features[feat_name] = feature_data[masks]  # Flatten valid tracks
    return features


def plot_feature_distributions(data_dict, feature_names, title, subtitle, save_path):
    """Plot feature distributions in a 2x3 grid layout."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()

    for idx, feat_name in enumerate(feature_names):
        ax = axes[idx]

        for dataset_name, features in data_dict.items():
            values = features[feat_name]
            if len(values) > 0:
                label = f"{dataset_name} ({len(values):,} tracks)"
                plot_histogram_with_edge(ax, values, label, bins=50)

        ax.set_xlabel(feat_name, fontsize=11)
        ax.set_ylabel('Counts (log scale)', fontsize=11)
        ax.set_yscale('log')
        ax.set_title(feat_name, fontsize=12, fontweight='bold')
        ax.legend(fontsize=8, loc='best')
        ax.grid(True, alpha=0.3)

    # Count subtitle lines to adjust spacing
    n_subtitle_lines = subtitle.count('\n') + 1

    # Adjust positions based on subtitle lines
    if n_subtitle_lines > 1:
        title_y = 0.99
        subtitle_y = 0.90
        top_margin = 0.90
    else:
        title_y = 0.995
        subtitle_y = 0.96
        top_margin = 0.96

    fig.suptitle(title, fontsize=16, fontweight='bold', y=title_y)
    fig.text(0.5, subtitle_y, subtitle, ha='center', fontsize=10, style='italic')

    plt.tight_layout(rect=[0, 0, 1, top_margin])

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"✓ Saved: {save_path}")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Visualize GW data distributions')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to config file')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Output directory for plots (default: GW_challenge/plots)')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Max samples per dataset (default: all)')
    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("GW DATA VISUALIZATION")
    print("=" * 80)

    # Load configuration
    print(f"\nLoading config from: {args.config}")
    config = SimpleConfig.from_yaml(args.config)
    print(f"Config name: {config.name}")

    # Use feature_order if specified, otherwise fall back to gw_features
    feature_names = getattr(config, 'feature_order', config.gw_features)
    output_dir = Path(args.output_dir) if args.output_dir else Path('GW_challenge/plots')
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load RAW data
    print("\n" + "=" * 80)
    print("LOADING RAW DATA")
    print("=" * 80 + "\n")

    raw_datasets = load_raw_data(config, max_samples=args.max_samples)

    if not raw_datasets:
        print("\n⚠ No data found! Check data paths in config.")
        return

    # Step 1: Transform to track format (no preprocessing)
    print("\n" + "=" * 80)
    print("STEP 1: EXTRACTING FEATURES (No Preprocessing)")
    print("=" * 80)

    extracted_data = {}
    feature_order = getattr(config, 'feature_order', None)
    for name, raw_data in raw_datasets.items():
        print(f"\n  Processing {name}...")
        tracks, masks = transform_gw_batch(
            raw_data,
            n_segments=config.n_segments,
            segment_length=config.segment_length,
            sampling_rate=config.sampling_rate,
            feature_order=feature_order
        )
        extracted_data[name] = {'tracks': tracks, 'masks': masks}
        print(f"    → Shape: {tracks.shape}")

    # Figure 1: Extracted Features
    print("\n" + "=" * 80)
    print("FIGURE 1: EXTRACTED FEATURES")
    print("=" * 80)

    extracted_features_dict = {
        name: extract_features_from_tracks(data['tracks'], data['masks'], feature_names)
        for name, data in extracted_data.items()
    }

    subtitle = " | ".join(f"{name}: {len(raw_datasets[name]):,} events" for name in extracted_data)
    plot_feature_distributions(
        extracted_features_dict, feature_names,
        title='GW Features - Extracted (Original)',
        subtitle=subtitle,
        save_path=output_dir / 'extracted_features.png'
    )

    # Step 2: Apply preprocessing
    print("\n" + "=" * 80)
    print("STEP 2: APPLYING PREPROCESSING")
    print("=" * 80)

    preproc_config = getattr(config, 'gw_preprocessing', None)
    if preproc_config:
        print("\nPreprocessing config:")
        for feat_name, feat_config in preproc_config.items():
            method = feat_config.get('method', 'none')
            params = {k: v for k, v in feat_config.items() if k != 'method'}
            print(f"  {feat_name}: {method} {params if params else ''}")

        preprocessed_data = {}
        for name, data in extracted_data.items():
            print(f"\n  Preprocessing {name}...")
            tracks = apply_preprocessing(data['tracks'].copy(), preproc_config, feature_names)
            preprocessed_data[name] = {'tracks': tracks, 'masks': data['masks']}
    else:
        print("\n⚠ No preprocessing config (gw_preprocessing) - Figure 2 = Figure 1")
        preprocessed_data = extracted_data

    # Figure 2: Preprocessed Features
    print("\n" + "=" * 80)
    print("FIGURE 2: PREPROCESSED FEATURES")
    print("=" * 80)

    preprocessed_features_dict = {
        name: extract_features_from_tracks(data['tracks'], data['masks'], feature_names)
        for name, data in preprocessed_data.items()
    }

    preproc_methods = []
    if preproc_config:
        for feat in feature_names:
            if feat in preproc_config and preproc_config[feat].get('method', 'none') != 'none':
                preproc_methods.append(f"{feat}:{preproc_config[feat]['method']}")

    subtitle2 = subtitle + (f"\nPreprocessing: {', '.join(preproc_methods)}" if preproc_methods
                            else "\n(No preprocessing)")
    plot_feature_distributions(
        preprocessed_features_dict, feature_names,
        title='GW Features - Preprocessed (Model Input)',
        subtitle=subtitle2,
        save_path=output_dir / 'preprocessed_features.png'
    )

    # Summary
    print("\n" + "=" * 80)
    print("VISUALIZATION COMPLETED")
    print("=" * 80)
    print(f"\nOutput: {output_dir}")
    print(f"  1. extracted_features.png - Original features")
    print(f"  2. preprocessed_features.png - Preprocessed features")
    print("\n✓ All done!")


if __name__ == '__main__':
    main()
