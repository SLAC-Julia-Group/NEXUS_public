"""
Shared utilities for GW Challenge project.

Provides:
- SimpleConfig: YAML config loader with attribute access
- apply_preprocessing: Wrapper using outer project's physics.py
- get_feature_statistics / print_feature_statistics: Feature analysis helpers
"""

import numpy as np
from typing import Dict, List
from pathlib import Path
import yaml
import sys
import os

# Add parent directory to import outer project modules
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

# Import preprocessing from outer project (single source of truth)
from src.utils.physics import apply_preprocessing as _apply_single_transform


class SimpleConfig:
    """
    Simple config class for GW data processing.

    Loads YAML and provides attribute-style access to config values.
    Nested dicts are flattened except for 'gw_preprocessing' which is kept as-is.
    """

    def __init__(self, config_dict: Dict):
        self._dict = config_dict
        # Flatten nested dicts for easy access, except preprocessing configs
        for key, value in config_dict.items():
            if isinstance(value, dict):
                if key in ['gw_preprocessing', 'flooding_preprocessing']:
                    # Keep preprocessing configs as nested dict
                    setattr(self, key, value)
                else:
                    # Flatten other nested dicts
                    for subkey, subvalue in value.items():
                        setattr(self, subkey, subvalue)
            else:
                setattr(self, key, value)

    @classmethod
    def from_yaml(cls, yaml_path: str) -> 'SimpleConfig':
        """Load config from YAML file."""
        with open(yaml_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls(config_dict)

    def get(self, key: str, default=None):
        """Dict-like get method."""
        return getattr(self, key, default)


def apply_preprocessing(tracks: np.ndarray,
                        preproc_config: Dict,
                        feature_names: List[str]) -> np.ndarray:
    """
    Apply preprocessing transformations to all features.

    Uses the outer project's apply_preprocessing function from src/utils/physics.py
    as the single source of truth for transformation methods.

    Supported methods: none, scale, log, arcsinh, tanh, linear_tanh, sqrt, standardize, minmax

    Args:
        tracks: (N, n_tracks, n_features) array
        preproc_config: Dict with per-feature preprocessing settings
        feature_names: List of feature names (must match tracks' last dimension)

    Returns:
        preprocessed_tracks: Transformed tracks (same shape as input)
    """
    if preproc_config is None:
        return tracks

    # Make a copy to avoid modifying original
    preprocessed = tracks.copy()

    # Apply transformation to each feature
    for feat_idx, feat_name in enumerate(feature_names):
        if feat_name in preproc_config:
            feat_config = preproc_config[feat_name]
            method = feat_config.get('method', 'none')

            if method != 'none':
                # Extract kwargs (everything except 'method'), convert to float
                # This handles YAML parsing issues with scientific notation (e.g., 1e-3)
                kwargs = {}
                for k, v in feat_config.items():
                    if k != 'method':
                        try:
                            kwargs[k] = float(v)
                        except (TypeError, ValueError):
                            kwargs[k] = v

                # Apply transformation using outer project's function
                preprocessed[..., feat_idx] = _apply_single_transform(
                    preprocessed[..., feat_idx], method, **kwargs
                )

    return preprocessed


def get_feature_statistics(tracks: np.ndarray,
                           feature_names: List[str],
                           percentiles: List[int] = None) -> Dict:
    """
    Compute statistics for each feature to guide preprocessing design.

    Args:
        tracks: (N, n_tracks, n_features) array
        feature_names: List of feature names
        percentiles: Percentiles to compute (default: [1, 5, 25, 50, 75, 95, 99])

    Returns:
        stats: Dict with statistics per feature
    """
    if percentiles is None:
        percentiles = [1, 5, 25, 50, 75, 95, 99]

    n_features = tracks.shape[-1]

    # Flatten to (N*n_tracks, n_features)
    flat_tracks = tracks.reshape(-1, n_features)

    stats = {}
    for i, fname in enumerate(feature_names):
        feature_data = flat_tracks[:, i]

        stats[fname] = {
            'mean': float(np.mean(feature_data)),
            'std': float(np.std(feature_data)),
            'min': float(np.min(feature_data)),
            'max': float(np.max(feature_data)),
            'percentiles': {p: float(np.percentile(feature_data, p)) for p in percentiles}
        }

    return stats


def print_feature_statistics(stats: Dict) -> None:
    """Print feature statistics in readable format."""
    print("\n" + "=" * 80)
    print("FEATURE STATISTICS")
    print("=" * 80)

    for fname, fstats in stats.items():
        print(f"\n{fname}:")
        print(f"  Mean: {fstats['mean']:.6f}")
        print(f"  Std:  {fstats['std']:.6f}")
        print(f"  Min:  {fstats['min']:.6f}")
        print(f"  Max:  {fstats['max']:.6f}")
        print(f"  Percentiles:")
        for p, val in fstats['percentiles'].items():
            print(f"    {p:>2}%: {val:>12.6f}")

    print("\n" + "=" * 80)
