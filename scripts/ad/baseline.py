#!/usr/bin/env python3
"""
Anomaly Detection Baseline — Reconstruction MSE Scoring

Loads a pretrained autoencoder, runs inference on QCD background and BSM signals,
computes per-event reconstruction MSE, saves scores, and generates evaluation plots.

All data paths, analysis parameters (luminosity, FPR cut, split, bins) are fixed
constants defined at the top of this file.

Usage:
    # Default: specify only the model file, use default QCD + 8 BSM signals
    python scripts/ad/baseline.py \\
        --model pretrained_backbones/3.3M_unsym_backbone/training/best_model.keras

    # Custom model, custom signals
    python scripts/ad/baseline.py \\
        --model runs/foundation_model/training/best_model.keras \\
        --signals "Leptoquark:/path/to/signal_leptoquark,Z'(tt):/path/to/signal_zprime_tt"

    # Re-run only the plots from existing scores (no inference):
    python scripts/ad/plot_ad.py --scores-dir results/ad/my_run
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from src.utils.config import Config
from scripts.ad.plot_ad import (
    save_scores, run_all_plots, load_dataset,
    DEFAULT_BACKGROUND, DEFAULT_SIGNALS,
)


# ==============================================================================
# FIXED ANALYSIS PARAMETERS
# Change these to adjust the physics analysis — NOT exposed as CLI arguments.
# ==============================================================================

SPLIT       = "test"     # Always evaluate on test split (w_ss is only valid here)
BATCH_SIZE  = 1024       # Inference batch size (larger = faster, uses more GPU memory)
OUTPUT_BASE = "results/ad"

# DSIDs to exclude from QCD background evaluation (set to [] to use all events).
# NOTE: excluding DSIDs changes the QCD MSE distribution and therefore the AD
# threshold — use only for sensitivity studies and document clearly in analysis.
# EXCLUDE_BG_DSIDS = [364700,364701]
EXCLUDE_BG_DSIDS = [364700,364701,364702,364703]


# ==============================================================================
# MODEL LOADING
# ==============================================================================

def load_autoencoder(model_file: Path):
    """
    Build and load a pretrained Autoencoder from a .keras file.

    Expects config.yaml two levels up from the model file:
      model_file : .../run_dir/training/best_model.keras
      config     : .../run_dir/config.yaml
    """
    import tensorflow as tf
    from src.models.autoencoder import Autoencoder

    model_file  = Path(model_file)
    config_path = model_file.parent.parent / "config.yaml"

    if not model_file.exists():
        raise FileNotFoundError(f"Model file not found: {model_file}")
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")

    config     = Config.from_yaml(str(config_path))
    n_features = len(config.track_features)

    model = Autoencoder(config=config, input_dim=config.max_tracks * n_features)
    dummy_tracks = tf.zeros([1, config.max_tracks, n_features])
    dummy_masks  = tf.ones([1, config.max_tracks], dtype=tf.bool)
    model((dummy_tracks, dummy_masks), training=False)
    model.load_weights(str(model_file))

    print(f"  Loaded: {model_file}")
    print(f"  Config: max_tracks={config.max_tracks}, features={config.track_features}")
    return model, config


# ==============================================================================
# MSE COMPUTATION
# ==============================================================================

def compute_per_event_mse(model, tracks: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """
    Per-event reconstruction MSE, averaged over non-padded (track, feature) pairs.
    Returns (N,) float32.
    """
    import tensorflow as tf

    n_features = tracks.shape[2]
    all_mse    = []

    for start in range(0, len(tracks), BATCH_SIZE):
        t = tf.constant(tracks[start:start + BATCH_SIZE], dtype=tf.float32)
        m = tf.constant(masks[start:start + BATCH_SIZE],  dtype=tf.bool)

        recon   = model((t, m), training=False)["reconstruction"]
        mask_3d = tf.cast(m[:, :, None], tf.float32)
        masked  = tf.square(t - recon) * mask_3d
        n_valid = tf.reduce_sum(mask_3d, axis=1) * n_features
        mse_evt = tf.reduce_sum(masked, axis=[1, 2]) / (tf.squeeze(n_valid, 1) + 1e-8)
        all_mse.append(mse_evt.numpy())

    return np.concatenate(all_mse)


# ==============================================================================
# MAIN
# ==============================================================================

def parse_signals(signals_str: str) -> list:
    """Parse 'Name1:path1,Name2:path2' → list of (name, path)."""
    result = []
    for token in signals_str.split(","):
        token = token.strip()
        if ":" not in token:
            raise ValueError(f"Signal format must be 'Name:path', got: '{token}'")
        name, path = token.split(":", 1)
        result.append((name.strip(), path.strip()))
    return result


def main():
    parser = argparse.ArgumentParser(
        description="AD baseline: autoencoder reconstruction MSE → evaluation plots",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--model", type=str, required=True,
        help="Path to trained .keras model file "
             "(e.g., pretrained_backbones/3.3M_unsym_backbone/training/best_model.keras). "
             "config.yaml is expected two directories up from the model file.",
    )
    parser.add_argument(
        "--background", type=str, default=DEFAULT_BACKGROUND,
        help=f"QCD background data directory (default: {DEFAULT_BACKGROUND})",
    )
    parser.add_argument(
        "--signals", type=str, default=None,
        help="Comma-separated 'Name:path' pairs. "
             "Default: 8 BSM signals under _AD_DATA_ROOT",
    )
    parser.add_argument(
        "--output-name", type=str, default=None,
        help="Output subdirectory under results/ad/ (default: run directory name)",
    )
    args = parser.parse_args()

    model_file = Path(args.model)
    # Run directory is two levels up: .../run_dir/training/best_model.keras
    run_dir    = model_file.parent.parent
    output_dir = Path(OUTPUT_BASE) / (args.output_name or run_dir.name)
    output_dir.mkdir(parents=True, exist_ok=True)

    signals          = parse_signals(args.signals) if args.signals else DEFAULT_SIGNALS
    exclude_bg_dsids = EXCLUDE_BG_DSIDS or None

    print("=" * 70)
    print("AD Baseline — Reconstruction MSE Scoring")
    print("=" * 70)
    print(f"  Model    : {model_file}")
    print(f"  BG (QCD) : {args.background}")
    print(f"  Signals  : {[n for n, _ in signals]}")
    print(f"  Split    : {SPLIT} (full split, physics-correct weights)")
    print(f"  Output   : {output_dir}")
    if exclude_bg_dsids:
        print(f"  Excl. DSIDs (QCD): {exclude_bg_dsids}  ⚠ changes QCD composition & AD threshold")
    print("=" * 70)

    # [1] Load model
    print("\n[1/4] Loading pretrained autoencoder...")
    model, config = load_autoencoder(model_file)

    # [2] Load data
    print(f"\n[2/4] Loading {SPLIT} data...")

    print(f"  Background: {args.background}")
    bg_tracks, bg_masks, bg_weights, bg_dsid_counts = load_dataset(
        args.background, split=SPLIT, exclude_dsids=exclude_bg_dsids
    )
    w_tag = (f"w_ss OK (sum={bg_weights.sum():.4e})"
             if bg_weights is not None else "NO w_ss — S/√B unavailable")
    print(f"    {len(bg_tracks):,} events, {bg_masks.mean():.2%} valid tracks  [{w_tag}]")
    for dsid, n in bg_dsid_counts.items():
        print(f"    DSID {dsid}: {n:,} events")

    signal_data: dict    = {}
    signal_weights: dict = {}
    for name, path in signals:
        print(f"  Signal [{name}]: {path}")
        try:
            t, m, w, dsid_counts = load_dataset(path, split=SPLIT)
            signal_data[name]    = (t, m)
            signal_weights[name] = w
            w_tag = (f"w_ss OK (sum={w.sum():.4e})" if w is not None
                     else "no w_ss — S/√B unavailable")
            print(f"    {len(t):,} events, {m.mean():.2%} valid tracks  [{w_tag}]")
            for dsid, n in dsid_counts.items():
                print(f"    DSID {dsid}: {n:,} events")
        except FileNotFoundError as e:
            print(f"    WARNING: {e} — skipping")

    if not signal_data:
        print("ERROR: No signal datasets loaded.")
        sys.exit(1)

    # [3] Compute MSE
    print("\n[3/4] Computing reconstruction MSE...")
    print("  Background (QCD)...")
    bg_mse = compute_per_event_mse(model, bg_tracks, bg_masks)
    print(f"    mean={bg_mse.mean():.5f}  median={np.median(bg_mse):.5f}  std={bg_mse.std():.5f}")

    signal_mse: dict = {}
    for name, (t, m) in signal_data.items():
        print(f"  Signal [{name}]...")
        mse = compute_per_event_mse(model, t, m)
        signal_mse[name] = mse
        print(f"    mean={mse.mean():.5f}  median={np.median(mse):.5f}  std={mse.std():.5f}")

    # Kinematic summaries for the diagnostics plot
    pt_idx     = config.track_features.index("pt") if "pt" in config.track_features else 1
    bg_mult    = bg_masks.sum(axis=1)
    bg_lead_pt = bg_tracks[:, 0, pt_idx]
    sig_mult    = {n: m.sum(axis=1)    for n, (_, m) in signal_data.items()}
    sig_lead_pt = {n: t[:, 0, pt_idx]  for n, (t, _) in signal_data.items()}

    # [4] Save scores + generate all plots
    print(f"\n[4/4] Saving scores and generating plots...")
    save_scores(
        output_dir,
        bg_mse=bg_mse,          signal_mse=signal_mse,
        bg_weights=bg_weights,  signal_weights=signal_weights,
        bg_mult=bg_mult,        bg_lead_pt=bg_lead_pt,
        signal_mult=sig_mult,   signal_lead_pt=sig_lead_pt,
        feature_names=config.track_features,
        split=SPLIT,
        score_type="reconstruction_mse",
        model_dir=str(model_file),
    )
    run_all_plots(scores_dir=output_dir, output_dir=output_dir / "plots")

    print(f"\nAll outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
