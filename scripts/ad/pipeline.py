#!/usr/bin/env python3
"""
Full AD Pipeline — Five anomaly detection methods on shared data.

Methods:
  1. UMAP-Blind:  Encoder -> latent -> UMAP (bg only) -> KDE density
  2. UMAP-Joint:  Encoder -> latent -> UMAP (bg+sig)  -> KDE density
  3. Latent-kNN:  Encoder -> latent -> k-NN distance (128D, no reduction)
  4. Raw-kNN:     Flattened raw track features -> k-NN distance (no encoder)
  5. Latent-AE:   Encoder -> latent -> small AE (bg-only) -> latent MSE
  6. Full-AE:     Full autoencoder -> input-space reconstruction MSE

Data split (all methods share the same eval data):
  - Background TRAIN -> UMAP fitting, Latent-AE training, kNN fitting
  - Background TEST  -> evaluation (all methods)
  - Signal TEST      -> evaluation (all methods)

Caching:
  - Latent embeddings cached in {output}/cache/ (auto-detected on re-run)
  - Completed methods (scores.npz exists) are skipped and scores reused
  - Use --force to ignore cache and re-run everything

Usage:
    python scripts/ad/pipeline.py --model pretrained_backbones/3.3M_unsym_backbone/training/best_model.keras --output-name exp_v1

    python scripts/ad/pipeline.py --model pretrained_backbones/3.3M_unsym_backbone/training/best_model.keras \\
        --methods umap_joint,latent_knn --output-name experiment_v1

    # Re-run specific methods with force (ignore their cache)
    python scripts/ad/pipeline.py --model ... --output-name exp_v1 --methods latent_knn --force
"""

import os, sys
if "OPENBLAS_NUM_THREADS" not in os.environ:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.execv(sys.executable, [sys.executable] + sys.argv)

import argparse
import json
import sys
from pathlib import Path

import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from scripts.ad.plot_ad import (
    save_scores, run_all_plots, load_dataset, compute_roc_metrics,
    DEFAULT_SIGNALS, SIGNAL_COLORS, BG_COLOR, FPR_TARGETS,
)
from scripts.ad.baseline import load_autoencoder, compute_per_event_mse


# ==============================================================================
# FIXED ANALYSIS PARAMETERS — edit here, not via CLI
# ==============================================================================

BACKGROUND       = "processed_data/background"
SIGNALS          = DEFAULT_SIGNALS         # 8 BSM signals (plot_ad.py)
TRAIN_SPLIT      = "train"                 # UMAP fitting + latent-AE training
EVAL_SPLIT       = "test"                  # evaluation (all methods)
EXCLUDE_BG_DSIDS = []                      # DSIDs to exclude from background
OUTPUT_BASE      = "results/ad"
BATCH_SIZE       = 1024
SEED             = 42

# --- UMAP-AD ----------------------------------------------------------------
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST    = 0.02
UMAP_METRIC      = "euclidean"
UMAP_N_TRAIN     = 50000                   # subsample bg train for UMAP (None=all)

# --- Latent-AE ---------------------------------------------------------------
LAE_HIDDEN       = [64, 32]                # encoder half; decoder mirrors automatically
LAE_EPOCHS       = 200
LAE_BATCH        = 512
LAE_LR           = 1e-3
LAE_PATIENCE     = 20
LAE_LR_SCHEDULER = "constant"    # "constant" or "reduce_on_plateau"
LAE_LR_FACTOR    = 0.5                     # ReduceLROnPlateau factor
LAE_LR_PATIENCE  = 10                     # ReduceLROnPlateau patience
LAE_LR_MIN       = 1e-6                   # minimum learning rate
LAE_VAL_FRAC     = 0.1

# --- Latent-kNN --------------------------------------------------------------
KNN_K            = 15                      # number of neighbors
KNN_N_TRAIN      = 50000                   # subsample bg train (None=all)


# ==============================================================================
# SHARED UTILITIES
# ==============================================================================

def encode_dataset(encoder, tracks, batch_size=2048):
    """Encoder forward pass -> (N, latent_dim) embeddings."""
    parts = []
    for i in range(0, len(tracks), batch_size):
        batch = tracks[i:i + batch_size]
        parts.append(encoder(batch.reshape(len(batch), -1), training=False).numpy())
    return np.concatenate(parts)


def save_latent_cache(cache_dir, model_path, bg_path,
                      lat_bg_train, lat_bg_test, lat_sigs, lat_sigs_train):
    """Save latent embeddings to cache for reuse."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    arrays = {"bg_train": lat_bg_train, "bg_test": lat_bg_test}
    sig_names_test = list(lat_sigs.keys())
    for i, (_, z) in enumerate(lat_sigs.items()):
        arrays[f"sig_test_{i}"] = z
    sig_names_train = list(lat_sigs_train.keys())
    for i, (_, z) in enumerate(lat_sigs_train.items()):
        arrays[f"sig_train_{i}"] = z
    np.savez(cache_dir / "latent.npz", **arrays)

    meta = {"model": str(model_path), "background": str(bg_path),
            "sig_names_test": sig_names_test, "sig_names_train": sig_names_train}
    with open(cache_dir / "meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  Cached latent embeddings -> {cache_dir}")


def load_latent_cache(cache_dir, model_path, bg_path):
    """Load cached latent embeddings. Returns None if cache invalid."""
    cache_dir = Path(cache_dir)
    npz_path = cache_dir / "latent.npz"
    meta_path = cache_dir / "meta.json"
    if not npz_path.exists() or not meta_path.exists():
        return None

    with open(meta_path) as f:
        meta = json.load(f)
    if meta.get("model") != str(model_path) or meta.get("background") != str(bg_path):
        print("  Cache stale (model/background changed) — re-encoding")
        return None

    print("  Loading cached latent embeddings...")
    cache = np.load(npz_path)
    lat_bg_train = cache["bg_train"]
    lat_bg_test = cache["bg_test"]
    lat_sigs = {name: cache[f"sig_test_{i}"]
                for i, name in enumerate(meta["sig_names_test"])}
    lat_sigs_train = {name: cache[f"sig_train_{i}"]
                      for i, name in enumerate(meta["sig_names_train"])}
    print(f"  Loaded: bg_train={len(lat_bg_train):,}, bg_test={len(lat_bg_test):,}, "
          f"signals={len(lat_sigs)}, latent_dim={lat_bg_train.shape[1]}")
    return lat_bg_train, lat_bg_test, lat_sigs, lat_sigs_train


def _load_method_scores(method_dir):
    """Load bg/signal scores from an existing method run."""
    from scripts.ad.plot_ad import load_scores as _load
    scores, meta = _load(method_dir)
    bg = scores["bg_mse"]
    sigs = {name: scores[f"sig_{key}_mse"]
            for name, key in zip(meta["signal_names"], meta["signal_keys"])}
    return bg, sigs


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _save_fig(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  Saved: {path}")


# ==============================================================================
# METHOD 1 — UMAP-AD  (density-based anomaly scoring in UMAP space)
# ==============================================================================

def _fit_umap_and_score(fit_data, umap_bg_ref, latent_bg_test, latent_signals,
                        output_dir, label):
    """
    Shared UMAP-AD core: fit UMAP on fit_data, fit KDE on umap_bg_ref, score eval data.

    Args:
        fit_data:        latent array to fit UMAP on
        umap_bg_ref:     indices into fit_data that are background (for KDE fitting),
                         or None to use all of fit_data as bg reference
        latent_bg_test:  bg test latent (eval)
        latent_signals:  {name: latent} signal test (eval)
        output_dir:      output directory
        label:           display label for prints
    Returns:
        bg_scores, sig_scores
    """
    import umap as umap_lib
    from sklearn.neighbors import KernelDensity

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"  Fitting UMAP on {len(fit_data):,} events "
          f"(n_neighbors={UMAP_N_NEIGHBORS}, min_dist={UMAP_MIN_DIST})...")
    reducer = umap_lib.UMAP(
        n_components=2, n_neighbors=UMAP_N_NEIGHBORS, min_dist=UMAP_MIN_DIST,
        metric=UMAP_METRIC, random_state=SEED, verbose=False,
    )
    umap_fit = reducer.fit_transform(fit_data)

    # Background reference embeddings for KDE
    if umap_bg_ref is not None:
        umap_bg_for_kde = umap_fit[umap_bg_ref]
    else:
        umap_bg_for_kde = umap_fit
    print(f"  KDE reference: {len(umap_bg_for_kde):,} bg embeddings")

    # Transform eval data
    print(f"  Transforming bg test ({len(latent_bg_test):,} events)...")
    umap_bg = reducer.transform(latent_bg_test)
    umap_sigs = {}
    for n, z in latent_signals.items():
        print(f"  Transforming {n} ({len(z):,} events)...")
        umap_sigs[n] = reducer.transform(z)

    # KDE scoring
    from scipy.stats import gaussian_kde as _scipy_kde
    bw = _scipy_kde(umap_bg_for_kde.T).scotts_factor()
    print(f"  Fitting KDE (bandwidth={bw:.4f})...")
    kde = KernelDensity(kernel="gaussian", bandwidth=bw, algorithm="kd_tree")
    kde.fit(umap_bg_for_kde)

    bg_scores = -kde.score_samples(umap_bg).astype(np.float32)
    print(f"  Scoring bg test ({len(umap_bg):,})... done")
    sig_scores = {}
    for n, u in umap_sigs.items():
        sig_scores[n] = -kde.score_samples(u).astype(np.float32)
        print(f"  Scoring {n} ({len(u):,})... done")

    # UMAP scatter
    _plot_umap(umap_bg, umap_sigs, output_dir / "umap_scatter.png",
               title=f"UMAP — {label}")

    # Save & evaluate
    save_scores(output_dir, bg_mse=bg_scores, signal_mse=sig_scores,
                score_type="umap_neg_log_density", model_dir=label)
    run_all_plots(scores_dir=output_dir, output_dir=output_dir / "plots")

    return bg_scores, sig_scores


def run_umap_blind(latent_bg_train, latent_bg_test, latent_signals, output_dir):
    """UMAP-Blind: fit on bg train only (true blind AD)."""
    rng = np.random.RandomState(SEED)
    train_data = latent_bg_train
    if UMAP_N_TRAIN and len(train_data) > UMAP_N_TRAIN:
        idx = rng.choice(len(train_data), UMAP_N_TRAIN, replace=False)
        train_data = train_data[idx]
        print(f"  Subsampled bg train: {len(latent_bg_train):,} -> {UMAP_N_TRAIN:,}")

    return _fit_umap_and_score(
        fit_data=train_data, umap_bg_ref=None,
        latent_bg_test=latent_bg_test, latent_signals=latent_signals,
        output_dir=output_dir, label="UMAP-Blind (bg only)")


def run_umap_joint(latent_bg_train, latent_sigs_train, latent_bg_test,
                   latent_signals, output_dir, n_per_class=None):
    """
    UMAP-Joint: fit on bg train + signal train (signal characterization).
    KDE still fit on bg embeddings only.
    """
    rng = np.random.RandomState(SEED)

    # Equal sampling: use n_per_class events from each dataset
    if n_per_class is None:
        n_per_class = UMAP_N_TRAIN or len(latent_bg_train)

    # Sample background
    n_bg = min(n_per_class, len(latent_bg_train))
    bg_idx = rng.choice(len(latent_bg_train), n_bg, replace=False)
    parts = [latent_bg_train[bg_idx]]
    bg_mask = np.ones(n_bg, dtype=bool)  # track which indices are bg

    # Sample each signal
    for name, z in latent_sigs_train.items():
        n_s = min(n_per_class, len(z))
        idx = rng.choice(len(z), n_s, replace=False)
        parts.append(z[idx])
        bg_mask = np.concatenate([bg_mask, np.zeros(n_s, dtype=bool)])
        print(f"  Joint fit: {name} — {n_s:,} train events")

    fit_data = np.concatenate(parts)
    bg_ref_idx = np.where(bg_mask)[0]
    print(f"  Joint fit total: {len(fit_data):,} events "
          f"(bg={len(bg_ref_idx):,}, signals={len(fit_data)-len(bg_ref_idx):,})")

    return _fit_umap_and_score(
        fit_data=fit_data, umap_bg_ref=bg_ref_idx,
        latent_bg_test=latent_bg_test, latent_signals=latent_signals,
        output_dir=output_dir, label="UMAP-Joint (bg+sig)")


def _plot_umap(umap_bg, umap_sigs, path, title="UMAP Latent Space"):
    """UMAP scatter: background + all signals."""
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(10, 8))

    ax.scatter(umap_bg[:, 0], umap_bg[:, 1], c=BG_COLOR, s=3, alpha=0.15,
               label=f"Background ({len(umap_bg):,})", edgecolors="none", rasterized=True)
    for i, (name, u) in enumerate(umap_sigs.items()):
        c = SIGNAL_COLORS[i % len(SIGNAL_COLORS)]
        ax.scatter(u[:, 0], u[:, 1], c=c, s=6, alpha=0.5,
                   label=f"{name} ({len(u):,})", edgecolors="none", rasterized=True)

    ax.set_xlabel("UMAP 1", fontsize=12)
    ax.set_ylabel("UMAP 2", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=8, markerscale=3, framealpha=0.85, loc="best")
    plt.tight_layout()
    _save_fig(fig, path)


# ==============================================================================
# METHOD — kNN  (k-NN distance in feature space; latent or raw flattened tracks)
# ==============================================================================

def _flatten_tracks(tracks):
    """(N, T, F) -> (N, T*F) float32 view."""
    return tracks.reshape(len(tracks), -1).astype(np.float32, copy=False)


def _run_knn(bg_train, bg_test, signals, output_dir, *, score_type, model_dir, space_label):
    """
    Generic k-NN AD core. Score = mean distance to k nearest bg neighbors.

    Args:
        bg_train, bg_test:  (N, D) float arrays  (background reference + eval)
        signals:            {name: (N, D) array} signal eval
        space_label:        e.g. "128D latent" / "192D raw" — printed only
    """
    from sklearn.neighbors import NearestNeighbors

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.RandomState(SEED)

    train_data = bg_train
    if KNN_N_TRAIN and len(train_data) > KNN_N_TRAIN:
        idx = rng.choice(len(train_data), KNN_N_TRAIN, replace=False)
        train_data = train_data[idx]
        print(f"  Subsampled bg train: {len(bg_train):,} -> {KNN_N_TRAIN:,}")

    print(f"  Fitting {KNN_K}-NN on {len(train_data):,} bg events ({space_label})...")
    nn = NearestNeighbors(n_neighbors=KNN_K, algorithm="auto", metric="euclidean")
    nn.fit(train_data)

    def score(x):
        d, _ = nn.kneighbors(x)
        return d.mean(axis=1).astype(np.float32)

    print(f"  Scoring bg test ({len(bg_test):,})...")
    bg_scores = score(bg_test)
    sig_scores = {}
    for n, z in signals.items():
        print(f"  Scoring {n} ({len(z):,})...")
        sig_scores[n] = score(z)

    save_scores(output_dir, bg_mse=bg_scores, signal_mse=sig_scores,
                score_type=score_type, model_dir=model_dir)
    run_all_plots(scores_dir=output_dir, output_dir=output_dir / "plots")
    return bg_scores, sig_scores


def run_latent_knn(latent_bg_train, latent_bg_test, latent_signals, output_dir):
    """k-NN distance in full latent space (no dim reduction)."""
    return _run_knn(
        latent_bg_train, latent_bg_test, latent_signals, output_dir,
        score_type="latent_knn_distance", model_dir="latent_knn",
        space_label=f"{latent_bg_train.shape[1]}D latent")


def run_raw_knn(bg_train_tracks, bg_test_tracks, signal_tracks, output_dir):
    """k-NN distance directly on flattened raw track features (no encoder)."""
    bg_train = _flatten_tracks(bg_train_tracks)
    bg_test  = _flatten_tracks(bg_test_tracks)
    sigs     = {n: _flatten_tracks(t) for n, (t, _) in signal_tracks.items()}
    return _run_knn(
        bg_train, bg_test, sigs, output_dir,
        score_type="raw_knn_distance", model_dir="raw_knn",
        space_label=f"{bg_train.shape[1]}D raw")


# ==============================================================================
# METHOD — Latent-AE  (latent-space reconstruction anomaly scoring)
# ==============================================================================

def run_latent_ae(latent_bg_train, latent_bg_test, latent_signals, output_dir):
    """
    Train small symmetric AE on bg latent -> score = latent MSE.
    Returns bg_scores, signal_scores.
    """
    import tensorflow as tf

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    input_dim = latent_bg_train.shape[1]

    # Build symmetric AE: input_dim -> hidden -> ... -> mirror -> input_dim
    enc_layers = LAE_HIDDEN
    dec_layers = list(reversed(enc_layers[:-1]))

    inp = tf.keras.Input(shape=(input_dim,))
    x = inp
    for d in enc_layers:
        x = tf.keras.layers.Dense(d, activation="relu")(x)
    for d in dec_layers:
        x = tf.keras.layers.Dense(d, activation="relu")(x)
    out = tf.keras.layers.Dense(input_dim)(x)

    ae = tf.keras.Model(inp, out)
    ae.compile(optimizer=tf.keras.optimizers.Adam(LAE_LR), loss="mse")

    arch = " -> ".join(
        [str(input_dim)] + list(map(str, enc_layers))
        + list(map(str, dec_layers)) + [str(input_dim)]
    )
    print(f"  Architecture: {arch}  ({ae.count_params():,} params)")

    # Train/val split from bg train
    n = len(latent_bg_train)
    n_val = int(n * LAE_VAL_FRAC)
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(n)
    val_data   = latent_bg_train[perm[:n_val]]
    train_data = latent_bg_train[perm[n_val:]]
    print(f"  Train: {len(train_data):,}  Val: {len(val_data):,}")

    cbs = [tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=LAE_PATIENCE, restore_best_weights=True)]
    if LAE_LR_SCHEDULER == "reduce_on_plateau":
        cbs.insert(0, tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=LAE_LR_FACTOR,
            patience=LAE_LR_PATIENCE, min_lr=LAE_LR_MIN, verbose=0))
        print(f"  LR scheduler: reduce_on_plateau (factor={LAE_LR_FACTOR}, "
              f"patience={LAE_LR_PATIENCE}, min={LAE_LR_MIN})")
    else:
        print(f"  LR scheduler: constant ({LAE_LR})")

    history = ae.fit(
        train_data, train_data, validation_data=(val_data, val_data),
        epochs=LAE_EPOCHS, batch_size=LAE_BATCH, verbose=0, callbacks=cbs,
    )
    n_ep = len(history.history["loss"])
    best_val = min(history.history["val_loss"])
    print(f"  Trained {n_ep} epochs, best val_loss={best_val:.6f}")

    # Loss curves
    _plot_latent_ae_loss(history.history, output_dir / "loss_curves.png")

    # Compute latent MSE scores
    def latent_mse(data):
        recon = ae.predict(data, batch_size=LAE_BATCH, verbose=0)
        return np.mean((data - recon) ** 2, axis=1).astype(np.float32)

    bg_scores  = latent_mse(latent_bg_test)
    sig_scores = {n: latent_mse(z) for n, z in latent_signals.items()}

    # Standard evaluation pipeline
    save_scores(output_dir, bg_mse=bg_scores, signal_mse=sig_scores,
                score_type="latent_ae_mse", model_dir="latent_ae")
    run_all_plots(scores_dir=output_dir, output_dir=output_dir / "plots")

    return bg_scores, sig_scores


def _plot_latent_ae_loss(hist, path):
    """Latent-AE training/validation loss + learning rate curves."""
    plt = _mpl()
    has_lr = "lr" in hist

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(hist["loss"], label="Train", lw=1.5)
    ax1.plot(hist["val_loss"], label="Val", lw=1.5)
    best_ep = int(np.argmin(hist["val_loss"]))
    ax1.axvline(best_ep, color="red", ls="--", alpha=0.5, lw=1)
    ax1.scatter(best_ep, hist["val_loss"][best_ep], color="red", s=50, zorder=5,
                label=f"Best (epoch {best_ep}, loss={hist['val_loss'][best_ep]:.6f})")
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("MSE Loss", fontsize=12)
    ax1.set_yscale("log")
    ax1.set_title("Latent-AE Training Loss", fontsize=13, fontweight="bold")

    if has_lr:
        ax2 = ax1.twinx()
        ax2.plot(hist["lr"], color="gray", ls=":", lw=1, alpha=0.7, label="LR")
        ax2.set_ylabel("Learning Rate", fontsize=10, color="gray")
        ax2.set_yscale("log")
        ax2.tick_params(axis="y", labelcolor="gray")
        # Combine legends
        h1, l1 = ax1.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1 + h2, l1 + l2, fontsize=9, loc="best")
    else:
        ax1.legend(fontsize=10)

    plt.tight_layout()
    _save_fig(fig, path)


# ==============================================================================
# METHOD 3 — Full-AE  (input-space reconstruction, reuses baseline.py)
# ==============================================================================

def run_full_ae(model, bg_tracks, bg_masks, signal_data, output_dir):
    """Full autoencoder reconstruction MSE. Returns bg_scores, signal_scores."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("  Computing reconstruction MSE (background)...")
    bg_scores = compute_per_event_mse(model, bg_tracks, bg_masks)
    print(f"    mean={bg_scores.mean():.5f}  std={bg_scores.std():.5f}")

    sig_scores = {}
    for name, (t, m) in signal_data.items():
        print(f"  Computing reconstruction MSE ({name})...")
        sig_scores[name] = compute_per_event_mse(model, t, m)

    # Standard evaluation pipeline
    save_scores(output_dir, bg_mse=bg_scores, signal_mse=sig_scores,
                score_type="reconstruction_mse", model_dir="full_ae")
    run_all_plots(scores_dir=output_dir, output_dir=output_dir / "plots")

    return bg_scores, sig_scores


# ==============================================================================
# COMPARISON — per-signal ROC with all methods overlaid
# ==============================================================================

METHOD_COLORS = {
    "UMAP-Blind": "#e41a1c", "UMAP-Joint": "#ff7f00",
    "Latent-kNN": "#984ea3", "Raw-kNN": "#a65628",
    "Latent-AE": "#377eb8", "Full-AE": "#4daf4a",
}

# Publication-style rcParams (mirrors scripts/fraction_scan final_plots aesthetic)
_FINAL_RC = {
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Liberation Serif", "Times New Roman",
                   "STIX", "serif"],
    "mathtext.fontset": "dejavuserif",
    "font.size": 18,
    "axes.titlesize": 22,
    "axes.labelsize": 22,
    "axes.labelweight": "bold",
    "axes.linewidth": 1.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 18,
    "ytick.labelsize": 18,
    "xtick.major.size": 7,
    "ytick.major.size": 7,
    "xtick.major.width": 1.4,
    "ytick.major.width": 1.4,
    "xtick.minor.size": 4,
    "ytick.minor.size": 4,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": False,
    "ytick.right": False,
    "legend.fontsize": 13,
    "legend.frameon": True,
    "legend.framealpha": 0.75,
    "legend.edgecolor": "none",
    "legend.facecolor": "white",
    "lines.linewidth": 2.8,
    "figure.dpi": 110,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
}


def plot_roc_comparison(all_roc, output_dir):
    """One figure per signal, each showing ROC curves from all methods."""
    plt = _mpl()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    method_names = list(all_roc.keys())
    signal_names = list(next(iter(all_roc.values())).keys())

    for sig in signal_names:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        for method in method_names:
            if sig not in all_roc[method]:
                continue
            m = all_roc[method][sig]
            color = METHOD_COLORS.get(method, "gray")
            tpr1 = m["tpr_at_fpr"].get(0.01, float("nan"))
            label = f"{method}  AUC={m['auc']:.4f}  \u03b5@1%={tpr1:.3f}"
            for ax in axes:
                ax.plot(m["fpr"], m["tpr"], color=color, lw=2, label=label)

        # Linear panel
        axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
        axes[0].set(xlabel="FPR (Background)", ylabel="TPR (Signal)",
                    title="Linear FPR", xlim=(0, 1), ylim=(0, 1))
        axes[0].legend(fontsize=9, loc="lower right", framealpha=0.85)

        # Log panel
        axes[1].set_xscale("log")
        axes[1].set(xlim=(1e-4, 1), ylim=(0, 1),
                    xlabel="FPR (log scale)", ylabel="TPR (Signal)", title="Log FPR")
        for f in FPR_TARGETS:
            axes[1].axvline(f, color="k", lw=0.8, ls=":", alpha=0.5)
        axes[1].legend(fontsize=9, loc="lower right", framealpha=0.85)

        fig.suptitle(f"ROC Comparison \u2014 {sig} vs Background",
                     fontsize=14, fontweight="bold")
        fig.tight_layout()

        key = _sanitize(sig)
        _save_fig(fig, output_dir / f"roc_{key}.png")


def _sanitize(name):
    """Signal name -> safe filename."""
    for ch in " ()',/\"":
        name = name.replace(ch, "_")
    return name.strip("_")


def plot_roc_comparison_v2(all_roc, output_dir):
    """Per-signal enhancement curves in HEP publication style (comparison_v2).

    Mirrors the scripts/fraction_scan final_plots aesthetic (serif fonts, large
    bold labels, in-pointing ticks, no top/right spines, dpi=300).

    Axes differ from `plot_roc_comparison`:
      x = TPR (signal efficiency, epsilon_S)
      y = TPR / FPR (background-rejection enhancement)
    One linear-y figure per signal. The UMAP-Blind and Full-AE methods are
    excluded from every figure.
    """
    plt = _mpl()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _exclude = {"UMAP-Blind", "Full-AE"}
    method_names = [m for m in all_roc.keys() if m not in _exclude]
    if not method_names:
        print("  [comparison_v2] no methods to plot after exclusions")
        return
    signal_names = list(next(iter(all_roc.values())).keys())

    with plt.rc_context(_FINAL_RC):
        for sig in signal_names:
            fig, ax = plt.subplots(figsize=(11, 8))

            for method in method_names:
                if sig not in all_roc[method]:
                    continue
                m = all_roc[method][sig]
                color = METHOD_COLORS.get(method, "gray")
                fpr = np.asarray(m["fpr"], dtype=float)
                tpr = np.asarray(m["tpr"], dtype=float)
                keep = (fpr > 0) & (tpr > 0)          # guard 0/0
                x = tpr[keep]
                enh = tpr[keep] / fpr[keep]           # TPR / FPR
                tpr1 = m["tpr_at_fpr"].get(0.01, float("nan"))
                label = f"{method}  AUC={m['auc']:.3f}  ε@1%={tpr1:.3f}"
                ax.plot(x, enh, color=color, lw=2.4, label=label, zorder=3)

            # Random classifier reference: TPR/FPR = 1
            ax.axhline(1.0, color="k", ls="--", lw=1.4, alpha=0.5, zorder=1)
            ax.set_xlim(0, 1)
            ax.set_xlabel(r"TPR (Signal efficiency $\epsilon_S$)")
            ax.set_ylabel("TPR / FPR")
            ax.grid(True, which="major", alpha=0.35, linewidth=1.0)
            ax.legend(loc="upper right", handlelength=2.2,
                      borderpad=0.6, labelspacing=0.5, fancybox=True)

            ax.set_title(f"Enhancement (TPR/FPR) — {sig} vs Background",
                         fontsize=22, fontweight="bold", pad=15)
            fig.tight_layout(pad=1.2)

            path = output_dir / f"roc_{_sanitize(sig)}.png"
            fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.25)
            plt.close(fig)
            print(f"  Saved: {path}")


def print_summary_table(all_roc):
    """Print AUC summary across methods and signals."""
    methods = list(all_roc.keys())
    signals = list(next(iter(all_roc.values())).keys())

    col_w = max(12, max(len(m) for m in methods) + 2)
    header = f"  {'Signal':<20}" + "".join(f" {m:>{col_w}}" for m in methods)
    sep_len = len(header) + 2
    print("\n" + "=" * sep_len)
    print("  AUC Summary (unweighted)")
    print("=" * sep_len)
    print(header)
    print("  " + "-" * (sep_len - 2))
    for sig in signals:
        row = f"  {sig:<20}"
        for m in methods:
            auc = all_roc[m].get(sig, {}).get("auc", float("nan"))
            row += f" {auc:>{col_w}.4f}"
        print(row)
    print("=" * sep_len)


# ==============================================================================
# MAIN
# ==============================================================================

def _run_or_load(display, method_dir, force, run_fn):
    """Run a method or load existing scores."""
    scores_path = Path(method_dir) / "scores.npz"
    if not force and scores_path.exists():
        print(f"  Cached — loading scores from {method_dir}")
        return _load_method_scores(method_dir)
    return run_fn()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Path to .keras model")
    parser.add_argument("--background", default=BACKGROUND,
                        help=f"Background data dir (default: {BACKGROUND})")
    parser.add_argument("--output-name", default=None,
                        help="Output subdir under results/ad/ (default: auto)")
    parser.add_argument("--methods",
                        default="umap_blind,umap_joint,latent_knn,raw_knn,latent_ae,full_ae",
                        help="Comma-separated methods (default: all six)")
    parser.add_argument("--force", action="store_true",
                        help="Force re-run specified methods (ignore their cache)")
    args = parser.parse_args()

    model_file = Path(args.model)
    run_dir    = model_file.parent.parent
    out_name   = args.output_name or f"pipeline_{run_dir.name}"
    output_dir = Path(OUTPUT_BASE) / out_name
    methods    = [m.strip() for m in args.methods.split(",")]
    force      = args.force

    print("=" * 70)
    print("AD Full Pipeline")
    print("=" * 70)
    print(f"  Model      : {model_file}")
    print(f"  Background : {args.background}")
    print(f"  Signals    : {[n for n, _ in SIGNALS]}")
    print(f"  Methods    : {methods}")
    print(f"  Train split: {TRAIN_SPLIT}  |  Eval split: {EVAL_SPLIT}")
    print(f"  Output     : {output_dir}")
    if force:
        print(f"  Force      : ON (ignoring cache)")
    print("=" * 70)

    # ── [1] Load model + encoder ──────────────────────────────────────────
    print("\n[1] Loading pretrained model...")
    model, config = load_autoencoder(model_file)

    from src.models.downstream import extract_encoder_from_autoencoder
    from src.utils.config import Config
    pretrained_config = Config.from_yaml(str(run_dir / "config.yaml"))
    encoder = extract_encoder_from_autoencoder(
        str(model_file), pretrained_config, reinitialize_weights=False)
    latent_dim = encoder.output_shape[-1]
    print(f"  Encoder output: {latent_dim}D latent")

    # ── [2] Load raw data ─────────────────────────────────────────────────
    print(f"\n[2] Loading data...")
    need_sig_train = "umap_joint" in methods
    bg_train_t, bg_train_m, _, _ = load_dataset(args.background, split=TRAIN_SPLIT)
    print(f"  BG train : {len(bg_train_t):,} events")
    bg_test_t, bg_test_m, _, _ = load_dataset(
        args.background, split=EVAL_SPLIT, exclude_dsids=EXCLUDE_BG_DSIDS or None)
    print(f"  BG test  : {len(bg_test_t):,} events")

    sig_data, sig_data_train = {}, {}
    for name, path in SIGNALS:
        try:
            t, m, _, _ = load_dataset(path, split=EVAL_SPLIT)
            sig_data[name] = (t, m)
            print(f"  Signal [{name}] test: {len(t):,} events")
            if need_sig_train:
                t2, m2, _, _ = load_dataset(path, split=TRAIN_SPLIT)
                sig_data_train[name] = (t2, m2)
                print(f"  Signal [{name}] train: {len(t2):,} events")
        except FileNotFoundError as e:
            print(f"  Signal [{name}]: SKIPPED ({e})")
    if not sig_data:
        sys.exit("ERROR: No signals loaded.")

    # ── [3] Encode to latent (with cache) ─────────────────────────────────
    print(f"\n[3] Encoding to latent space...")
    cache_dir = output_dir / "cache"
    cached = None if force else load_latent_cache(cache_dir, model_file, args.background)

    if cached is not None:
        lat_bg_train, lat_bg_test, lat_sigs, lat_sigs_train = cached
    else:
        lat_bg_train = encode_dataset(encoder, bg_train_t)
        lat_bg_test  = encode_dataset(encoder, bg_test_t)
        lat_sigs     = {n: encode_dataset(encoder, t) for n, (t, _) in sig_data.items()}
        lat_sigs_train = ({n: encode_dataset(encoder, t)
                           for n, (t, _) in sig_data_train.items()}
                          if need_sig_train else {})
        save_latent_cache(cache_dir, model_file, args.background,
                          lat_bg_train, lat_bg_test, lat_sigs, lat_sigs_train)
    print(f"  Latent dim: {lat_bg_train.shape[1]}")

    # ── [4-8] Run methods (skip if scores.npz exists) ─────────────────────
    all_bg, all_sig = {}, {}

    method_defs = [
        ("umap_blind",  "UMAP-Blind",  lambda: run_umap_blind(
            lat_bg_train, lat_bg_test, lat_sigs, output_dir / "umap_blind")),
        ("umap_joint",  "UMAP-Joint",  lambda: run_umap_joint(
            lat_bg_train, lat_sigs_train, lat_bg_test, lat_sigs,
            output_dir / "umap_joint")),
        ("latent_knn",  "Latent-kNN",  lambda: run_latent_knn(
            lat_bg_train, lat_bg_test, lat_sigs, output_dir / "latent_knn")),
        ("raw_knn",     "Raw-kNN",     lambda: run_raw_knn(
            bg_train_t, bg_test_t, sig_data, output_dir / "raw_knn")),
        ("latent_ae",   "Latent-AE",   lambda: run_latent_ae(
            lat_bg_train, lat_bg_test, lat_sigs, output_dir / "latent_ae")),
        ("full_ae",     "Full-AE",     lambda: run_full_ae(
            model, bg_test_t, bg_test_m, sig_data, output_dir / "full_ae")),
    ]

    for key, display, run_fn in method_defs:
        mdir = output_dir / key
        if key in methods:
            print(f"\n[{display}]")
            bg_s, sig_s = _run_or_load(display, mdir, force, run_fn)
        elif (mdir / "scores.npz").exists():
            # Not requested this run, but cached on disk -> include in comparison
            print(f"\n[{display}] (cached, not in --methods)")
            bg_s, sig_s = _load_method_scores(mdir)
        else:
            continue
        all_bg[display], all_sig[display] = bg_s, sig_s

    # ── Comparison (always regenerated) ───────────────────────────────────
    print(f"\n[Comparison]")
    if len(all_bg) >= 2:
        all_roc = {m: compute_roc_metrics(all_bg[m], all_sig[m]) for m in all_bg}
        plot_roc_comparison(all_roc, output_dir / "comparison")
        plot_roc_comparison_v2(all_roc, output_dir / "comparison_v2")
        print_summary_table(all_roc)
    elif len(all_bg) == 1:
        m = list(all_bg.keys())[0]
        print_summary_table({m: compute_roc_metrics(all_bg[m], all_sig[m])})

    # ── Save run config ───────────────────────────────────────────────────
    output_dir.mkdir(parents=True, exist_ok=True)
    run_cfg = {
        "model": str(model_file), "background": args.background,
        "signals": [[n, p] for n, p in SIGNALS if n in sig_data],
        "methods": methods, "train_split": TRAIN_SPLIT, "eval_split": EVAL_SPLIT,
        "exclude_bg_dsids": EXCLUDE_BG_DSIDS, "seed": SEED, "latent_dim": latent_dim,
        "umap": {"n_neighbors": UMAP_N_NEIGHBORS, "min_dist": UMAP_MIN_DIST,
                 "metric": UMAP_METRIC, "n_train": UMAP_N_TRAIN},
        "latent_knn": {"k": KNN_K, "n_train": KNN_N_TRAIN},
        "latent_ae": {"hidden": LAE_HIDDEN, "epochs": LAE_EPOCHS,
                      "batch_size": LAE_BATCH, "lr": LAE_LR,
                      "patience": LAE_PATIENCE, "val_frac": LAE_VAL_FRAC,
                      "lr_scheduler": LAE_LR_SCHEDULER,
                      "lr_factor": LAE_LR_FACTOR, "lr_patience": LAE_LR_PATIENCE,
                      "lr_min": LAE_LR_MIN},
    }
    with open(output_dir / "run_config.json", "w") as f:
        json.dump(run_cfg, f, indent=2)

    print(f"\nAll outputs -> {output_dir}")


if __name__ == "__main__":
    main()
