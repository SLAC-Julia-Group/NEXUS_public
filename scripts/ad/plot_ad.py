#!/usr/bin/env python3
"""
AD Evaluation & Plotting — standalone script and importable module.

Reads pre-computed anomaly scores saved by any AD method (baseline.py, VAE,
normalizing flow, etc.) and produces a fixed set of evaluation plots:

  1. kinematic_diagnostics.png  — track multiplicity + leading-track pT
  2. score_histogram.png        — overlay of background and all signals
  3. roc_curves.png             — unweighted (linear FPR + log FPR panels)
  4. roc_curves_weighted.png    — physics-weighted version (if w_ss available)
  5. significance.png           — S/√B at fixed background rejection (if w_ss available)

All analysis parameters (luminosity, FPR cut, bins) are fixed constants at the
top of this file. The evaluation pipeline is identical regardless of which model
produced the scores.

Expected input format (saved by save_scores() or any compatible AD script):
  {scores_dir}/scores.npz   — numeric arrays (see save_scores docstring)
  {scores_dir}/metadata.json

Standalone usage:
    python scripts/ad/plot_ad.py --scores-dir results/ad/my_run

Programmatic usage:
    from scripts.ad.plot_ad import save_scores, run_all_plots
    save_scores(output_dir, bg_mse=..., signal_mse={...}, ...)
    run_all_plots(output_dir)
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional, Union

import numpy as np

# ============================================================================
# STYLE CONSTANTS
# ============================================================================

BG_COLOR = "#888888"
SIGNAL_COLORS = [
    "#e41a1c", "#377eb8", "#4daf4a", "#ff7f00", "#984ea3",
    "#a65628", "#f781bf", "#999999",
]

FPR_TARGETS = [0.001, 0.01, 0.05]  # fixed FPR points reported on ROC curves
LUMI_FB     = 139.0               # Run 2 integrated luminosity [fb⁻¹]
FPR_CUT     = 0.000049             # fraction of raw (unweighted) QCD events that pass the cut
BINS        = 100                 # histogram bin count


def _fmt_fpr(fpr: float) -> str:
    """Format a FPR fraction as a percentage with enough precision (e.g. 0.0007 → '0.07%')."""
    return f"{fpr * 100:.4g}%"


# w_ss is stored in pb units (cross_section_pb × kFactor × genFiltEff / sum(w_raw)).
# To convert pb·fb⁻¹ → events:  1 pb × 1 fb⁻¹ = 1000 fb × 1 fb⁻¹ = 1000 events.
_PB_FB_TO_EVENTS = 1e3

# ============================================================================
# SHARED DATA PATHS & LOADING
# Centralised here so all AD scripts (baseline.py, latent_ae.py, …) import
# from one place, guaranteeing the same events in the same order.
# ============================================================================

_AD_DATA_ROOT      = "processed_data/ad"
DEFAULT_BACKGROUND = "processed_data/sm_mc/QCD"
DEFAULT_SIGNALS    = [
    ("Leptoquark",  f"{_AD_DATA_ROOT}/signal_leptoquark"),   # DSID 312613, xs=0.00547 pb
    ("W'(qq)",      f"{_AD_DATA_ROOT}/signal_wprime_qq"),     # DSID 301826, xs=0.103 pb
    ("W'(tb,lep)",  f"{_AD_DATA_ROOT}/signal_wprime_tb_lep"), # DSID 302733, xs=0.0107 pb
    ("W'(tb,had)",  f"{_AD_DATA_ROOT}/signal_wprime_tb_had"), # DSID 306149, xs=0.0214 pb
    ("Z'(tt)",      f"{_AD_DATA_ROOT}/signal_zprime_tt"),     # DSID 301333, xs=0.00508 pb
    ("Z'(bb)",      f"{_AD_DATA_ROOT}/signal_zprime_bb"),     # DSID 301928, xs=0.00702 pb
    ("Z'(ee)",      f"{_AD_DATA_ROOT}/signal_zprime_ee"),     # DSID 301204, xs=0.00176 pb
    ("Z'(tautau)",  f"{_AD_DATA_ROOT}/signal_zprime_tautau"), # DSID 801976, xs=1.247 pb
]

_DEFAULT_SPLIT = "test"


def load_dataset(
    data_dir: str,
    split: str = _DEFAULT_SPLIT,
    exclude_dsids: Optional[list] = None,
) -> tuple:
    """
    Load tracks, masks, and physics weights from a processed data directory.

    Always loads the FULL split without shuffling — w_ss denominators are
    computed at prepare_data time over the entire test split; truncating or
    reordering events would bias S/√B estimates.

    Parameters
    ----------
    data_dir     : directory containing {split}.npz
    split        : data split to load ("train", "val", "test")
    exclude_dsids: optional list of DSID strings to exclude from the loaded data.
                   Events whose 'dsids' array matches any entry are dropped.
                   NOTE: This changes the QCD MSE distribution and therefore the
                   AD threshold — see physics notes in the module docstring.

    Returns
    -------
    tracks      : (N, max_tracks, n_features) float32
    masks       : (N, max_tracks) bool
    weights     : (N,) float64  or None  — w_ss; None if absent / all-nan
    dsid_counts : dict {dsid: n_events}  — actual counts after exclusion
    """
    path = Path(data_dir) / f"{split}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Data not found: {path}")

    data   = np.load(path)
    tracks = data["tracks"].astype(np.float32)
    masks  = data["tracks_masks"].astype(bool)

    weights = None
    if "w_ss" in data:
        w = data["w_ss"].astype(np.float64)
        if not np.all(np.isnan(w)):
            weights = np.where(np.isnan(w), 0.0, w)

    # Apply DSID exclusion filter if requested
    event_dsids_arr = data["dsids"] if "dsids" in data else None
    if exclude_dsids:
        if event_dsids_arr is not None:
            exclude_set = set(str(d) for d in exclude_dsids)
            keep = np.array([str(d) not in exclude_set for d in event_dsids_arr])
            n_before = len(tracks)
            tracks           = tracks[keep]
            masks            = masks[keep]
            event_dsids_arr  = event_dsids_arr[keep]
            if weights is not None:
                weights = weights[keep]
            n_after = len(tracks)
            print(f"    DSID exclusion: removed {n_before - n_after:,} events "
                  f"(DSIDs {sorted(exclude_set)}) → {n_after:,} events remaining")
        else:
            print(f"    WARNING: exclude_dsids specified but 'dsids' array not found in {path}")

    # Build dsid_counts from actual event-level dsids array (post-exclusion),
    # falling back to dataset_split_info.json if dsids array not present.
    dsid_counts: dict = {}
    if event_dsids_arr is not None:
        unique, cnts = np.unique(event_dsids_arr, return_counts=True)
        dsid_counts = {str(d): int(c) for d, c in zip(unique, cnts)}
    else:
        split_info_path = Path(data_dir) / "dataset_split_info.json"
        if split_info_path.exists():
            with open(split_info_path) as f:
                info = json.load(f)
            dsid_counts = info.get(split, {}).get("dsid_composition", {})

    return tracks, masks, weights, dsid_counts


# ============================================================================
# SCORES I/O
# ============================================================================

def _sanitize_key(name: str) -> str:
    """Convert a signal display name to a valid NPZ key (no spaces/special chars)."""
    for ch in [" ", "(", ")", "/", "'", '"', ","]:
        name = name.replace(ch, "_")
    return name


def save_scores(
    output_dir: Union[Path, str],
    bg_mse: np.ndarray,
    signal_mse: dict,                          # {display_name: (N,) array}
    bg_weights: Optional[np.ndarray] = None,   # w_ss for background; NaN if unavailable
    signal_weights: Optional[dict] = None,     # {display_name: (N,) or None}
    bg_mult: Optional[np.ndarray] = None,      # track multiplicity per event
    bg_lead_pt: Optional[np.ndarray] = None,   # leading-track preprocessed pT
    signal_mult: Optional[dict] = None,        # {display_name: (N,) int}
    signal_lead_pt: Optional[dict] = None,     # {display_name: (N,) float}
    feature_names: Optional[list] = None,
    split: str = "test",
    score_type: str = "reconstruction_mse",
    bg_name: str = "QCD",
    model_dir: Optional[str] = None,
) -> None:
    """
    Save anomaly scores in the standard format consumed by run_all_plots().

    NPZ schema
    ----------
    bg_mse          : (N_bg,) float32
    bg_weights      : (N_bg,) float64   — NaN when not available
    bg_mult         : (N_bg,) int32     — optional; track multiplicity
    bg_lead_pt      : (N_bg,) float32  — optional; leading-track pT (preprocessed)
    sig_{key}_mse   : (N_i,)  float32  — one entry per signal
    sig_{key}_weights: (N_i,) float64  — NaN when not available
    sig_{key}_mult  : (N_i,)  int32    — optional
    sig_{key}_lead_pt: (N_i,) float32  — optional

    where {key} = _sanitize_key(display_name).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    signal_names = list(signal_mse.keys())
    signal_keys = [_sanitize_key(n) for n in signal_names]

    arrays: dict = {}

    # Background
    arrays["bg_mse"] = bg_mse.astype(np.float32)
    if bg_weights is not None:
        arrays["bg_weights"] = bg_weights.astype(np.float64)
    else:
        arrays["bg_weights"] = np.full(len(bg_mse), np.nan, dtype=np.float64)
    if bg_mult is not None:
        arrays["bg_mult"] = bg_mult.astype(np.int32)
    if bg_lead_pt is not None:
        arrays["bg_lead_pt"] = bg_lead_pt.astype(np.float32)

    # Signals
    for name, key in zip(signal_names, signal_keys):
        mse = signal_mse[name]
        arrays[f"sig_{key}_mse"] = mse.astype(np.float32)

        w = (signal_weights or {}).get(name)
        if w is not None:
            arrays[f"sig_{key}_weights"] = w.astype(np.float64)
        else:
            arrays[f"sig_{key}_weights"] = np.full(len(mse), np.nan, dtype=np.float64)

        mult = (signal_mult or {}).get(name)
        if mult is not None:
            arrays[f"sig_{key}_mult"] = mult.astype(np.int32)

        lpt = (signal_lead_pt or {}).get(name)
        if lpt is not None:
            arrays[f"sig_{key}_lead_pt"] = lpt.astype(np.float32)

    np.savez(output_dir / "scores.npz", **arrays)

    meta = {
        "signal_names": signal_names,
        "signal_keys": signal_keys,
        "feature_names": feature_names or [],
        "split": split,
        "score_type": score_type,
        "bg_name": bg_name,
        "model_dir": str(model_dir) if model_dir else None,
    }
    with open(output_dir / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"  Saved scores  : {output_dir / 'scores.npz'}")
    print(f"  Saved metadata: {output_dir / 'metadata.json'}")


def load_scores(scores_dir: Union[Path, str]) -> tuple:
    """
    Load scores and metadata from a directory written by save_scores().

    Returns
    -------
    scores : dict[str, np.ndarray]
    meta   : dict  (parsed metadata.json)
    """
    scores_dir = Path(scores_dir)
    npz_path = scores_dir / "scores.npz"
    meta_path = scores_dir / "metadata.json"

    if not npz_path.exists():
        raise FileNotFoundError(f"Scores file not found: {npz_path}")
    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata not found: {meta_path}")

    scores = dict(np.load(npz_path, allow_pickle=False))
    with open(meta_path) as f:
        meta = json.load(f)

    return scores, meta


def _unpack(scores: dict, meta: dict) -> tuple:
    """
    Extract bg/signal arrays from scores dict using metadata keys.

    Returns
    -------
    bg_mse, bg_weights, bg_mult, bg_lead_pt,
    signal_mse      : dict {display_name: array}
    signal_weights  : dict {display_name: array or None}
    signal_mult     : dict {display_name: array or None}
    signal_lead_pt  : dict {display_name: array or None}
    """
    bg_mse = scores["bg_mse"]
    bg_weights = scores.get("bg_weights")
    if bg_weights is not None and np.all(np.isnan(bg_weights)):
        bg_weights = None
    bg_mult    = scores.get("bg_mult")
    bg_lead_pt = scores.get("bg_lead_pt")

    signal_mse: dict = {}
    signal_weights: dict = {}
    signal_mult: dict = {}
    signal_lead_pt: dict = {}

    for name, key in zip(meta["signal_names"], meta["signal_keys"]):
        signal_mse[name]     = scores[f"sig_{key}_mse"]
        w = scores.get(f"sig_{key}_weights")
        signal_weights[name] = None if (w is None or np.all(np.isnan(w))) else w
        signal_mult[name]    = scores.get(f"sig_{key}_mult")
        signal_lead_pt[name] = scores.get(f"sig_{key}_lead_pt")

    return (bg_mse, bg_weights, bg_mult, bg_lead_pt,
            signal_mse, signal_weights, signal_mult, signal_lead_pt)


# ============================================================================
# ROC METRICS
# ============================================================================

def compute_roc_metrics(
    bg_mse: np.ndarray,
    signal_mse: dict,
    bg_weights: Optional[np.ndarray] = None,
    signal_weights: Optional[dict] = None,
    fpr_targets: Optional[list] = None,
) -> dict:
    """
    Compute ROC metrics for each signal vs background.

    bg_weights      : optional physics weights (w_ss) for background events.
    signal_weights  : optional dict {signal_name: w_ss array} for signal events.
                      If None, signal events are weighted uniformly = 1.

    Returns
    -------
    dict keyed by signal name:
        auc         : float
        fpr, tpr    : ndarrays
        tpr_at_fpr  : {target_fpr: tpr_value, ...}
    """
    from sklearn.metrics import roc_curve, auc as sk_auc

    if fpr_targets is None:
        fpr_targets = FPR_TARGETS

    def _valid_w(w):
        return w is not None and not np.all(np.isnan(w)) and w.sum() > 0

    use_bg_w = _valid_w(bg_weights)

    metrics = {}
    for name, s_mse in signal_mse.items():
        scores_all = np.concatenate([bg_mse, s_mse])
        labels_all = np.concatenate([np.zeros(len(bg_mse)), np.ones(len(s_mse))])

        sw = None
        sig_w = (signal_weights or {}).get(name)
        use_sig_w = _valid_w(sig_w)

        if use_bg_w or use_sig_w:
            bg_w_arr  = bg_weights if use_bg_w else np.ones(len(bg_mse))
            sig_w_arr = sig_w      if use_sig_w else np.ones(len(s_mse))
            sw = np.concatenate([bg_w_arr, sig_w_arr])

        fpr, tpr, _ = roc_curve(labels_all, scores_all, sample_weight=sw)
        roc_auc = sk_auc(fpr, tpr)
        tpr_at = {f: float(np.interp(f, fpr, tpr)) for f in fpr_targets}

        metrics[name] = {
            "auc": roc_auc,
            "fpr": fpr,
            "tpr": tpr,
            "tpr_at_fpr": tpr_at,
        }
    return metrics


# ============================================================================
# SIGNAL SIGNIFICANCE  S / sqrt(B)
# ============================================================================

def compute_significance(
    bg_mse: np.ndarray,
    signal_mse: dict,
    bg_weights: Optional[np.ndarray] = None,
    signal_weights: Optional[dict] = None,
    lumi_fb: float = LUMI_FB,
    fpr_cut: float = FPR_CUT,
) -> dict:
    """
    Compute S/√B signal significance at a fixed background rejection cut.

    Cut definition
    --------------
    threshold = (1 - fpr_cut) quantile of raw (unweighted) background MSE
    → exactly fpr_cut fraction of raw QCD events pass (MSE > threshold)
    The achieved weighted FPR is also reported for reference.

    Physics yields
    --------------
    yield = Σ w_ss[i] × lumi_fb × 1000   [events]
    (×1000 converts pb·fb⁻¹ → events, since 1 pb = 1000 fb)

    Returns
    -------
    dict with keys:
        threshold        : float — MSE cut value
        fpr_cut          : float — configured raw-event FPR
        fpr_cut_weighted : float — achieved weighted FPR (for reference)
        lumi_fb          : float
        bg_yield         : float — B in events (NaN if no weights)
        bg_n_pass        : int   — raw BG count passing cut
        bg_has_weights   : bool
        signals          : dict {name: {sig_yield, sig_n_pass, sig_efficiency,
                                        significance, has_weights,
                                        sig_n_total, sig_yield_total}}
    """
    def _valid(w):
        return w is not None and not np.all(np.isnan(w)) and float(np.nansum(w)) > 0

    # Threshold based on raw (unweighted) event count
    threshold = float(np.quantile(bg_mse, 1.0 - fpr_cut))

    # ---- Background counts & yields -----------------------------------------
    bg_pass   = bg_mse > threshold
    bg_n_pass = int(bg_pass.sum())

    scale    = lumi_fb * _PB_FB_TO_EVENTS  # pb·fb⁻¹ → events
    bg_has_w = _valid(bg_weights)

    if bg_has_w:
        w_bg             = np.where(np.isnan(bg_weights), 0.0, bg_weights)
        bg_yield         = float(w_bg[bg_pass].sum() * scale)
        bg_yield_total   = float(w_bg.sum() * scale)
        fpr_cut_weighted = float(w_bg[bg_pass].sum() / w_bg.sum())
    else:
        bg_yield = bg_yield_total = float("nan")
        fpr_cut_weighted = float("nan")

    # Pre-cut background totals
    bg_n_total = len(bg_mse)

    sig_results = {}
    for name, s_mse in signal_mse.items():
        sig_pass = s_mse > threshold
        sig_n_pass = int(sig_pass.sum())
        sig_eff = float(sig_n_pass / max(len(s_mse), 1))

        sw = (signal_weights or {}).get(name)
        sig_has_w = _valid(sw)

        if sig_has_w:
            w_sig = np.where(np.isnan(sw), 0.0, sw)
            sig_yield       = float(w_sig[sig_pass].sum() * scale)
            sig_yield_total = float(w_sig.sum() * scale)
        else:
            sig_yield = sig_yield_total = float("nan")

        if bg_has_w and sig_has_w:
            significance = sig_yield / np.sqrt(max(bg_yield, 1e-10))
        else:
            significance = float("nan")

        sig_results[name] = {
            "sig_n_total":    len(s_mse),
            "sig_yield_total": sig_yield_total,
            "sig_yield":      sig_yield,
            "sig_n_pass":     sig_n_pass,
            "sig_efficiency": sig_eff,
            "significance":   significance,
            "has_weights":    sig_has_w,
        }

    return {
        "threshold":         threshold,
        "fpr_cut":           fpr_cut,
        "fpr_cut_weighted":  fpr_cut_weighted,
        "lumi_fb":           lumi_fb,
        "bg_yield":          bg_yield,
        "bg_n_pass":         bg_n_pass,
        "bg_n_total":     bg_n_total,
        "bg_yield_total": bg_yield_total,
        "bg_has_weights": bg_has_w,
        "signals":        sig_results,
    }


# ============================================================================
# PLOTS
# ============================================================================

def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_kinematic_diagnostics(
    scores: dict,
    meta: dict,
    output_path: Path,
    bins: int = 60,
) -> None:
    """
    Two-panel kinematic sanity check: track multiplicity + leading-track pT.
    Requires bg_mult, bg_lead_pt, sig_{key}_mult, sig_{key}_lead_pt in scores.
    """
    bg_mult    = scores.get("bg_mult")
    bg_lead_pt = scores.get("bg_lead_pt")
    if bg_mult is None or bg_lead_pt is None:
        print("  WARNING: kinematic arrays missing from scores.npz — skipping diagnostics")
        return

    plt = _mpl()
    bg_name     = meta.get("bg_name", "QCD")
    sig_names   = meta.get("signal_names", [])
    sig_keys    = meta.get("signal_keys", [])

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # ---- track multiplicity ----
    ax = axes[0]
    max_mult  = int(bg_mult.max()) + 1
    mult_bins = np.arange(0, max_mult + 2) - 0.5

    ax.hist(bg_mult, bins=mult_bins, color=BG_COLOR, alpha=0.6,
            label=f"{bg_name} (n={len(bg_mult):,})", histtype="stepfilled", linewidth=0)
    ax.hist(bg_mult, bins=mult_bins, color=BG_COLOR, alpha=0.9,
            histtype="step", linewidth=1.2)

    for idx, (name, key) in enumerate(zip(sig_names, sig_keys)):
        mult = scores.get(f"sig_{key}_mult")
        if mult is None:
            continue
        color = SIGNAL_COLORS[idx % len(SIGNAL_COLORS)]
        ax.hist(mult, bins=mult_bins, color=color, alpha=0.5,
                label=f"{name} (n={len(mult):,})", histtype="stepfilled", linewidth=0)
        ax.hist(mult, bins=mult_bins, color=color, alpha=0.9,
                histtype="step", linewidth=1.5)

    ax.set_yscale("log")
    ax.set_xlabel("Track multiplicity", fontsize=12)
    ax.set_ylabel("Events", fontsize=12)
    ax.set_title("Track Multiplicity", fontsize=13)
    ax.legend(fontsize=8, framealpha=0.85)

    # ---- leading-track pT ----
    ax = axes[1]
    all_pt = [bg_lead_pt] + [
        scores[f"sig_{key}_lead_pt"]
        for key in sig_keys
        if f"sig_{key}_lead_pt" in scores
    ]
    all_pt_cat = np.concatenate(all_pt)
    pt_lo = np.percentile(all_pt_cat, 0.5)
    pt_hi = np.percentile(all_pt_cat, 99.5)
    pt_bins = np.linspace(pt_lo, pt_hi, bins + 1)

    ax.hist(bg_lead_pt, bins=pt_bins, color=BG_COLOR, alpha=0.6,
            label=bg_name, histtype="stepfilled", linewidth=0)
    ax.hist(bg_lead_pt, bins=pt_bins, color=BG_COLOR, alpha=0.9,
            histtype="step", linewidth=1.2)

    for idx, (name, key) in enumerate(zip(sig_names, sig_keys)):
        lpt = scores.get(f"sig_{key}_lead_pt")
        if lpt is None:
            continue
        color = SIGNAL_COLORS[idx % len(SIGNAL_COLORS)]
        ax.hist(lpt, bins=pt_bins, color=color, alpha=0.5,
                label=name, histtype="stepfilled", linewidth=0)
        ax.hist(lpt, bins=pt_bins, color=color, alpha=0.9,
                histtype="step", linewidth=1.5)

    ax.set_yscale("log")
    ax.set_xlabel("Leading track pT (preprocessed)", fontsize=12)
    ax.set_ylabel("Events", fontsize=12)
    ax.set_title("Leading Track pT (preprocessed)", fontsize=13)
    ax.legend(fontsize=8, framealpha=0.85)

    fig.suptitle("Kinematic Diagnostics", fontsize=14, y=1.01)
    fig.tight_layout()
    _save(fig, output_path)


def plot_score_histogram(
    scores: dict,
    meta: dict,
    output_path: Path,
    bins: int = 100,
    use_bg_weights: bool = False,
    use_signal_weights: bool = False,
) -> None:
    """
    Overlaid anomaly-score histograms for background and all signals.

    use_bg_weights     : if True and bg_weights present, weight background histogram
                         by w_ss (normalized to mean=1 for visual comparability).
    use_signal_weights : if True and sig weights present, weight each signal histogram
                         by w_ss (normalized to mean=1 for visual comparability).
    """
    plt = _mpl()
    bg_name   = meta.get("bg_name", "QCD")
    sig_names = meta.get("signal_names", [])
    sig_keys  = meta.get("signal_keys", [])
    score_lbl = meta.get("score_type", "Anomaly score")

    bg_mse     = scores["bg_mse"]
    bg_weights = scores.get("bg_weights")
    if bg_weights is not None and np.all(np.isnan(bg_weights)):
        bg_weights = None

    signal_mse = {n: scores[f"sig_{k}_mse"] for n, k in zip(sig_names, sig_keys)}

    all_vals = np.concatenate([bg_mse] + list(signal_mse.values()))
    x_lo = np.percentile(all_vals, 0.5)
    x_hi = np.percentile(all_vals, 99.5)
    bin_edges = np.linspace(x_lo, x_hi, bins + 1)

    # Background display weights (normalized to mean=1 for visual comparability)
    w_bg_display = None
    if use_bg_weights and bg_weights is not None and bg_weights.sum() > 0:
        w_bg_display = bg_weights / bg_weights.mean()

    fig, ax = plt.subplots(figsize=(9, 5))
    wtag = " [weighted]" if (w_bg_display is not None or use_signal_weights) else ""
    ax.hist(bg_mse, bins=bin_edges, color=BG_COLOR, alpha=0.55, weights=w_bg_display,
            label=f"{bg_name}{wtag} (n={len(bg_mse):,})", histtype="stepfilled", linewidth=0)
    ax.hist(bg_mse, bins=bin_edges, color=BG_COLOR, alpha=0.9, weights=w_bg_display,
            histtype="step", linewidth=1.2)

    for idx, (name, key) in enumerate(zip(sig_names, sig_keys)):
        mse   = signal_mse[name]
        color = SIGNAL_COLORS[idx % len(SIGNAL_COLORS)]

        w_sig_display = None
        if use_signal_weights:
            w = scores.get(f"sig_{key}_weights")
            if w is not None and not np.all(np.isnan(w)) and w.sum() > 0:
                w_sig_display = w / w.mean()

        sig_wtag = " [weighted]" if w_sig_display is not None else ""
        ax.hist(mse, bins=bin_edges, color=color, alpha=0.55, weights=w_sig_display,
                label=f"{name}{sig_wtag} (n={len(mse):,})", histtype="stepfilled", linewidth=0)
        ax.hist(mse, bins=bin_edges, color=color, alpha=0.9, weights=w_sig_display,
                histtype="step", linewidth=1.5)

    ax.set_yscale("log")
    ax.set_xlabel(score_lbl.replace("_", " ").title(), fontsize=13)
    ax.set_ylabel("Events", fontsize=13)
    ax.set_title("Anomaly Score Distribution", fontsize=14)
    ax.legend(fontsize=9, framealpha=0.85)
    ax.set_xlim(x_lo, x_hi)
    fig.tight_layout()
    _save(fig, output_path)


def plot_roc_curves(
    roc_metrics: dict,
    output_path: Path,
    fpr_targets: Optional[list] = None,
    title_suffix: str = "",
    bg_name: str = "QCD",
) -> None:
    """
    Two-panel ROC figure:
      Left  — linear FPR scale
      Right — log FPR scale with vertical markers at fpr_targets
    """
    plt = _mpl()
    if fpr_targets is None:
        fpr_targets = FPR_TARGETS

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    tpr_1pct_key = 0.01

    for idx, (name, m) in enumerate(roc_metrics.items()):
        color = SIGNAL_COLORS[idx % len(SIGNAL_COLORS)]
        fpr, tpr = m["fpr"], m["tpr"]
        auc_val  = m["auc"]
        tpr1     = m["tpr_at_fpr"].get(tpr_1pct_key, float("nan"))
        label    = f"{name}  AUC={auc_val:.3f}  ε@1%={tpr1:.3f}"

        axes[0].plot(fpr, tpr, color=color, linewidth=2, label=label)
        axes[1].plot(fpr, tpr, color=color, linewidth=2, label=label)

    # Linear panel
    ax = axes[0]
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.4)
    ax.set_xlabel(f"FPR ({bg_name})", fontsize=12)
    ax.set_ylabel("TPR (Signal)", fontsize=12)
    ax.set_title("ROC Curves (linear FPR)", fontsize=13)
    ax.legend(fontsize=8, loc="lower right", framealpha=0.85)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)

    # Log panel
    ax = axes[1]
    fpr_lo = max(min(fpr_targets) / 5, 1e-4)
    ax.set_xscale("log")
    ax.set_xlim(fpr_lo, 1.0); ax.set_ylim(0, 1)
    for f in fpr_targets:
        ax.axvline(f, color="black", linewidth=0.8, linestyle=":", alpha=0.6)
        ax.text(f, 0.02, f"FPR={_fmt_fpr(f)}", rotation=90, fontsize=7,
                ha="right", va="bottom", color="black", alpha=0.7)
    ax.set_xlabel(f"FPR ({bg_name}, log scale)", fontsize=12)
    ax.set_ylabel("TPR (Signal)", fontsize=12)
    ax.set_title("ROC Curves (log FPR — low-FPR region)", fontsize=13)
    ax.legend(fontsize=8, loc="lower right", framealpha=0.85)

    title = "AD ROC Curves — Signal vs Background"
    if title_suffix:
        title += f"  [{title_suffix}]"
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    _save(fig, output_path)


def save_significance_txt(sig_result: dict, output_path: Path) -> None:
    """Save the significance summary table to a plain-text file."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fpr_cut   = sig_result["fpr_cut"]
    lumi_fb   = sig_result["lumi_fb"]
    bg_yield  = sig_result["bg_yield"]
    threshold = sig_result["threshold"]
    bg_has_w  = sig_result["bg_has_weights"]

    def _fmt_yield(val):
        return f"{val:.4g}" if not np.isnan(val) else "N/A"

    fpr_cut_weighted = sig_result.get("fpr_cut_weighted", float("nan"))
    weighted_str = (_fmt_fpr(fpr_cut_weighted)
                    if not np.isnan(fpr_cut_weighted) else "N/A")

    lines = [
        "=" * 60,
        "AD Signal Significance Summary",
        "=" * 60,
        f"  FPR cut (raw)    : {_fmt_fpr(fpr_cut)}  →  {sig_result['bg_n_pass']:,} raw QCD events pass",
        f"  FPR (weighted)   : {weighted_str}  (for reference)",
        f"  Score threshold  : {threshold:.6f}",
        f"  Luminosity       : {lumi_fb:.0f} fb⁻¹",
        "",
        "  Event counts & physics yields before and after the AD cut:",
        "  " + "-" * 82,
        f"  {'Dataset':<22} {'Before cut':>22}  {'After cut':>34}",
        f"  {'':22} {'raw events':>11} {'yield (events)':>14}  {'raw events':>11} {'yield (events)':>14}  {'S/√B':>8}",
        "  " + "-" * 82,
    ]

    # Background row
    bg_yield_total = sig_result.get("bg_yield_total", float("nan"))
    bg_n_total     = sig_result.get("bg_n_total", "N/A")
    bg_n_total_str = f"{bg_n_total:,}" if isinstance(bg_n_total, int) else str(bg_n_total)
    lines.append(
        f"  {'QCD (background)':<22}"
        f" {bg_n_total_str:>11} {_fmt_yield(bg_yield_total):>11}"
        f"  {sig_result['bg_n_pass']:>11,} {_fmt_yield(bg_yield):>11}"
        f"  {'':>8}"
    )

    # Signal rows
    for nm, res in sig_result["signals"].items():
        sig  = f"{res['significance']:.3f}" if not np.isnan(res["significance"]) else "N/A"
        lines.append(
            f"  {nm:<22}"
            f" {res['sig_n_total']:>11,} {_fmt_yield(res['sig_yield_total']):>11}"
            f"  {res['sig_n_pass']:>11,} {_fmt_yield(res['sig_yield']):>11}"
            f"  {sig:>8}"
        )

    lines += ["  " + "-" * 82, "", "=" * 60]

    with open(output_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"  Saved: {output_path}")


def plot_significance(
    sig_result: dict,
    roc_metrics: dict,
    output_path: Path,
) -> None:
    """
    Two-panel significance figure:
      Left  — S/√B bar chart (if physics weights available) or AUC (fallback)
      Right — Signal efficiency at the fixed FPR cut

    Detailed numerical summary is written to a companion .txt file.
    """
    plt = _mpl()

    sig_names      = list(sig_result["signals"].keys())
    n              = len(sig_names)
    fpr_cut        = sig_result["fpr_cut"]            # raw-event FPR shown on plots
    lumi_fb        = sig_result["lumi_fb"]
    threshold      = sig_result["threshold"]
    bg_has_w       = sig_result["bg_has_weights"]

    colors = [SIGNAL_COLORS[i % len(SIGNAL_COLORS)] for i in range(n)]
    x      = np.arange(n)
    bar_kw = dict(width=0.55, edgecolor="white", linewidth=0.6)

    sig_effs      = [sig_result["signals"][nm]["sig_efficiency"] for nm in sig_names]
    significances = [sig_result["signals"][nm]["significance"]   for nm in sig_names]
    has_weights   = [sig_result["signals"][nm]["has_weights"]    for nm in sig_names]
    any_sig_w     = any(has_weights)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("white")

    def _label_bars(ax, bars, vals, fmt="{:.2f}", offset_frac=0.02):
        y_max = max((v for v in vals if not np.isnan(v)), default=1.0)
        for bar, val in zip(bars, vals):
            if np.isnan(val):
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + y_max * 0.01, "N/A",
                        ha="center", va="bottom", fontsize=8, color="gray")
            else:
                ax.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + y_max * offset_frac,
                        fmt.format(val),
                        ha="center", va="bottom", fontsize=9, fontweight="bold")

    # ---- Panel 1: S/√B or AUC ----
    if bg_has_w and any_sig_w:
        vals = [s if not np.isnan(s) else 0.0 for s in significances]
        bars = ax1.bar(x, vals, color=colors, **bar_kw, alpha=0.85)
        _label_bars(ax1, bars, significances, fmt="{:.2f}")
        ax1.set_ylabel("S / √B", fontsize=13)
        ax1.set_title(
            f"Signal Significance  (S/√B)\n"
            f"FPR = {_fmt_fpr(fpr_cut)},  L = {lumi_fb:.0f} fb⁻¹",
            fontsize=12,
        )
        if vals:
            ax1.set_ylim(0, max(vals) * 1.20 + 0.05)
    else:
        auc_vals = [roc_metrics[nm]["auc"] if nm in roc_metrics else float("nan")
                    for nm in sig_names]
        bars = ax1.bar(x, [v if not np.isnan(v) else 0.0 for v in auc_vals],
                       color=colors, **bar_kw, alpha=0.85)
        _label_bars(ax1, bars, auc_vals, fmt="{:.3f}")
        ax1.set_ylim(0, 1.10)
        ax1.set_ylabel("AUC", fontsize=13)
        ax1.set_title("AUC per Signal\n(no physics weights available)", fontsize=12)

    ax1.set_xticks(x)
    ax1.set_xticklabels(sig_names, rotation=35, ha="right", fontsize=10)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax1.set_axisbelow(True)

    # ---- Panel 2: Signal efficiency ----
    eff_vals = [e if not np.isnan(e) else 0.0 for e in sig_effs]
    bars2 = ax2.bar(x, eff_vals, color=colors, **bar_kw, alpha=0.85)
    _label_bars(ax2, bars2, sig_effs, fmt="{:.1%}", offset_frac=0.01)
    ax2.set_ylim(0, min(1.15, max(eff_vals) * 1.25 + 0.05) if eff_vals else 1.0)
    ax2.set_ylabel("Signal efficiency (TPR)", fontsize=13)
    ax2.set_title(
        f"Signal Efficiency at Cut\n"
        f"FPR = {_fmt_fpr(fpr_cut)},  threshold = {threshold:.4f}",
        fontsize=12,
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(sig_names, rotation=35, ha="right", fontsize=10)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax2.set_axisbelow(True)

    fig.suptitle("Signal Significance Summary", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    _save(fig, output_path)

    # Write companion text summary
    txt_path = Path(output_path).with_suffix(".txt")
    save_significance_txt(sig_result, txt_path)


# ============================================================================
# HELPER
# ============================================================================

def _save(fig, output_path: Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ============================================================================
# HIGH-LEVEL ENTRY POINT
# ============================================================================

def run_all_plots(
    scores_dir: Union[Path, str],
    output_dir: Optional[Union[Path, str]] = None,
) -> None:
    """
    Load scores from scores_dir and produce all evaluation plots.

    All analysis parameters (lumi, FPR cut, bins) are fixed module-level constants.

    Parameters
    ----------
    scores_dir : directory containing scores.npz + metadata.json
    output_dir : where to write plots (default: scores_dir/plots/)
    """
    scores_dir = Path(scores_dir)
    if output_dir is None:
        output_dir = scores_dir / "plots"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"  Loading scores from: {scores_dir}")
    scores, meta = load_scores(scores_dir)

    (bg_mse, bg_weights, bg_mult, bg_lead_pt,
     signal_mse, signal_weights, signal_mult, signal_lead_pt) = _unpack(scores, meta)

    bg_name = meta.get("bg_name", "QCD")

    print("\n  [1/5] Kinematic diagnostics...")
    plot_kinematic_diagnostics(scores, meta, output_dir / "kinematic_diagnostics.png", bins=BINS)

    print("\n  [2/5] Score histogram...")
    plot_score_histogram(scores, meta, output_dir / "score_histogram.png", bins=BINS,
                         use_bg_weights=False, use_signal_weights=False)
    if bg_weights is not None:
        plot_score_histogram(scores, meta, output_dir / "score_histogram_weighted.png",
                             bins=BINS, use_bg_weights=True, use_signal_weights=True)

    print("\n  [3/5] ROC curves (unweighted)...")
    roc_uw = compute_roc_metrics(bg_mse, signal_mse, bg_weights=None, signal_weights=None)
    plot_roc_curves(roc_uw, output_dir / "roc_curves.png", bg_name=bg_name)

    roc_w = None
    if bg_weights is not None:
        print("\n  [4/5] ROC curves (fully physics-weighted)...")
        roc_w = compute_roc_metrics(bg_mse, signal_mse,
                                    bg_weights=bg_weights, signal_weights=signal_weights)
        plot_roc_curves(roc_w, output_dir / "roc_curves_weighted.png",
                        title_suffix="fully physics-weighted", bg_name=bg_name)
    else:
        print("\n  [4/5] Skipping weighted ROC (no weights)")

    print(f"\n  [5/5] Signal significance (L={LUMI_FB:.0f} fb⁻¹, FPR cut={_fmt_fpr(FPR_CUT)} raw)...")
    sig_result = compute_significance(bg_mse, signal_mse,
                                      bg_weights=bg_weights,
                                      signal_weights=signal_weights)
    roc_for_sig = roc_w if roc_w is not None else roc_uw
    plot_significance(sig_result, roc_for_sig, output_dir / "significance.png")

    # ---- Print summary table ----
    _fpr_w = sig_result["fpr_cut_weighted"]
    print("\n" + "=" * 88)
    print(f"  SIGNIFICANCE SUMMARY  (threshold={sig_result['threshold']:.5f}, "
          f"FPR={_fmt_fpr(FPR_CUT)} raw / {_fmt_fpr(_fpr_w) if not np.isnan(_fpr_w) else 'N/A'} weighted, "
          f"L={LUMI_FB:.0f} fb⁻¹)")
    if sig_result["bg_has_weights"]:
        print(f"  Background yield B = {sig_result['bg_yield']:.4g} events  "
              f"({sig_result['bg_n_pass']:,} raw events passing cut)")
    else:
        print(f"  Background: {sig_result['bg_n_pass']:,} raw events passing cut  "
              f"(no physics weights)")
    print(f"  {'Signal':<22} {'Eff':>7} {'S/√B':>8} {'AUC':>7}")
    print(f"  {'-'*22} {'-'*7} {'-'*8} {'-'*7}")
    for name, sr in sig_result["signals"].items():
        auc_val = roc_uw[name]["auc"] if name in roc_uw else float("nan")
        sig_str = f"{sr['significance']:.3f}" if not np.isnan(sr["significance"]) else "  N/A "
        print(f"  {name:<22} {sr['sig_efficiency']:>7.2%} {sig_str:>8} {auc_val:>7.4f}")
    print("=" * 88)


# ============================================================================
# CLI
# ============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="AD evaluation: produce all evaluation plots from pre-computed scores",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--scores-dir", type=str, required=True,
        help="Directory containing scores.npz + metadata.json (written by baseline.py)",
    )
    parser.add_argument(
        "--output-dir", type=str, default=None,
        help="Output directory for plots (default: {scores_dir}/plots/)",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("AD Evaluation & Plotting")
    print("=" * 70)
    print(f"  Scores dir : {args.scores_dir}")
    print(f"  Luminosity : {LUMI_FB} fb⁻¹  [fixed]")
    print(f"  FPR cut    : {_fmt_fpr(FPR_CUT)}  [fixed]")
    print(f"  Bins       : {BINS}  [fixed]")
    print("=" * 70)

    run_all_plots(scores_dir=args.scores_dir, output_dir=args.output_dir)

    print(f"\nPlots saved to: {args.output_dir or str(Path(args.scores_dir) / 'plots')}")


if __name__ == "__main__":
    main()
