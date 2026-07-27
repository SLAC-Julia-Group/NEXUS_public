#!/usr/bin/env python3
"""
Validate submission model on test data with flexible evaluation modes.

Modes:
  pipeline  (default) -- Exact replica of the official ingestion program:
               reads NEUSTG_19502020_12stations.mat, builds CSV files in memory,
               calls model.py's build_feature_matrix(), then evaluates against
               y_test.csv (official) or computed labels (fallback).
               This is the only mode that produces y_prob values matching the
               official server output.

  official  -- Legacy mode: reads pre-processed NPZ files per station.
               WARNING: features differ from the official pipeline due to
               different NaN-handling (global vs per-window interpolation),
               so y_prob and metrics will NOT match the server.

  balanced  -- Legacy mode: reads flood/no_flood class NPZ directories.
               Same NaN-handling caveat as 'official'.
"""

import argparse
import os
import pickle
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, f1_score, matthews_corrcoef, roc_auc_score,
    precision_recall_curve
)

# Reuse load_model, run_inference, and build_feature_matrix from submission
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'submission'))
from model import load_model, run_inference, build_feature_matrix  # noqa: E402

# ============================================================================
# CONFIG
# ============================================================================

PKL_PATH = 'flooding_challenge/submission/model.pkl'

BALANCED_DATA_DIRS = {
    'flood':    'flooding_challenge/processed_data/flooding_by_label/flood',
    'no_flood': 'flooding_challenge/processed_data/flooding_by_label/no_flood',
}

OFFICIAL_DATA_DIRS = {
    'Lewes':             'flooding_challenge/processed_data/station_Lewes',
    'Fernandina_Beach':  'flooding_challenge/processed_data/station_Fernandina_Beach',
    'The_Battery':       'flooding_challenge/processed_data/station_The_Battery',
}

# ── PIPELINE MODE CONFIG ─────────────────────────────────────────────────────
# Points to the same data the challenge server uses.
MAT_DATA_PATH    = 'data/flooding/iHARP-ML-Challenge-2'  # edit to your local challenge data dir
MAT_FILE         = 'NEUSTG_19502020_12stations.mat'
THRESHOLD_FILE   = 'Seed_Coastal_Stations_Thresholds.mat'
# Official ground-truth labels (77 739 rows) — set to None to use computed labels.
Y_TEST_CSV       = 'data/flooding/iHARP-ML-Challenge-2/Ingestion_Program/Reference data/y_test.csv'

TRAINING_STATIONS = ['Annapolis', 'Atlantic_City', 'Charleston', 'Washington',
                     'Wilmington', 'Eastport', 'Portland', 'Sewells_Point', 'Sandy_Hook']
TESTING_STATIONS  = ['Lewes', 'Fernandina_Beach', 'The_Battery']
HIST_DAYS    = 7
FUTURE_DAYS  = 14
# ─────────────────────────────────────────────────────────────────────────────

SPLIT = 'test'
THRESHOLD = 0.5

# ============================================================================
# GPU MEMORY MANAGEMENT
# ============================================================================

os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(f"GPU configuration error: {e}")

# ============================================================================
# PIPELINE MODE: replicate the official ingestion program exactly
# ============================================================================

def _matlab2datetime(matlab_datenum: float) -> datetime:
    """Convert MATLAB datenum (days since 0000-01-00) to Python datetime."""
    return (datetime.fromordinal(int(matlab_datenum))
            + timedelta(days=float(matlab_datenum) % 1)
            - timedelta(days=366))


def _build_dataframes_from_mat(mat_dir: str):
    """
    Replicate ingestion.py's build_from_mat() entirely in memory.

    Returns (train_hourly, test_hourly, test_index) as DataFrames.
    """
    try:
        import scipy.io
    except ImportError:
        raise ImportError("scipy is required for pipeline mode: pip install scipy")

    mat_path = os.path.join(mat_dir, MAT_FILE)
    print(f"  Loading MAT file: {mat_path}", flush=True)
    d = scipy.io.loadmat(mat_path)

    lat           = d['lattg'].flatten()
    lon           = d['lontg'].flatten()
    sea_level     = d['sltg']                            # (T, 12)
    station_names = [s[0] for s in d['sname'].flatten()]
    time_matlab   = d['t'].flatten()

    print(f"  Converting {len(time_matlab):,} timestamps ...", flush=True)
    time_dt = pd.to_datetime(
        [_matlab2datetime(t) for t in time_matlab]
    )

    T, S = sea_level.shape
    df_hourly = pd.DataFrame({
        'time':         np.tile(time_dt, S),
        'station_name': np.repeat(station_names, T),
        'latitude':     np.repeat(lat, T),
        'longitude':    np.repeat(lon, T),
        'sea_level':    sea_level.reshape(-1, order='F'),
    })
    # Normalise to hourly precision (same as model.py)
    df_hourly['time'] = pd.to_datetime(df_hourly['time']).dt.floor('h')

    train_hourly = df_hourly[df_hourly['station_name'].isin(TRAINING_STATIONS)].copy()
    test_hourly  = df_hourly[df_hourly['station_name'].isin(TESTING_STATIONS)].copy()

    # Build test_index (daily anchors, same as ingestion.py) ─────────────────
    daily = test_hourly.copy()
    daily['date'] = pd.to_datetime(daily['time']).dt.floor('D')
    daily = (daily.groupby(['station_name', 'date'])
                  .agg(sea_level=('sea_level', 'mean'))
                  .reset_index())

    rows = []
    for stn, g in daily.groupby('station_name'):
        g = g.sort_values('date').reset_index(drop=True)
        for anchor in g['date'].unique():
            hist_start = pd.to_datetime(anchor) - pd.Timedelta(days=HIST_DAYS)
            hist_end   = pd.to_datetime(anchor) - pd.Timedelta(days=1)
            future_end = pd.to_datetime(anchor) + pd.Timedelta(days=FUTURE_DAYS - 1)
            if (g['date'].min() <= hist_start) and (g['date'].max() >= future_end):
                rows.append({
                    'station_name': stn,
                    'hist_start':   hist_start.date().isoformat(),
                    'hist_end':     hist_end.date().isoformat(),
                    'future_start': pd.to_datetime(anchor).date().isoformat(),
                    'future_end':   future_end.date().isoformat(),
                })
    test_index = (pd.DataFrame(rows)
                    .reset_index()
                    .rename(columns={'index': 'id'}))

    print(f"  test_index: {len(test_index):,} windows  "
          f"(stations: {sorted(test_index['station_name'].unique())})", flush=True)
    return train_hourly, test_hourly, test_index


def _compute_labels_from_mat(mat_dir: str, test_index: pd.DataFrame,
                              test_hourly: pd.DataFrame,
                              min_exceedance_days: int = 1) -> dict:
    """
    Compute binary labels from the MAT flooding-threshold file.

    Returns a dict with arrays aligned to test_index row order:
      'labels_binary', 'targets_labels_count', 'source_info', 'station_ids'
    """
    try:
        import scipy.io
    except ImportError:
        raise ImportError("scipy is required for pipeline mode")

    thr_path = os.path.join(mat_dir, THRESHOLD_FILE)
    thr_data = scipy.io.loadmat(thr_path)
    # Variable name in the file — same as prepare_flooding_data.py
    thresholds_all = thr_data['thminor_stnd'].flatten()  # (12,)

    # Build station → threshold mapping from MAT file station order
    mat_path = os.path.join(mat_dir, MAT_FILE)
    d_mat = scipy.io.loadmat(mat_path)
    all_station_names = [s[0] for s in d_mat['sname'].flatten()]
    station_threshold = {name: float(thresholds_all[i])
                         for i, name in enumerate(all_station_names)}

    HOURS_PER_DAY  = 24
    FORECAST_HOURS = FUTURE_DAYS * HOURS_PER_DAY  # 336

    all_labels_binary  = np.zeros(len(test_index), dtype=np.int32)
    all_labels_count   = np.zeros(len(test_index), dtype=np.int32)
    all_source_info    = np.empty(len(test_index), dtype=object)
    all_station_ids    = np.zeros(len(test_index), dtype=np.int32)

    station_id_map = {stn: i for i, stn in enumerate(sorted(TESTING_STATIONS))}

    for stn, grp in test_index.groupby('station_name'):
        thresh = station_threshold.get(stn, 0.0)
        stn_hourly = (test_hourly[test_hourly['station_name'] == stn]
                      .sort_values('time')
                      .reset_index(drop=True))
        times      = stn_hourly['time'].values.astype('datetime64[h]')
        sea_levels = stn_hourly['sea_level'].values.astype(np.float64)

        for _, row in grp.iterrows():
            idx = int(row['id'])
            future_start = np.datetime64(row['future_start'], 'h')
            future_end_ex = np.datetime64(row['future_end']) + np.timedelta64(1, 'D')
            future_end_ex = future_end_ex.astype('datetime64[h]')

            s = int(np.searchsorted(times, future_start, side='left'))
            e = int(np.searchsorted(times, future_end_ex, side='left'))
            n_copy = min(e - s, FORECAST_HOURS)

            fw = np.full(FORECAST_HOURS, np.nan, dtype=np.float64)
            if n_copy > 0:
                fw[:n_copy] = sea_levels[s: s + n_copy]

            # Daily: any hour > threshold → flood day
            fw_days = fw.reshape(FUTURE_DAYS, HOURS_PER_DAY)
            is_flood_day = np.any(fw_days > thresh, axis=1)  # ignores NaN days
            n_flood_days = int(is_flood_day.sum())

            all_labels_binary[idx]  = 1 if n_flood_days >= min_exceedance_days else 0
            all_labels_count[idx]   = n_flood_days
            all_source_info[idx]    = stn
            all_station_ids[idx]    = station_id_map.get(stn, -1)

    return {
        'labels_binary':          all_labels_binary,
        'targets_labels_count':   all_labels_count,
        'source_info':            all_source_info,
        'station_ids':            all_station_ids,
    }


def load_pipeline_data(mat_dir: str, min_exceedance_days: int = 1,
                       y_test_csv: str = None) -> dict:
    """
    Full pipeline mode: replicate the official ingestion + scoring pipeline.

    1. Reads MAT file → train_hourly / test_hourly / test_index (in memory)
    2. Calls model.py's build_feature_matrix() → same features as official server
    3. Labels from y_test.csv (official) if available, else computed from MAT thresholds
    """
    print("\n[PIPELINE MODE] Replicating official ingestion pipeline ...")
    print(f"  MAT dir:              {mat_dir}")
    print(f"  Label threshold:      min_exceedance_days = {min_exceedance_days}")

    # Step 1: build DataFrames from MAT file ──────────────────────────────────
    train_hourly, test_hourly, test_index = _build_dataframes_from_mat(mat_dir)

    # Step 2: build feature matrix (EXACT same code path as official server) ──
    print("\n  Building feature matrix via model.py's build_feature_matrix() ...",
          flush=True)
    tracks = build_feature_matrix(test_hourly, train_hourly, test_index)
    print(f"  Feature matrix shape: {tracks.shape}", flush=True)

    # Step 3: labels ──────────────────────────────────────────────────────────
    use_official_labels = False
    if y_test_csv and os.path.exists(y_test_csv):
        try:
            # Try UTF-8 first, then fall back to latin-1 (the local copy uses latin-1)
            try:
                y_df = pd.read_csv(y_test_csv)
            except UnicodeDecodeError:
                y_df = pd.read_csv(y_test_csv, encoding='latin-1')
            if len(y_df) == len(test_index) and 'y_true' in y_df.columns:
                # Align by id if both have it
                if 'id' in y_df.columns:
                    merged = test_index[['id']].merge(y_df, on='id', how='left')
                    labels_binary = merged['y_true'].astype(np.int32).values
                else:
                    labels_binary = y_df['y_true'].astype(np.int32).values
                print(f"\n  ✓ Using official y_test.csv labels  "
                      f"(flood rate: {labels_binary.mean()*100:.2f}%)")
                # Build source_info from test_index order
                source_info = test_index['station_name'].values
                station_id_map = {s: i for i, s in enumerate(sorted(TESTING_STATIONS))}
                station_ids = np.array([station_id_map.get(s, -1) for s in source_info],
                                       dtype=np.int32)
                targets_labels_count = np.full(len(labels_binary), -1, dtype=np.int32)
                use_official_labels = True
            else:
                print(f"  ⚠ y_test.csv has only {len(y_df)} rows (expected {len(test_index):,}).")
                print(f"     This is a sample/dummy file — the real labels must be obtained")
                print(f"     from the challenge organizers. Falling back to local computation.")
        except Exception as e:
            print(f"  ⚠ Could not read y_test.csv ({e}), computing locally")

    if not use_official_labels:
        print(f"\n  Computing labels from MAT thresholds "
              f"(min_exceedance_days={min_exceedance_days}) ...", flush=True)
        label_dict = _compute_labels_from_mat(
            mat_dir, test_index, test_hourly, min_exceedance_days)
        labels_binary        = label_dict['labels_binary']
        targets_labels_count = label_dict['targets_labels_count']
        source_info          = label_dict['source_info']
        station_ids          = label_dict['station_ids']
        n_flood = labels_binary.sum()
        print(f"  Computed labels: {n_flood:,} flood "
              f"({100*n_flood/len(labels_binary):.2f}%)", flush=True)

    data = {
        'tracks':                tracks,
        'labels_binary':         labels_binary,
        'targets_labels_count':  targets_labels_count,
        'source_info':           source_info,
        'station_ids':           station_ids,
        'start_times':           np.arange(len(labels_binary), dtype=np.float64),
        'test_index':            test_index,
    }

    n_flood = labels_binary.sum()
    print(f"\n  Total samples: {len(labels_binary):,}")
    print(f"    Flood:    {n_flood:,} ({100*n_flood/len(labels_binary):.2f}%)")
    print(f"    No-flood: {len(labels_binary)-n_flood:,} "
          f"({100*(1-n_flood/len(labels_binary)):.2f}%)")
    if len(labels_binary) == 77739:
        print(f"  ✓ Matches official test set size (77,739)")
    else:
        print(f"  ⚠ Size: {len(labels_binary):,} (expected 77,739)")

    return data


# ============================================================================
# ⭐ NEW: RELABEL FUNCTION
# ============================================================================

def relabel_with_threshold(targets_labels_count: np.ndarray, 
                           min_exceedance_days: int) -> np.ndarray:
    """
    Recompute binary labels from flood day counts using a new threshold.
    
    Args:
        targets_labels_count: (N,) array of flood day counts (0-14)
        min_exceedance_days: New threshold (1-14)
    
    Returns:
        labels_binary: (N,) array of binary labels {0, 1}
    """
    return (targets_labels_count >= min_exceedance_days).astype(np.int32)

# ============================================================================
# BALANCED MODE: Load from flood/no_flood directories
# ============================================================================

def load_balanced_data(data_dirs: dict, split: str, balance: bool = True, 
                       random_seed: int = 42, min_exceedance_days: int = 7) -> dict:
    """
    Load and merge data from flood/no_flood directories with optional balancing.
    
    Args:
        ...
        min_exceedance_days: Threshold for relabeling (default: 7)
    """
    print(f"\n[BALANCED MODE] Loading {split} data from class directories...")
    print(f"  Label threshold: min_exceedance_days = {min_exceedance_days}")
    
    class_data = {}
    
    for class_label, (class_name, data_dir) in enumerate(data_dirs.items()):
        npz_path = os.path.join(data_dir, f'{split}.npz')
        
        if not os.path.exists(npz_path):
            print(f"  ⚠ Warning: {npz_path} not found, skipping")
            continue
        
        print(f"  Loading {class_name}...")
        npz = np.load(npz_path, allow_pickle=True)
        
        tracks = npz['tracks']
        n_samples = len(tracks)
        
        # ⭐ Relabel based on new threshold
        original_labels = npz['labels_binary']
        relabeled = relabel_with_threshold(npz['targets_labels_count'], min_exceedance_days)
        
        n_changed = (original_labels != relabeled).sum()
        if n_changed > 0:
            print(f"    Relabeled {n_changed:,} samples with new threshold")
        
        class_data[class_name] = {
            'tracks': tracks,
            'tracks_masks': npz['tracks_masks'],
            'labels_binary': relabeled,  # ← Use relabeled
            'targets_labels_count': npz['targets_labels_count'],
            'start_times': npz['start_times'],
            'station_ids': npz['station_ids'] if 'station_ids' in npz else np.full(n_samples, -1, dtype=np.int32),
            'class_label': class_label,
            'n_samples': n_samples
        }
        
        print(f"    {class_name}: {n_samples:,} samples ({relabeled.sum():,} flood after relabeling)")
    
    if not class_data:
        raise ValueError("No data found in any directory!")
    
    # (Rest of the function remains the same - balancing logic, merging, etc.)
    # ... [keep all the balancing and merging code as before]
    
    # Merge all classes
    all_tracks = []
    all_masks = []
    all_labels_binary = []
    all_labels_count = []
    all_start_times = []
    all_station_ids = []
    all_class_labels = []
    all_source_info = []
    
    for class_name, data in class_data.items():
        all_tracks.append(data['tracks'])
        all_masks.append(data['tracks_masks'])
        all_labels_binary.append(data['labels_binary'])
        all_labels_count.append(data['targets_labels_count'])
        all_start_times.append(data['start_times'])
        all_station_ids.append(data['station_ids'])
        all_class_labels.append(np.full(data['n_samples'], data['class_label'], dtype=np.int32))
        all_source_info.append(np.full(data['n_samples'], class_name, dtype=object))
    
    merged_data = {
        'tracks': np.concatenate(all_tracks, axis=0),
        'tracks_masks': np.concatenate(all_masks, axis=0),
        'labels_binary': np.concatenate(all_labels_binary, axis=0),
        'targets_labels_count': np.concatenate(all_labels_count, axis=0),
        'start_times': np.concatenate(all_start_times, axis=0),
        'station_ids': np.concatenate(all_station_ids, axis=0),
        'class_labels': np.concatenate(all_class_labels, axis=0),
        'source_info': np.concatenate(all_source_info, axis=0)
    }
    
    print(f"\n  Total merged samples: {len(merged_data['tracks']):,}")
    print(f"    Flood samples: {(merged_data['labels_binary'] == 1).sum():,}")
    print(f"    No-flood samples: {(merged_data['labels_binary'] == 0).sum():,}")
    
    return merged_data

# ============================================================================
# OFFICIAL MODE: Load from per-station directories
# ============================================================================

def load_official_data(data_dirs: dict, split: str, min_exceedance_days: int = 7) -> dict:
    """
    Load data from per-station directories (matches official evaluation).
    
    Args:
        data_dirs: Dictionary with station names and paths
        split: 'test' or 'val'
        min_exceedance_days: Threshold for relabeling (default: 7)
    
    Returns:
        Dictionary with merged arrays
    """
    print(f"\n[OFFICIAL MODE] Loading {split} data from per-station directories...")
    print(f"  Label threshold: min_exceedance_days = {min_exceedance_days}")
    
    all_tracks = []
    all_masks = []
    all_labels_binary = []
    all_labels_count = []
    all_start_times = []
    all_station_ids = []
    all_source_info = []
    
    for station_id, (station_name, data_dir) in enumerate(data_dirs.items()):
        npz_path = os.path.join(data_dir, f'{split}.npz')
        
        if not os.path.exists(npz_path):
            print(f"  ⚠ Warning: {npz_path} not found, skipping")
            continue
        
        print(f"  Loading {station_name}...")
        npz = np.load(npz_path, allow_pickle=True)
        
        tracks = npz['tracks']
        n_samples = len(tracks)
        
        # ⭐ Relabel based on new threshold
        original_labels = npz['labels_binary']
        relabeled = relabel_with_threshold(npz['targets_labels_count'], min_exceedance_days)
        
        n_changed = (original_labels != relabeled).sum()
        n_flood_original = original_labels.sum()
        n_flood_new = relabeled.sum()
        
        all_tracks.append(tracks)
        all_masks.append(npz['tracks_masks'])
        all_labels_binary.append(relabeled)  # ← Use relabeled
        all_labels_count.append(npz['targets_labels_count'])
        
        if 'start_times' in npz:
            all_start_times.append(npz['start_times'])
        else:
            all_start_times.append(np.arange(n_samples, dtype=np.float64))
        
        all_station_ids.append(np.full(n_samples, station_id, dtype=np.int32))
        all_source_info.append(np.full(n_samples, station_name, dtype=object))
        
        print(f"    {station_name}: {n_samples:,} windows")
        print(f"      Original labels: {n_flood_original:,} flood ({100*n_flood_original/n_samples:.2f}%)")
        print(f"      Relabeled:       {n_flood_new:,} flood ({100*n_flood_new/n_samples:.2f}%)")
        if n_changed > 0:
            print(f"      Changed:         {n_changed:,} samples")
    
    if not all_tracks:
        raise ValueError("No data found in any directory!")
    
    merged_data = {
        'tracks': np.concatenate(all_tracks, axis=0),
        'tracks_masks': np.concatenate(all_masks, axis=0),
        'labels_binary': np.concatenate(all_labels_binary, axis=0),
        'targets_labels_count': np.concatenate(all_labels_count, axis=0),
        'start_times': np.concatenate(all_start_times, axis=0),
        'station_ids': np.concatenate(all_station_ids, axis=0),
        'source_info': np.concatenate(all_source_info, axis=0)
    }
    
    print(f"\n  Total samples: {len(merged_data['tracks']):,}")
    print(f"    Flood samples: {(merged_data['labels_binary'] == 1).sum():,} "
          f"({100*(merged_data['labels_binary'] == 1).mean():.2f}%)")
    print(f"    No-flood samples: {(merged_data['labels_binary'] == 0).sum():,} "
          f"({100*(merged_data['labels_binary'] == 0).mean():.2f}%)")
    
    if len(merged_data['tracks']) == 77739:
        print(f"  ✓ Matches official test set size (77,739)")
    else:
        print(f"  ⚠ Size mismatch: expected 77,739, got {len(merged_data['tracks']):,}")
    
    return merged_data

# ============================================================================
# METRICS & EVALUATION
# ============================================================================

def print_metrics(label: str, y_true: np.ndarray, y_prob: np.ndarray, y_pred: np.ndarray):
    """Print comprehensive evaluation metrics."""
    n_pos = y_true.sum()
    n_pred_pos = y_pred.sum()

    try:
        auc = roc_auc_score(y_true, y_prob)
    except Exception:
        auc = float('nan')

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)

    tp = ((y_true == 1) & (y_pred == 1)).sum()
    fp = ((y_true == 0) & (y_pred == 1)).sum()
    fn = ((y_true == 1) & (y_pred == 0)).sum()
    tn = ((y_true == 0) & (y_pred == 0)).sum()
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    pred_prob_mean = y_prob.mean()
    pred_prob_max = y_prob.max()
    pred_prob_min = y_prob.min()

    print(f"\n  [{label}]")
    print(f"    Samples: {len(y_true):,}")
    print(f"    True flood:  {n_pos:,} ({100*n_pos/len(y_true):.2f}%)")
    print(f"    Pred flood:  {n_pred_pos:,} ({100*n_pred_pos/len(y_true):.2f}%)")
    print(f"\n    Confusion Matrix:")
    print(f"      TP={tp:,}  FP={fp:,}")
    print(f"      FN={fn:,}  TN={tn:,}")
    print(f"\n    Prediction probabilities:")
    print(f"      Mean: {pred_prob_mean:.4f}")
    print(f"      Min:  {pred_prob_min:.4f}")
    print(f"      Max:  {pred_prob_max:.4f}")
    print(f"\n    Metrics:")
    print(f"      Precision: {precision:.4f}")
    print(f"      Recall:    {recall:.4f}")
    print(f"      F1-Score:  {f1:.4f}")
    print(f"      Accuracy:  {acc:.4f}")
    print(f"      AUC:       {auc:.4f}")
    print(f"      MCC:       {mcc:.4f}")


def find_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray):
    """Find optimal threshold to maximize F1-score."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    
    best_idx = np.argmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5
    
    return {
        'threshold': best_threshold,
        'precision': precision[best_idx],
        'recall': recall[best_idx],
        'f1': f1_scores[best_idx]
    }


def scan_regression_thresholds(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_flood_days: float = 14.0,
    count_steps: list = None,
) -> dict:
    """
    Scan binary decision thresholds for a regression model.

    y_prob = predicted_count / max_flood_days (in [0, 1]).
    Scans `count_steps` flood-day thresholds, converts each to a y_prob
    threshold, computes Precision / Recall / F1 / MCC, and returns the
    entry with the best F1.
    """
    if count_steps is None:
        count_steps = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]

    rows = []
    for ct in count_steps:
        pt = ct / max_flood_days
        yp = (y_prob >= pt).astype(int)
        tp = int(((y_true == 1) & (yp == 1)).sum())
        fp = int(((y_true == 0) & (yp == 1)).sum())
        fn = int(((y_true == 1) & (yp == 0)).sum())
        tn = int(((y_true == 0) & (yp == 0)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = f1_score(y_true, yp, zero_division=0)
        mcc  = matthews_corrcoef(y_true, yp)
        rows.append(dict(count_thr=ct, prob_thr=pt,
                         precision=prec, recall=rec, f1=f1, mcc=mcc,
                         tp=tp, fp=fp, fn=fn, tn=tn))

    best_f1  = max(rows, key=lambda r: r['f1'])
    best_mcc = max(rows, key=lambda r: r['mcc'])

    hdr = (f"  {'Days≥':>6}  {'y_prob≥':>8}  {'Precision':>10}  "
           f"{'Recall':>8}  {'F1':>7}  {'MCC':>7}  {'FP':>8}  {'FN':>8}")
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))
    for r in rows:
        markers = []
        if r is best_f1:  markers.append("← best F1")
        if r is best_mcc and r is not best_f1: markers.append("← best MCC")
        tag = "  " + ", ".join(markers) if markers else ""
        print(f"  {r['count_thr']:>6.1f}  {r['prob_thr']:>8.4f}  "
              f"{r['precision']:>10.4f}  {r['recall']:>8.4f}  "
              f"{r['f1']:>7.4f}  {r['mcc']:>7.4f}  "
              f"{r['fp']:>8,}  {r['fn']:>8,}{tag}")

    print(f"\n  Recommended (best F1):  count_threshold = {best_f1['count_thr']:.1f} day(s)  "
          f"→ y_prob ≥ {best_f1['prob_thr']:.4f}")
    print(f"  Recommended (best MCC): count_threshold = {best_mcc['count_thr']:.1f} day(s)  "
          f"→ y_prob ≥ {best_mcc['prob_thr']:.4f}")
    return best_f1


def print_breakdown_by_source(data: dict, y_prob: np.ndarray, y_pred: np.ndarray):
    """Print metrics breakdown by source (station or class)."""
    print("\n" + "=" * 80)
    print("BREAKDOWN BY SOURCE")
    print("=" * 80)
    
    sources = np.unique(data['source_info'])
    
    for source in sources:
        mask = data['source_info'] == source
        if mask.sum() > 0:
            print_metrics(
                f"{source}",
                data['labels_binary'][mask],
                y_prob[mask],
                y_pred[mask]
            )


# ============================================================================
# MAIN
# ============================================================================

def main():
    ap = argparse.ArgumentParser(
        description='Validate submission with flexible evaluation modes',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # PIPELINE mode (default) — exact replica of official server pipeline.
  # Features match the server; y_prob range will match [0.18, 0.86].
  python flooding_challenge/scripts/validate_submission.py
  python flooding_challenge/scripts/validate_submission.py --mode pipeline --breakdown

  # Pipeline with official y_test.csv labels (if available):
  python flooding_challenge/scripts/validate_submission.py --mode pipeline \\
      --y-test-csv /path/to/y_test.csv

  # Legacy NPZ-based modes (features differ from server — use for debugging only)
  python flooding_challenge/scripts/validate_submission.py --mode official --min-flood-days 1
  python flooding_challenge/scripts/validate_submission.py --mode balanced --min-flood-days 7
        """
    )
    ap.add_argument('--pkl', default=PKL_PATH, help='Path to model.pkl')
    ap.add_argument('--mode', choices=['pipeline', 'balanced', 'official'],
                   default='pipeline',
                   help='pipeline (default, matches server) | official (legacy NPZ) | balanced (legacy NPZ)')
    ap.add_argument('--mat-dir', default=MAT_DATA_PATH,
                   help='Directory containing the MAT files (pipeline mode)')
    ap.add_argument('--y-test-csv', default=Y_TEST_CSV,
                   help='Path to official y_test.csv (pipeline mode, optional)')
    ap.add_argument('--split', default=SPLIT, help='Split for legacy modes: test or val')
    ap.add_argument('--threshold', type=float, default=THRESHOLD,
                   help='Prediction threshold (default: 0.5)')
    ap.add_argument('--balance', action='store_true', default=True,
                   help='Balance classes in balanced mode (default: True)')
    ap.add_argument('--no-balance', dest='balance', action='store_false',
                   help='Skip class balancing in balanced mode')
    ap.add_argument('--seed', type=int, default=42,
                   help='Random seed for balanced sampling (default: 42)')
    ap.add_argument('--min-flood-days', type=int, default=1,
                   help='Min flood days for label=1 (pipeline computed labels, default: 1)')
    ap.add_argument('--output', default=None,
                   help='Save per-event CSV to this path')
    ap.add_argument('--optimize-threshold', action='store_true',
                   help='Find and report optimal threshold for F1-score')
    ap.add_argument('--breakdown', action='store_true',
                   help='Show per-source (station/class) breakdown')
    args = ap.parse_args()

    print("=" * 80)
    mode_labels = {'pipeline': 'PIPELINE', 'official': 'OFFICIAL (legacy NPZ)',
                   'balanced': 'BALANCED (legacy NPZ)'}
    mode_str = mode_labels.get(args.mode, args.mode.upper())
    if args.mode == 'pipeline':
        print(f"Submission Validation - {mode_str} MODE")
        print(f"  Pred Threshold: {args.threshold} | "
              f"Computed label threshold: min_flood_days={args.min_flood_days}")
        print(f"  (features built via model.py's build_feature_matrix — matches server)")
    else:
        balance_str = " (with balancing)" if (args.mode == 'balanced' and args.balance) else ""
        print(f"Submission Validation - {mode_str}{balance_str}")
        print(f"Split: {args.split} | Pred Threshold: {args.threshold} | "
              f"Label Threshold: min_flood_days={args.min_flood_days}")
        print(f"  WARNING: NPZ features differ from the official server pipeline.")
        print(f"           Use --mode pipeline for server-comparable results.")
    print("=" * 80)

    # Load model (reuses submission code from model.py)
    print(f"\nLoading model from: {args.pkl}")
    model, arch = load_model(args.pkl)
    task = arch['task']
    regression_mode = arch.get('regression_mode', 'unbinned')
    decision_threshold_days = arch.get('decision_threshold_days', 1.0)
    print(f"  Task:       {task}")
    print(f"  Parameters: {model.count_params():,}")
    with open(args.pkl, 'rb') as _f:
        meta = pickle.load(_f).get('metadata', {})
    if meta:
        print(f"  Metadata:")
        for k, v in meta.items():
            print(f"    {k}: {v}")

    # Load data based on mode
    if args.mode == 'pipeline':
        data = load_pipeline_data(
            mat_dir=args.mat_dir,
            min_exceedance_days=args.min_flood_days,
            y_test_csv=args.y_test_csv,
        )
    elif args.mode == 'balanced':
        data = load_balanced_data(
            BALANCED_DATA_DIRS,
            args.split,
            balance=args.balance,
            random_seed=args.seed,
            min_exceedance_days=args.min_flood_days
        )
    else:  # official (legacy NPZ)
        data = load_official_data(
            OFFICIAL_DATA_DIRS,
            args.split,
            min_exceedance_days=args.min_flood_days
        )

    # Run inference — for regression, y_prob is already calibrated so that
    # y_prob = 0.5 ↔ count = decision_threshold_days (stored in the pkl).
    # The standard 0.5 cut therefore reproduces the intended binary decision.
    print(f"\nRunning inference on {len(data['tracks']):,} samples...")
    pred_prob = run_inference(model, data['tracks'], task=task,
                              regression_mode=regression_mode,
                              decision_threshold_days=decision_threshold_days)
    effective_threshold = args.threshold   # 0.5 is correct for both tasks
    pred_label = (pred_prob >= effective_threshold).astype(int)

    # Get true labels
    true_label = data['labels_binary']
    true_count = data['targets_labels_count']

    # Overall metrics
    print("\n" + "=" * 80)
    print("OVERALL METRICS")
    print("=" * 80)
    print_metrics("OVERALL", true_label, pred_prob, pred_label)

    # Threshold optimization
    if args.optimize_threshold:
        print("\n" + "=" * 80)
        print("THRESHOLD OPTIMIZATION")
        print("=" * 80)

        current_f1 = f1_score(true_label, pred_label, zero_division=0)
        print(f"\nCurrent effective threshold: {effective_threshold:.4f}  "
              f"(F1 = {current_f1:.4f})\n")

        if task == 'regression':
            if regression_mode == 'binned':
                # Binned: y_prob = 1-P(bin0) ∈ [0,1] — direct probability.
                # Use PR curve to scan all unique thresholds for the true optimum.
                optimal = find_optimal_threshold(true_label, pred_prob)
                print(f"Optimal threshold: {optimal['threshold']:.4f}  "
                      f"(P={optimal['precision']:.4f}, R={optimal['recall']:.4f}, "
                      f"F1={optimal['f1']:.4f})")
                pred_label_opt = (pred_prob >= optimal['threshold']).astype(int)
                print_metrics("OVERALL (optimized threshold)",
                              true_label, pred_prob, pred_label_opt)
            else:
                # Unbinned: y_prob = count / (2*threshold_days) — scan count space.
                best = scan_regression_thresholds(true_label, pred_prob)
                pred_label_opt = (pred_prob >= best['prob_thr']).astype(int)
                print_metrics(f"OVERALL (count_thr={best['count_thr']:.1f} days, "
                              f"best F1)", true_label, pred_prob, pred_label_opt)
        else:
            # Classification: use precision-recall curve
            optimal = find_optimal_threshold(true_label, pred_prob)
            print(f"Optimal threshold ({optimal['threshold']:.4f}):")
            print(f"  Precision: {optimal['precision']:.4f}")
            print(f"  Recall:    {optimal['recall']:.4f}")
            print(f"  F1-Score:  {optimal['f1']:.4f}")
            pred_label_opt = (pred_prob >= optimal['threshold']).astype(int)
            print_metrics("OVERALL (Optimized Threshold)", true_label, pred_prob, pred_label_opt)

    # Breakdown by source
    if args.breakdown:
        print_breakdown_by_source(data, pred_prob, pred_label)

    # Build output DataFrame
    # true_count may be -1 in pipeline mode with official y_test.csv labels
    df = pd.DataFrame({
        'pred_prob':    pred_prob.round(4),
        'pred_label':   pred_label,
        'true_count':   true_count.astype(int),
        'true_label':   true_label,
        'start_time':   data['start_times'],
        'station_id':   data['station_ids'],
        'source':       data['source_info']
    })
    # In pipeline mode also include the window id for alignment with y_test.csv
    if args.mode == 'pipeline' and 'test_index' in data:
        df.insert(0, 'id', data['test_index']['id'].values)

    # Save CSV if requested
    if args.output:
        os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
        df.to_csv(args.output, index=False)
        print(f"\n✓ Saved: {args.output}  ({len(df):,} rows)")

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Mode:                {mode_str}")
    print(f"Label threshold:     min_flood_days >= {args.min_flood_days}")
    print(f"Total predictions:   {len(df):,}")

    match_official = len(df) == 77739
    print(f"Official expected:   77,739")
    print(f"Match:               {'✓ YES' if match_official else '✗ NO'}")

    print(f"\nKey metrics (against local labels):")
    print(f"  F1-Score:  {f1_score(true_label, pred_label, zero_division=0):.4f}")
    print(f"  Accuracy:  {accuracy_score(true_label, pred_label):.4f}")
    print(f"  MCC:       {matthews_corrcoef(true_label, pred_label):.4f}")

    if args.mode == 'pipeline':
        print(f"\n  y_prob range: [{pred_prob.min():.4f}, {pred_prob.max():.4f}]")
        print(f"  (server range was: [0.1803, 0.8639]  — compare to verify feature match)")

    print("\nDone.")


if __name__ == '__main__':
    main()