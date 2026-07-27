#!/usr/bin/env python
"""
Visualize data distributions: zero-biased vs selected tracks.

Usage:
    python scripts/visualize_data.py --config configs/foundation/foundation_model.yaml
    python scripts/visualize_data.py --config configs/foundation/foundation_model.yaml --no-parallel  # Disable parallel processing
"""

import argparse
import sys
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
import os

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import Config, parse_run_numbers
from src.data.downloader import ATLASDataDownloader
from src.data.sm_downloader import SMDataDownloader
from src.data.loader import ATLASDataLoader
from src.data.preprocessor import DataPreprocessor
from src.utils.physics import apply_preprocessing


def _get_truth_met_config(config):
    """Return first truth_met regression target config, or None if not configured."""
    regression_targets = getattr(config, 'regression_targets', None) or []
    return next((t for t in regression_targets if t.get('source') == 'truth_met'), None)


def _get_all_regression_targets(config):
    """Return list of all regression target configs."""
    return list(getattr(config, 'regression_targets', None) or [])


_JET_BRANCH_PREFIX = "AntiKt4TruthDressedWZJetsAux./AntiKt4TruthDressedWZJetsAux."
_LABEL_BRANCH = "AntiKt4TruthDressedWZJetsAuxDyn.HadronConeExclTruthLabelID"
_PT_BRANCH = _JET_BRANCH_PREFIX + "pt"
_LEADING_JET_SOURCES = ('leading_jet_pt', 'leading_jet_eta', 'leading_jet_phi', 'leading_jet_m')
_MEV_FEATURES = ('pt', 'm')


def _compute_batch_reg_values(batch, batch_size, all_reg_targets, batch_met, met_cfg):
    """Compute regression target values for each event in a batch.

    Returns dict {target_name: list_of_values_or_None}.
    Values are in physical units (GeV). NaN = missing/invalid.
    """
    result = {t['name']: None for t in all_reg_targets}
    for target in all_reg_targets:
        source = target.get('source')
        if source == 'truth_met':
            result[target['name']] = batch_met  # already GeV, may be None
        elif source in _LEADING_JET_SOURCES:
            feat = source.replace('leading_jet_', '')
            branch = _JET_BRANCH_PREFIX + feat
            arr = batch.get(branch)
            if arr is not None:
                vals = []
                for i in range(batch_size):
                    if len(arr[i]) > 0:
                        v = float(arr[i][0])
                        if feat in _MEV_FEATURES:
                            v /= 1000.0  # MeV → GeV
                        vals.append(v)
                    else:
                        vals.append(float('nan'))
                result[target['name']] = vals
        elif source == 'leading_jet_btag':
            label_arr = batch.get(_LABEL_BRANCH)
            if label_arr is not None:
                vals = []
                for i in range(batch_size):
                    if len(label_arr[i]) > 0:
                        vals.append(1.0 if int(label_arr[i][0]) == 5 else 0.0)
                    else:
                        vals.append(2.0)  # no jet
                result[target['name']] = vals
        elif source == 'branch':
            br = target.get('branch')
            if br and br in batch:
                result[target['name']] = [
                    float(batch[br][i][0]) if hasattr(batch[br][i], '__len__') and len(batch[br][i]) > 0
                    else float(batch[br][i])
                    for i in range(batch_size)
                ]
    return result


def _store_reg_values(storage, batch_reg_values, all_reg_targets, event_idx):
    """Append per-event regression values into storage dict (skipping NaN)."""
    for target in all_reg_targets:
        tname = target['name']
        vals = batch_reg_values.get(tname)
        if vals is not None and event_idx < len(vals):
            v = vals[event_idx]
            if not (isinstance(v, float) and np.isnan(v)):
                storage[tname].append(v)


def _extract_met_scalar(val):
    """Extract scalar float from possibly jagged branch value (take index 0 if vector)."""
    if hasattr(val, '__len__') and len(val) > 0:
        return float(val[0])
    return float(val)


def _preproc_formula(preproc: dict, feat: str) -> str:
    """Return a human-readable formula string for a preprocessing config dict.

    Supports both flat format (track features):
        {method: "log", add: 1.0, scale: 50.0, divisor: 3.0}
    and nested params format (regression targets):
        {method: "log", params: {add: 1.0, scale: 50.0, divisor: 3.0}}
    """
    method = preproc.get('method', 'none')
    # Support nested 'params' key (regression targets) or flat dict (track features)
    p = preproc.get('params', preproc)
    if method == 'none':
        return 'None'
    elif method == 'log':
        add = p.get('add', 1.0)
        scale = p.get('scale', 1.0)
        divisor = p.get('divisor', 1.0)
        numerator = f'log({add} + {feat}/{scale})' if scale != 1.0 else (
            f'log({add} + {feat})' if add != 0 else f'log({feat})')
        return f'{numerator} / {divisor}' if divisor != 1.0 else numerator
    elif method == 'arcsinh':
        divisor = p.get('divisor', 1.0)
        return f'arcsinh({feat}) / {divisor}' if divisor != 1.0 else f'arcsinh({feat})'
    elif method == 'tanh':
        return f'tanh({feat} / {p.get("scale", 50.0)})'
    elif method == 'linear_tanh':
        return f'{feat}/{p.get("a", 10.0)} + tanh({feat}/{p.get("b", 100.0)})'
    elif method == 'sqrt':
        return f'sqrt({feat})'
    elif method == 'scale':
        return f'{feat} / {p.get("divisor", 1.0)}'
    elif method == 'standardize':
        return f'({feat} - μ) / σ'
    elif method == 'minmax':
        return f'({feat} - min) / (max - min)'
    return method


def process_catalog(cat_path, branches, config_yaml_path, features, is_sm_mc=False, dsid=None):
    """
    Process a single catalog in parallel worker with array preallocation.

    Args:
        cat_path: Path to catalog ROOT file
        branches: List of branches to read
        config_yaml_path: Path to config YAML file
        features: List of track features
        is_sm_mc: Whether this is SM MC data (for event weight collection)
        dsid: DSID for SM MC data (optional)

    Returns:
        Dictionary with processed data for this catalog
    """
    from src.utils.config import Config
    from src.data.loader import ATLASDataLoader
    from src.data.preprocessor import DataPreprocessor

    # Load config from YAML in worker process
    config = Config.from_yaml(config_yaml_path)
    loader = ATLASDataLoader(batch_size=1000)
    preprocessor = DataPreprocessor(config)
    met_cfg = _get_truth_met_config(config)
    all_reg_targets = _get_all_regression_targets(config)

    # OPTIMIZATION: Use lists for collecting variable-length arrays
    # (still more efficient than nested defaultdicts with extend operations)
    catalog_data = {
        'raw': {feat: [] for feat in features},
        'zero_biased': {feat: [] for feat in features},
        'selected': {feat: [] for feat in features},
        'preprocessed': {feat: [] for feat in features},
        'track_counts_raw': [],
        'track_counts_zero': [],
        'track_counts_selected': [],
        'track_counts_preprocessed': [],
        'event_weights': [],  # For SM MC only
        'met_values': [],     # Truth MET [GeV] at preprocessed stage (if configured)
        'regression_values': {t['name']: [] for t in all_reg_targets},  # All regression targets
    }

    # Read event metadata ONCE for the entire file (SM MC only)
    if is_sm_mc and dsid:
        file_metadata = loader.read_event_metadata(cat_path, dsid=dsid, require_weights=True)
        all_weights = file_metadata.get('weights', [])
    else:
        all_weights = []

    # Process all events in this catalog
    global_event_idx = 0  # Track global event index across batches
    for batch in loader.read_catalog_events(cat_path, branches, config.event_limit, file_limit=None):
        batch_size = len(batch['InDetTrackParticlesAuxDyn.theta'])

        # Get weights for this batch
        if len(all_weights) > 0:
            batch_weights = all_weights[global_event_idx:global_event_idx + batch_size]
        else:
            batch_weights = []

        # Pre-compute truth MET per event in this batch (if configured)
        batch_met = None
        if met_cfg:
            mpx_arr = batch.get(met_cfg['mpx_branch'])
            mpy_arr = batch.get(met_cfg['mpy_branch'])
            if mpx_arr is not None and mpy_arr is not None:
                batch_met = [
                    np.sqrt(_extract_met_scalar(mpx_arr[i])**2 +
                            _extract_met_scalar(mpy_arr[i])**2) / 1000.0
                    for i in range(batch_size)
                ]

        # Pre-compute all regression target values per event
        batch_reg_values = _compute_batch_reg_values(
            batch, batch_size, all_reg_targets, batch_met, met_cfg)

        # OPTIMIZED: Process entire batch at once!
        batch_results = preprocessor.process_tracks_batch_all_stages(batch)

        for event_idx, all_stages in enumerate(batch_results):
            # Extract data from all stages
            raw_data, raw_length = all_stages['raw']
            zero_data, zero_length = all_stages['zero_biased']
            selected_data, selected_length = all_stages['selected']
            preprocessed_data, preprocessed_length = all_stages['preprocessed']

            # Skip events with no raw tracks
            if raw_length == 0:
                continue

            # Store event weight for SM MC
            if is_sm_mc and event_idx < len(batch_weights):
                catalog_data['event_weights'].append(batch_weights[event_idx])

            # Store RAW stage
            catalog_data['track_counts_raw'].append(raw_length)
            for i, feat in enumerate(features):
                catalog_data['raw'][feat].append(raw_data[:, i])

            # Skip if no tracks after cuts
            if zero_length == 0:
                continue

            # Store ZERO_BIASED stage
            catalog_data['track_counts_zero'].append(zero_length)
            for i, feat in enumerate(features):
                catalog_data['zero_biased'][feat].append(zero_data[:, i])

            # Store SELECTED stage
            catalog_data['track_counts_selected'].append(selected_length)
            for i, feat in enumerate(features):
                catalog_data['selected'][feat].append(selected_data[:, i])

            # Store PREPROCESSED stage
            catalog_data['track_counts_preprocessed'].append(preprocessed_length)
            for i, feat in enumerate(features):
                catalog_data['preprocessed'][feat].append(preprocessed_data[:, i])

            # Store truth MET (legacy, for backward compat)
            if batch_met is not None:
                catalog_data['met_values'].append(batch_met[event_idx])

            # Store all regression target values
            _store_reg_values(catalog_data['regression_values'],
                              batch_reg_values, all_reg_targets, event_idx)

        global_event_idx += batch_size

    return catalog_data


def load_and_process_data(config: Config, config_path: str = None,
                          use_parallel: bool = True, max_workers: int = None):
    """
    Load and process data using DataPreprocessor with optimizations.

    Optimizations:
    1. Single-pass processing: All 4 stages computed in one call
    2. Parallel catalog processing: Multiple catalogs processed simultaneously
    3. Preallocated storage: Efficient memory usage

    Args:
        config: Configuration object
        config_path: Path to config YAML file (needed for parallel processing)
        use_parallel: Whether to use parallel processing (default: True)
        max_workers: Number of parallel workers (default: CPU count)

    Environment variables:
        VISUALIZE_USE_THREADS: If set to "1", use ThreadPoolExecutor instead of
                              ProcessPoolExecutor (may avoid ROOT file locking issues)
    """
    # Auto-detect data mode
    is_sm_mc = hasattr(config, 'sm_mc_dsids') and config.sm_mc_dsids
    is_open_data = config.run_numbers or config.signal_keys

    print("Checking/downloading data...")

    if is_sm_mc:
        # SM MC mode: download via atlasopenmagic
        sm_downloader = SMDataDownloader(
            release=getattr(config, 'sm_mc_release', '2024r-pp'),
            data_dir=Path(config.data_path) / "sm_mc"
        )

        sm_data = sm_downloader.download_sm_dataset(
            dsids=config.sm_mc_dsids,
            skim=getattr(config, 'sm_mc_skim', ''),
            files_per_dsid=getattr(config, 'catalog_limit', None),
            events_per_dsid=getattr(config, 'events_per_dsid_limit', None),
            total_event_limit=getattr(config, 'event_limit', None),
            download_files=True
        )

        # Organize catalogs by DSID
        catalogs = {}
        for file_path, dsid in sm_data['files']:
            if dsid not in catalogs:
                catalogs[dsid] = []
            catalogs[dsid].append(file_path)

    elif is_open_data:
        # Open data mode: use existing downloader
        downloader = ATLASDataDownloader(config.data_path, num_workers=4)
        runs = parse_run_numbers(config.run_numbers)
        downloaded = downloader.download_dataset(runs, config.signal_keys, config.catalog_limit)

        # Organize catalogs
        catalogs = {
            'background': downloaded['background'],
            **{key: [] for key in (config.signal_keys or [])}
        }

        for signal_path in downloaded['signal']:
            for signal_key in config.signal_keys:
                if signal_key in signal_path.name:
                    catalogs[signal_key].append(signal_path)
                    break
    else:
        raise ValueError("No data source specified. Set run_numbers, signal_keys, or sm_mc_dsids in config.")

    # Branches needed
    branches = [
        "InDetTrackParticlesAuxDyn.theta", "InDetTrackParticlesAuxDyn.phi",
        "InDetTrackParticlesAuxDyn.qOverP", "InDetTrackParticlesAuxDyn.d0",
        "InDetTrackParticlesAuxDyn.z0", "InDetTrackParticlesAuxDyn.vz",
        "InDetTrackParticlesAuxDyn.chiSquared"
    ]

    # Add regression target branches if configured
    met_cfg = _get_truth_met_config(config)
    all_reg_targets = _get_all_regression_targets(config)
    for target in all_reg_targets:
        source = target.get('source')
        if source == 'truth_met':
            branches.append(target['mpx_branch'])
            branches.append(target['mpy_branch'])
        elif source in _LEADING_JET_SOURCES:
            feat = source.replace('leading_jet_', '')
            branches.append(_JET_BRANCH_PREFIX + feat)
        elif source == 'leading_jet_btag':
            branches.append(_LABEL_BRANCH)
        elif source == 'branch':
            branches.append(target['branch'])
    branches = list(set(branches))

    # Features after processing (use config)
    features = config.track_features

    # OPTIMIZATION: Initialize storage with proper dict structure (not defaultdict)
    data_by_type = {}

    # Determine number of workers
    if max_workers is None:
        max_workers = min(os.cpu_count() or 4, 8)  # Cap at 8 workers

    # Process each category
    for cat_type, cat_list in catalogs.items():
        if not cat_list:
            continue

        # Initialize storage for this category
        data_by_type[cat_type] = {
            'raw': {feat: [] for feat in features},
            'zero_biased': {feat: [] for feat in features},
            'selected': {feat: [] for feat in features},
            'preprocessed': {feat: [] for feat in features},
            'track_counts_raw': [],
            'track_counts_zero': [],
            'track_counts_selected': [],
            'track_counts_preprocessed': [],
            'event_weights': [],  # For SM MC only
            'met_values': [],     # Truth MET [GeV] (if configured)
            'regression_values': {t['name']: [] for t in all_reg_targets},  # All regression targets
        }

        print(f"\nProcessing {cat_type} ({len(cat_list)} catalogs)...")

        # WORKAROUND: Force sequential mode for zprime_tautau to avoid hang
        force_sequential = 'zprime_tautau' in cat_type.lower()
        if force_sequential:
            print(f"  Note: Using sequential mode for {cat_type} (workaround for parallel hang)")

        if use_parallel and len(cat_list) > 1 and not force_sequential:
            # PARALLEL PROCESSING
            # Check if we should use threads instead of processes (for ROOT compatibility)
            use_threads = os.environ.get('VISUALIZE_USE_THREADS', '0') == '1'
            executor_class = ThreadPoolExecutor if use_threads else ProcessPoolExecutor
            executor_name = "thread" if use_threads else "process"

            print(f"Using {max_workers} parallel workers ({executor_name}es)")

            with executor_class(max_workers=max_workers) as executor:
                # Submit all catalog processing jobs
                futures = {
                    executor.submit(process_catalog, cat, branches, config_path, features,
                                  is_sm_mc, cat_type if is_sm_mc else None): cat
                    for cat in cat_list
                }

                # Collect results as they complete with timeout
                try:
                    for future in tqdm(as_completed(futures, timeout=3600), total=len(cat_list)):
                        try:
                            catalog_data = future.result(timeout=60)

                            # Merge catalog data into main storage
                            for stage in ['raw', 'zero_biased', 'selected', 'preprocessed']:
                                for feat in features:
                                    data_by_type[cat_type][stage][feat].extend(catalog_data[stage][feat])

                            for count_key in ['track_counts_raw', 'track_counts_zero',
                                             'track_counts_selected', 'track_counts_preprocessed']:
                                data_by_type[cat_type][count_key].extend(catalog_data[count_key])

                            # Merge event weights (SM MC only)
                            if 'event_weights' in catalog_data and catalog_data['event_weights']:
                                data_by_type[cat_type]['event_weights'].extend(catalog_data['event_weights'])
                            # Merge truth MET values (if configured)
                            if 'met_values' in catalog_data and catalog_data['met_values']:
                                data_by_type[cat_type]['met_values'].extend(catalog_data['met_values'])
                            # Merge all regression target values
                            for tname, vals in catalog_data.get('regression_values', {}).items():
                                if tname in data_by_type[cat_type]['regression_values']:
                                    data_by_type[cat_type]['regression_values'][tname].extend(vals)
                        except Exception as e:
                            cat_path = futures[future]
                            print(f"\nError processing {cat_path}: {e}")
                            raise
                except TimeoutError:
                    print(f"\nTimeout waiting for parallel workers. Consider using --no-parallel or reducing --workers.")
                    raise
        else:
            # SEQUENTIAL PROCESSING (fallback or single catalog)
            loader = ATLASDataLoader(batch_size=1000)
            preprocessor = DataPreprocessor(config)

            for cat in tqdm(cat_list):
                # Read event metadata ONCE for the entire file (SM MC only)
                if is_sm_mc:
                    file_metadata = loader.read_event_metadata(cat, dsid=cat_type, require_weights=True)
                    all_weights = file_metadata.get('weights', [])
                else:
                    all_weights = []

                global_event_idx = 0  # Track global event index across batches
                for batch in loader.read_catalog_events(cat, branches, config.event_limit, file_limit=None):
                    batch_size = len(batch['InDetTrackParticlesAuxDyn.theta'])

                    # Get weights for this batch
                    if len(all_weights) > 0:
                        batch_weights = all_weights[global_event_idx:global_event_idx + batch_size]
                    else:
                        batch_weights = []

                    # Pre-compute truth MET per event (if configured)
                    batch_met = None
                    if met_cfg:
                        mpx_arr = batch.get(met_cfg['mpx_branch'])
                        mpy_arr = batch.get(met_cfg['mpy_branch'])
                        if mpx_arr is not None and mpy_arr is not None:
                            batch_met = [
                                np.sqrt(_extract_met_scalar(mpx_arr[i])**2 +
                                        _extract_met_scalar(mpy_arr[i])**2) / 1000.0
                                for i in range(batch_size)
                            ]

                    # Pre-compute all regression target values per event
                    batch_reg_values = _compute_batch_reg_values(
                        batch, batch_size, all_reg_targets, batch_met, met_cfg)

                    # OPTIMIZED: Process entire batch at once!
                    batch_results = preprocessor.process_tracks_batch_all_stages(batch)

                    for event_idx, all_stages in enumerate(batch_results):
                        raw_data, raw_length = all_stages['raw']
                        zero_data, zero_length = all_stages['zero_biased']
                        selected_data, selected_length = all_stages['selected']
                        preprocessed_data, preprocessed_length = all_stages['preprocessed']

                        if raw_length == 0:
                            continue

                        # Store event weight for SM MC
                        if is_sm_mc and event_idx < len(batch_weights):
                            data_by_type[cat_type]['event_weights'].append(batch_weights[event_idx])

                        data_by_type[cat_type]['track_counts_raw'].append(raw_length)
                        for i, feat in enumerate(features):
                            data_by_type[cat_type]['raw'][feat].append(raw_data[:, i])

                        if zero_length == 0:
                            continue

                        data_by_type[cat_type]['track_counts_zero'].append(zero_length)
                        for i, feat in enumerate(features):
                            data_by_type[cat_type]['zero_biased'][feat].append(zero_data[:, i])

                        data_by_type[cat_type]['track_counts_selected'].append(selected_length)
                        for i, feat in enumerate(features):
                            data_by_type[cat_type]['selected'][feat].append(selected_data[:, i])

                        data_by_type[cat_type]['track_counts_preprocessed'].append(preprocessed_length)
                        for i, feat in enumerate(features):
                            data_by_type[cat_type]['preprocessed'][feat].append(preprocessed_data[:, i])

                        # Store truth MET (legacy, for backward compat)
                        if batch_met is not None:
                            data_by_type[cat_type]['met_values'].append(batch_met[event_idx])

                        # Store all regression target values
                        _store_reg_values(data_by_type[cat_type]['regression_values'],
                                          batch_reg_values, all_reg_targets, event_idx)

                # Update global event index for next batch
                global_event_idx += batch_size

    return data_by_type, features, is_sm_mc


def plot_histogram_with_edge(ax, values, label, bins=50, alpha_fill=0.3, alpha_edge=1.0):
    """
    Plot histogram with matching edge line for better visibility.

    Edge color is derived from fill color but darker and fully opaque.
    """
    # Plot histogram and get the color used
    counts, bin_edges, patches = ax.hist(values, bins=bins, alpha=alpha_fill,
                                         label=label, density=False)

    # Get the face color from the histogram patches
    face_color = patches[0].get_facecolor()

    # Convert RGBA to RGB and darken (multiply by 0.7 for darker shade)
    edge_color = (face_color[0] * 0.7, face_color[1] * 0.7, face_color[2] * 0.7)

    # Plot edge line with matching but darker color
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    ax.plot(bin_centers, counts, color=edge_color, linewidth=1.5, alpha=alpha_edge)


def create_info_table(ax, config, features):
    """
    Create information table showing cuts and preprocessing transformations.
    """
    ax.axis('off')

    # Build table data: [Section, Feature, Operation]
    table_data = []
    table_data.append(['Section', 'Feature', 'Operation'])

    # Add cuts section
    if config.track_cuts:
        for i, cut in enumerate(config.track_cuts):
            feat_name = cut.feature.split('.')[-1]
            if cut.min is not None and cut.max is not None:
                cut_str = f'{cut.min} ≤ {feat_name} ≤ {cut.max}'
            elif cut.min is not None:
                cut_str = f'{feat_name} ≥ {cut.min}'
            elif cut.max is not None:
                cut_str = f'{feat_name} ≤ {cut.max}'
            else:
                cut_str = 'No constraint'
            section = 'Cuts' if i == 0 else ''
            table_data.append([section, feat_name, cut_str])

    # Add selection section
    if config.max_tracks:
        table_data.append(['Selection', 'Top-N', f'{config.max_tracks} leading {config.sort_by}'])

    # Add preprocessing section (track features)
    if config.track_preprocessing:
        preproc_count = 0
        for feat in features:
            if feat in config.track_preprocessing:
                transform = _preproc_formula(config.track_preprocessing[feat], feat)
                section = 'Preprocessing' if preproc_count == 0 else ''
                table_data.append([section, feat, transform])
                preproc_count += 1

    # Add regression targets section (e.g., truth MET)
    regression_targets = getattr(config, 'regression_targets', None) or []
    for i, target in enumerate(regression_targets):
        preproc = target.get('preprocessing')
        transform = _preproc_formula(preproc, target['name']) if preproc else 'None'
        section = 'Targets' if i == 0 else ''
        table_data.append([section, target['name'], transform])

    # Create table
    section_labels = {'Cuts', 'Selection', 'Preprocessing', 'Targets'}
    table = ax.table(cellText=table_data, cellLoc='left',
                   loc='upper center', colWidths=[0.32, 0.20, 0.40],
                   bbox=[0.05, 0.1, 0.9, 0.75])
    table.auto_set_font_size(False)
    table.set_fontsize(10)

    # Style header row
    for i in range(3):
        cell = table[(0, i)]
        cell.set_facecolor('#4CAF50')
        cell.set_text_props(weight='bold', color='white', fontsize=11)
        cell.set_height(0.08)

    # Style cells
    for i in range(1, len(table_data)):
        for j in range(3):
            cell = table[(i, j)]
            cell.set_height(0.06)
            if j == 0 and table_data[i][0] in section_labels:
                cell.set_facecolor('#2196F3')
                cell.set_text_props(weight='bold', color='white', fontsize=10)
            else:
                cell.set_facecolor('#FFFFFF' if i % 2 == 1 else '#F5F5F5')

    ax.text(0.5, 0.95, 'Processing Pipeline', transform=ax.transAxes,
            fontsize=14, fontweight='bold', ha='center', va='top')


def save_config_and_stats(data_by_type, features, config, save_dir):
    """
    Save configuration and raw data statistics to a text file.

    Records:
    - Cuts applied
    - Preprocessing settings
    - Raw data statistics (min/max for each feature)

    Args:
        data_by_type: Dictionary with processed data
        features: List of track features
        config: Configuration object
        save_dir: Directory to save the file
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    output_file = save_dir / "visualization_config_and_stats.txt"

    with open(output_file, 'w') as f:
        f.write("="*80 + "\n")
        f.write("VISUALIZATION CONFIGURATION AND STATISTICS\n")
        f.write("="*80 + "\n\n")

        # Section 1: Cuts Applied
        f.write("1. CUTS APPLIED\n")
        f.write("-"*80 + "\n")
        if config.track_cuts:
            for cut in config.track_cuts:
                feat_name = cut.feature.split('.')[-1]
                if cut.min is not None and cut.max is not None:
                    f.write(f"  {feat_name}: {cut.min} ≤ {feat_name} ≤ {cut.max}\n")
                elif cut.min is not None:
                    f.write(f"  {feat_name}: {feat_name} ≥ {cut.min}\n")
                elif cut.max is not None:
                    f.write(f"  {feat_name}: {feat_name} ≤ {cut.max}\n")
        else:
            f.write("  No cuts applied\n")

        # Selection criteria
        if config.max_tracks:
            f.write(f"\n  Selection: Top-{config.max_tracks} leading {config.sort_by} tracks\n")
        f.write("\n")

        # Section 2: Preprocessing Settings
        f.write("2. PREPROCESSING SETTINGS\n")
        f.write("-"*80 + "\n")
        if config.track_preprocessing:
            for feat in features:
                if feat in config.track_preprocessing:
                    preproc = config.track_preprocessing[feat]
                    method = preproc.get('method', 'none')
                    f.write(f"  {feat}:\n")
                    f.write(f"    Method: {method}\n")

                    # Add method-specific parameters
                    if method == 'log':
                        add = preproc.get('add', 1.0)
                        scale = preproc.get('scale', 1.0)
                        divisor = preproc.get('divisor', 1.0)
                        f.write(f"    Formula: log({add} + x/{scale}) / {divisor}\n")
                        f.write(f"    Parameters: add={add}, scale={scale}, divisor={divisor}\n")
                    elif method == 'arcsinh':
                        divisor = preproc.get('divisor', 1.0)
                        f.write(f"    Formula: arcsinh(x) / {divisor}\n")
                        f.write(f"    Parameters: divisor={divisor}\n")
                    elif method == 'tanh':
                        scale = preproc.get('scale', 50.0)
                        f.write(f"    Formula: tanh(x / {scale})\n")
                        f.write(f"    Parameters: scale={scale}\n")
                    elif method == 'linear_tanh':
                        a = preproc.get('a', 10.0)
                        b = preproc.get('b', 100.0)
                        f.write(f"    Formula: x/{a} + tanh(x/{b})\n")
                        f.write(f"    Parameters: a={a}, b={b}\n")
                    elif method == 'scale':
                        divisor = preproc.get('divisor', 1.0)
                        f.write(f"    Formula: x / {divisor}\n")
                        f.write(f"    Parameters: divisor={divisor}\n")
                    elif method == 'sqrt':
                        f.write(f"    Formula: sqrt(x)\n")
                    elif method == 'standardize':
                        f.write(f"    Formula: (x - μ) / σ\n")
                    elif method == 'minmax':
                        f.write(f"    Formula: (x - min) / (max - min)\n")
                else:
                    f.write(f"  {feat}: No preprocessing\n")
        else:
            f.write("  No preprocessing applied\n")
        f.write("\n")

        # Section 3: Raw Data Statistics (before any processing)
        f.write("3. RAW DATA STATISTICS (Before Cuts and Preprocessing)\n")
        f.write("-"*80 + "\n")

        for feat in features:
            f.write(f"\n  Feature: {feat}\n")

            # Collect all raw data for this feature across all categories
            all_raw_values = []
            for cat_type in data_by_type.keys():
                if feat in data_by_type[cat_type]['raw']:
                    raw_data = data_by_type[cat_type]['raw'][feat]
                    if isinstance(raw_data, list):
                        # List of arrays - flatten each array and collect
                        for arr in raw_data:
                            if isinstance(arr, np.ndarray) and arr.size > 0:
                                all_raw_values.extend(arr.flatten())
                    elif isinstance(raw_data, np.ndarray) and raw_data.size > 0:
                        # Single array - flatten directly
                        all_raw_values.extend(raw_data.flatten())

            if all_raw_values:
                # Convert to numpy array (now all elements are scalars)
                all_raw_values = np.array(all_raw_values, dtype=np.float64)
                # Remove NaN and Inf values for statistics
                valid_values = all_raw_values[np.isfinite(all_raw_values)]

                if len(valid_values) > 0:
                    f.write(f"    Min:    {valid_values.min():.6e}\n")
                    f.write(f"    Max:    {valid_values.max():.6e}\n")
                    f.write(f"    Mean:   {valid_values.mean():.6e}\n")
                    f.write(f"    Median: {np.median(valid_values):.6e}\n")
                    f.write(f"    Std:    {valid_values.std():.6e}\n")
                    f.write(f"    Total tracks: {len(valid_values):,}\n")
                else:
                    f.write(f"    No valid data (all NaN/Inf)\n")
            else:
                f.write(f"    No data available\n")

        f.write("\n" + "="*80 + "\n")
        f.write("END OF CONFIGURATION AND STATISTICS\n")
        f.write("="*80 + "\n")

    print(f"Configuration and statistics saved to: {output_file}")


def plot_distributions(data_by_type, features, config, save_dir, is_sm_mc=False):
    """
    Generate comparison plots: zero-biased vs selected.

    Improvements:
    - Increased transparency (alpha=0.4 for histogram, 0.8 for edge)
    - Event counts in subtitle
    - Track counts in legend
    - Event weights distribution (SM MC only)
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Concatenate stored arrays for plotting (convert list of arrays to single array)
    for cat_type in data_by_type.keys():
        for data_key in ['raw', 'zero_biased', 'selected', 'preprocessed']:
            for feat in features:
                if data_by_type[cat_type][data_key][feat]:
                    data_by_type[cat_type][data_key][feat] = np.concatenate(
                        data_by_type[cat_type][data_key][feat]
                    )

    plot_configs = [
        ('raw', 'Raw Data (No Processing)', 'raw_distributions.png'),
        ('zero_biased', 'Zero-Biased (After Cuts, Before Selection)', 'zero_biased_distributions.png'),
        ('selected', f'Top-{config.max_tracks} Leading pT Tracks', 'selected_tracks_distributions.png'),
        ('preprocessed', f'Preprocessed Top-{config.max_tracks} Tracks (Model Input)', 'preprocessed_distributions.png'),
    ]

    # Get regression target configs for formula building in preprocessed plot
    met_target_cfg = _get_truth_met_config(config)
    all_reg_targets_plot = _get_all_regression_targets(config)

    # Which regression targets have data collected?
    def _has_reg_data(tname):
        return any(len(data_by_type[cat].get('regression_values', {}).get(tname, [])) > 0
                   for cat in data_by_type)

    for data_key, plot_title, filename in plot_configs:
        # Grid size
        num_features = len(features)
        num_plots = num_features + 1  # +1 for track counts
        if is_sm_mc:
            num_plots += 1  # +1 for event weights
        # Regression targets shown in 'selected' (physical scale) and 'preprocessed' (transformed)
        active_reg_targets = [t for t in all_reg_targets_plot
                              if _has_reg_data(t['name']) and data_key in ('selected', 'preprocessed')]
        num_plots += len(active_reg_targets)
        # Legacy: also show met_values for backward compat if regression_values not populated
        has_met_data = any(len(data_by_type[cat].get('met_values', [])) > 0
                           for cat in data_by_type)
        show_met_legacy = (has_met_data and not active_reg_targets
                           and data_key in ('selected', 'preprocessed'))
        ncols = 4
        nrows = (num_plots + ncols - 1) // ncols

        fig, axes = plt.subplots(nrows, ncols, figsize=(20, 5 * nrows))
        axes = axes.flatten()

        # Determine track count key
        track_count_keys = {
            'raw': 'track_counts_raw',
            'zero_biased': 'track_counts_zero',
            'selected': 'track_counts_selected',
            'preprocessed': 'track_counts_preprocessed'
        }
        track_count_key = track_count_keys[data_key]

        # Collect event statistics for subtitle
        event_stats = {cat: len(data_by_type[cat][track_count_key])
                      for cat in data_by_type.keys()}

        # Create subtitle with event counts
        event_count_str = " | ".join([f"{k}: {v:,} events" for k, v in event_stats.items()])

        # Plot each feature
        for idx, feat in enumerate(features):
            ax = axes[idx]

            for cat_type, cat_data in data_by_type.items():
                values = cat_data[data_key][feat]
                if len(values) > 0:
                    values = np.array(values)
                    label = f"{cat_type} ({len(values):,} tracks)"
                    plot_histogram_with_edge(ax, values, label)

            # Determine xlabel and subplot_title based on plot type
            if data_key == 'preprocessed' and feat in config.track_preprocessing:
                formula = _preproc_formula(config.track_preprocessing[feat], feat)
                xlabel = formula
                subplot_title = formula
            elif feat == 'pt':
                xlabel = 'pt [GeV]'
                subplot_title = feat
            else:
                xlabel = feat
                subplot_title = feat

            ax.set_xlabel(xlabel, fontsize=11)
            ax.set_ylabel('Counts (log scale)', fontsize=11)
            ax.set_yscale('log')
            ax.set_title(subplot_title, fontsize=12, fontweight='bold')
            ax.legend(fontsize=8, loc='best')
            ax.grid(True, alpha=0.3)

        # Track count distribution
        ax_tracks = axes[num_features]

        for cat_type, cat_data in data_by_type.items():
            counts = cat_data[track_count_key]
            if len(counts) > 0:
                label = f"{cat_type} ({len(counts):,} events)"
                plot_histogram_with_edge(ax_tracks, counts, label, bins=30)

        ax_tracks.set_xlabel('Tracks per Event', fontsize=11)
        ax_tracks.set_ylabel('Number of Events (log scale)', fontsize=11)
        ax_tracks.set_yscale('log')
        ax_tracks.set_title('Track Count Distribution', fontsize=12, fontweight='bold')
        ax_tracks.legend(fontsize=8, loc='best')
        ax_tracks.grid(True, alpha=0.3)

        # Event weights distribution (SM MC only)
        if is_sm_mc:
            ax_weights = axes[num_features + 1]

            for cat_type, cat_data in data_by_type.items():
                weights = cat_data.get('event_weights', [])
                if len(weights) > 0:
                    label = f"{cat_type} ({len(weights):,} events)"
                    plot_histogram_with_edge(ax_weights, weights, label, bins=50)

            ax_weights.set_xlabel('Event Weight', fontsize=11)
            ax_weights.set_ylabel('Number of Events (log scale)', fontsize=11)
            ax_weights.set_yscale('log')
            ax_weights.set_title('Event Weight Distribution', fontsize=12, fontweight='bold')
            ax_weights.legend(fontsize=8, loc='best')
            ax_weights.grid(True, alpha=0.3)

        # Regression target subplots (physical scale for 'selected', transformed for 'preprocessed')
        reg_plot_start_idx = num_features + (2 if is_sm_mc else 1)

        # Legacy met_values fallback
        if show_met_legacy:
            ax_met = axes[reg_plot_start_idx]
            for cat_type, cat_data in data_by_type.items():
                raw_met = np.array(cat_data.get('met_values', []))
                if len(raw_met) == 0:
                    continue
                if data_key == 'preprocessed' and met_target_cfg:
                    preproc = met_target_cfg.get('preprocessing')
                    plot_vals = (apply_preprocessing(raw_met, preproc['method'],
                                                     **preproc.get('params', {}))
                                 if preproc else raw_met)
                else:
                    plot_vals = raw_met
                label = f"{cat_type} ({len(plot_vals):,} events)"
                plot_histogram_with_edge(ax_met, plot_vals, label, bins=60)
            if data_key == 'preprocessed' and met_target_cfg:
                preproc = met_target_cfg.get('preprocessing')
                xlabel = (_preproc_formula(preproc, 'MET') if preproc else 'Truth MET [GeV]')
                title = 'Truth MET (model target, log-scaled)'
            else:
                xlabel = 'Truth MET [GeV]'
                title = 'Truth MET Distribution (physical scale)'
            ax_met.set_xlabel(xlabel, fontsize=11)
            ax_met.set_ylabel('Number of Events (log scale)', fontsize=11)
            ax_met.set_yscale('log')
            ax_met.set_title(title, fontsize=12, fontweight='bold')
            ax_met.legend(fontsize=8, loc='best')
            ax_met.grid(True, alpha=0.3)

        # Plot each active regression target
        for rel_idx, target in enumerate(active_reg_targets):
            ax_reg = axes[reg_plot_start_idx + rel_idx]
            tname = target['name']
            for cat_type, cat_data in data_by_type.items():
                raw_vals = np.array(cat_data.get('regression_values', {}).get(tname, []))
                if len(raw_vals) == 0:
                    continue
                if data_key == 'preprocessed':
                    preproc = target.get('preprocessing')
                    if preproc:
                        plot_vals = apply_preprocessing(raw_vals, preproc['method'],
                                                        **preproc.get('params', {}))
                    else:
                        plot_vals = raw_vals
                else:
                    plot_vals = raw_vals  # physical scale for 'selected'
                label = f"{cat_type} ({len(plot_vals):,} events)"
                plot_histogram_with_edge(ax_reg, plot_vals, label, bins=60)

            if data_key == 'preprocessed':
                preproc = target.get('preprocessing')
                xlabel = (_preproc_formula(preproc, tname) if preproc else f'{tname} [GeV]')
                title = f'{tname} (model target, transformed)'
            else:
                xlabel = f'{tname} [GeV]'
                title = f'{tname} Distribution (physical scale)'
            ax_reg.set_xlabel(xlabel, fontsize=11)
            ax_reg.set_ylabel('Number of Events (log scale)', fontsize=11)
            ax_reg.set_yscale('log')
            ax_reg.set_title(title, fontsize=12, fontweight='bold')
            ax_reg.legend(fontsize=8, loc='best')
            ax_reg.grid(True, alpha=0.3)

        # Hide unused subplots; add info table in preprocessed figure
        start_idx = reg_plot_start_idx + len(active_reg_targets) + (1 if show_met_legacy else 0)
        for idx in range(start_idx, len(axes)):
            ax = axes[idx]
            if data_key == 'preprocessed' and idx == start_idx:
                create_info_table(ax, config, features)
            else:
                ax.axis('off')

        # Title and subtitle (same font style, two lines)
        plt.suptitle(f"{plot_title}\n{event_count_str}", fontsize=16, fontweight='bold', y=0.995)

        plt.tight_layout(rect=[0, 0, 1, 0.95])

        save_path = save_dir / filename
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved: {save_path}")
        plt.close()


def main():
    parser = argparse.ArgumentParser(description="Visualize ATLAS data distributions")
    parser.add_argument('--config', type=str, required=True, help='Path to config YAML')
    parser.add_argument('--no-parallel', action='store_true',
                       help='Disable parallel processing (use sequential mode)')
    parser.add_argument('--workers', type=int, default=None,
                       help='Number of parallel workers (default: auto)')
    args = parser.parse_args()

    # Load config
    config = Config.from_yaml(args.config)
    print(f"Config: {config.name}\n")

    # Load and process data with optimizations
    use_parallel = not args.no_parallel
    print(f"Processing mode: {'Parallel' if use_parallel else 'Sequential'}")

    data_by_type, features, is_sm_mc = load_and_process_data(
        config,
        config_path=args.config,
        use_parallel=use_parallel,
        max_workers=args.workers
    )

    # Generate plots - save under runs/{config_name}/plots/
    print("\nGenerating plots...")
    checkpoint_dir = getattr(config, 'checkpoint_dir', 'runs')
    save_dir = Path(checkpoint_dir) / config.name / "plots"

    # Save configuration and statistics
    print("\nSaving configuration and statistics...")
    save_config_and_stats(data_by_type, features, config, save_dir)

    # Generate plots
    plot_distributions(data_by_type, features, config, save_dir, is_sm_mc)

    print(f"\nDone! Plots and config saved to {save_dir}")


if __name__ == "__main__":
    main()
