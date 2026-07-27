#!/usr/bin/env python
"""
Data preparation pipeline: download → load → preprocess → save.

Usage:
    python scripts/prepare_data.py --config configs/foundation/foundation_model.yaml
    python scripts/prepare_data.py --config configs/foundation/foundation_model.yaml --no-parallel  # Disable parallel processing
    python scripts/prepare_data.py --config configs/foundation/foundation_model.yaml --workers 16   # Custom worker count
"""

import argparse
import sys
import numpy as np
import json
from pathlib import Path
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor, as_completed
import os

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.config import Config, parse_run_numbers
from src.data.downloader import ATLASDataDownloader
from src.data.loader import ATLASDataLoader
from src.data.preprocessor import DataPreprocessor


def get_branches(config: Config) -> list:
    """Get required branches from config."""
    branches = []
    if config.track_features:
        branches.extend([
            "InDetTrackParticlesAuxDyn.theta", "InDetTrackParticlesAuxDyn.phi",
            "InDetTrackParticlesAuxDyn.qOverP", "InDetTrackParticlesAuxDyn.d0",
            "InDetTrackParticlesAuxDyn.z0", "InDetTrackParticlesAuxDyn.vz",
            "InDetTrackParticlesAuxDyn.chiSquared"
        ])
    if config.jet_features:
        for f in ["pt", "eta", "phi", "m"]:
            branches.append(f"AnalysisJetsAuxDyn.{f}")
    if config.electron_features:
        for f in ["pt", "eta", "phi"]:
            branches.append(f"AnalysisElectronsAuxDyn.{f}")

    # Add regression target branches
    regression_targets = getattr(config, 'regression_targets', None)
    if regression_targets:
        for target in regression_targets:
            source = target.get('source', '')
            if source == 'branch':
                branches.append(target['branch'])
            elif source == 'truth_met':
                branches.append(target['mpx_branch'])
                branches.append(target['mpy_branch'])
            elif source in _LEADING_JET_KINEMATICS:
                feat = source.replace('leading_jet_', '')
                branches.append(_JET_BRANCH_PREFIX + feat)
            elif source == 'leading_jet_btag':
                branches.append(_LABEL_BRANCH)

    return list(set(branches))


# ── Branch constants for leading-jet target extraction ──
_JET_BRANCH_PREFIX = "AntiKt4TruthDressedWZJetsAux./AntiKt4TruthDressedWZJetsAux."
_LABEL_BRANCH = "AntiKt4TruthDressedWZJetsAuxDyn.HadronConeExclTruthLabelID"
_LEADING_JET_KINEMATICS = ('leading_jet_pt', 'leading_jet_eta', 'leading_jet_phi', 'leading_jet_m')
_MEV_FEATURES = ('pt', 'm')  # branches stored in MeV, need /1000 → GeV


def _extract_regression_targets(regression_targets_cfg, valid_with_orig_idx, batch):
    """Extract per-event regression targets from a processed batch.

    Mutates each event's regression_targets dict in-place.
    Supports sources: branch, truth_met, leading_jet_{pt,eta,phi,m}, leading_jet_btag.
    """
    if not regression_targets_cfg:
        return

    branch_targets = [t for t in regression_targets_cfg if t.get('source') == 'branch']
    met_targets = [t for t in regression_targets_cfg if t.get('source') == 'truth_met']
    jet_kin_targets = [t for t in regression_targets_cfg if t.get('source') in _LEADING_JET_KINEMATICS]
    jet_btag_targets = [t for t in regression_targets_cfg if t.get('source') == 'leading_jet_btag']

    if not (branch_targets or met_targets or jet_kin_targets or jet_btag_targets):
        return

    for orig_idx, event in valid_with_orig_idx:
        if event.regression_targets is None:
            event.regression_targets = {}

        # Branch targets (generic)
        for target in branch_targets:
            branch_name = target['branch']
            if branch_name in batch:
                raw_val = batch[branch_name][orig_idx]
                if hasattr(raw_val, '__len__') and len(raw_val) > 0:
                    raw_val = float(raw_val[0])
                else:
                    raw_val = float(raw_val)
                event.regression_targets[target['name']] = raw_val

        # MET targets
        for target in met_targets:
            mpx_branch = target['mpx_branch']
            mpy_branch = target['mpy_branch']
            element_index = target.get('element_index', 0)
            if mpx_branch in batch and mpy_branch in batch:
                mpx = batch[mpx_branch][orig_idx]
                mpy = batch[mpy_branch][orig_idx]
                mpx = float(mpx[element_index]) if hasattr(mpx, '__len__') and len(mpx) > element_index else float(mpx)
                mpy = float(mpy[element_index]) if hasattr(mpy, '__len__') and len(mpy) > element_index else float(mpy)
                event.regression_targets[target['name']] = np.sqrt(mpx**2 + mpy**2) / 1000.0

        # Leading jet kinematics (pt, eta, phi, m)
        for target in jet_kin_targets:
            feat = target['source'].replace('leading_jet_', '')
            branch = _JET_BRANCH_PREFIX + feat
            if branch in batch:
                vals = batch[branch][orig_idx]
                if len(vals) > 0:
                    val = float(vals[0])
                    if feat in _MEV_FEATURES:
                        val /= 1000.0  # MeV → GeV
                    if feat == 'm':
                        val = max(val, 0.0)  # clip negative mass (numerical artifact)
                else:
                    val = 0.0
                event.regression_targets[target['name']] = val

        # Leading jet b-tag
        for target in jet_btag_targets:
            if _LABEL_BRANCH in batch:
                labels = batch[_LABEL_BRANCH][orig_idx]
                if len(labels) > 0:
                    btag_class = 1 if int(labels[0]) == 5 else 0
                else:
                    btag_class = 2  # no jet in event
                event.regression_targets[target['name']] = float(btag_class)


def process_catalog(catalog_path, branches, config_path, event_limit, file_limit, dsid=None, is_sm_mc=False):
    """
    Process a single catalog file (for parallel execution).

    Args:
        catalog_path: Path to catalog JSON file or ROOT file URL
        branches: List of branch names to read
        config_path: Path to config file (to recreate Config object)
        event_limit: Max events per file
        file_limit: Max files per catalog
        dsid: Dataset ID (for SM MC)
        is_sm_mc: Whether this is SM MC data

    Returns:
        List of processed events
    """
    # Recreate config and preprocessor (each process needs its own)
    config = Config.from_yaml(config_path)
    loader = ATLASDataLoader(batch_size=1000)
    preprocessor = DataPreprocessor(config)

    # Read event metadata ONCE for the entire file (SM MC only)
    if is_sm_mc and dsid:
        try:
            file_metadata = loader.read_event_metadata(catalog_path, dsid, require_weights=True)
            all_weights = file_metadata.get('weights', [])
            all_event_numbers = file_metadata.get('event_numbers', [])
        except Exception as e:
            print(f"Warning: Failed to read metadata for {catalog_path}: {e}")
            all_weights = []
            all_event_numbers = []
    else:
        all_weights = []
        all_event_numbers = []

    events = []
    global_event_idx = 0  # Track global event index across batches

    for batch in loader.read_catalog_events(catalog_path, branches, event_limit, file_limit):
        batch_size = len(batch['InDetTrackParticlesAuxDyn.theta'])

        # Slice metadata for this batch
        if len(all_weights) > 0:
            batch_metadata = {
                'weights': all_weights[global_event_idx:global_event_idx + batch_size],
                'event_numbers': all_event_numbers[global_event_idx:global_event_idx + batch_size],
                'dsid': dsid
            }
            processed = preprocessor.process_batch_with_metadata(batch, batch_metadata)
        else:
            processed = preprocessor.process_batch(batch)

        # Track original batch indices so branch targets map to the correct event
        valid_with_orig_idx = [(i, e) for i, e in enumerate(processed)
                               if e.tracks is not None or e.jets is not None or e.electrons is not None]
        valid = [e for _, e in valid_with_orig_idx]

        # Extract regression targets
        _extract_regression_targets(
            getattr(config, 'regression_targets', None), valid_with_orig_idx, batch)

        events.extend(valid)

        # Update global event index
        global_event_idx += batch_size

    return events


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--skip-download', action='store_true')
    parser.add_argument('--skip-plots', action='store_true')
    parser.add_argument('--no-parallel', action='store_true', help='Disable parallel processing')
    parser.add_argument('--workers', type=int, default=None, help='Number of parallel workers (default: auto)')
    args = parser.parse_args()

    # Load config
    config = Config.from_yaml(args.config)
    print(f"\n{'='*80}\nConfig: {config.name}\n{'='*80}\n")

    # Auto-detect data mode
    is_sm_mc = hasattr(config, 'sm_mc_dsids') and config.sm_mc_dsids
    is_open_data = config.run_numbers or config.signal_keys

    if is_sm_mc:
        print("Mode: SM MC")
    elif is_open_data:
        print("Mode: ATLAS Open Data")
    else:
        raise ValueError("No data source specified (need sm_mc_dsids OR run_numbers/signal_keys)")

    # Initialize
    loader = ATLASDataLoader(batch_size=1000)
    preprocessor = DataPreprocessor(config)

    # Download / prepare file list
    file_list = []  # List of (file_path, dsid) tuples
    dsid_metadata = {}  # DSID-level metadata

    if is_sm_mc:
        # SM MC download
        if not args.skip_download:
            print("\nDOWNLOADING SM MC")
            print("="*80)
            from src.data.sm_downloader import SMDataDownloader
            sm_downloader = SMDataDownloader(
                release=config.sm_mc_release,
                data_dir=Path(config.data_path) / "sm_mc"
            )
            sm_data = sm_downloader.download_sm_dataset(
                dsids=config.sm_mc_dsids,
                skim=config.sm_mc_skim,
                files_per_dsid=getattr(config, 'catalog_limit', None),
                events_per_dsid=getattr(config, 'events_per_dsid_limit', None),
                total_event_limit=getattr(config, 'event_limit', None)
            )
            file_list.extend(sm_data['files'])  # [(url, dsid), ...]
            dsid_metadata.update(sm_data['metadata'])
        else:
            print("\nSKIPPING SM MC DOWNLOAD (--skip-download)")
            # Try to load existing files
            sm_mc_dir = Path(config.data_path) / "sm_mc"
            if sm_mc_dir.exists():
                for dsid in config.sm_mc_dsids:
                    dsid_dir = sm_mc_dir / dsid
                    if dsid_dir.exists():
                        root_files = list(dsid_dir.glob("*.root"))
                        file_list.extend([(str(f), dsid) for f in root_files])

    elif is_open_data:
        # Existing open data download
        runs = parse_run_numbers(config.run_numbers)
        print(f"Runs: {len(runs)}\n")

        downloader = ATLASDataDownloader(config.data_path, num_workers=4)

        if not args.skip_download:
            print("DOWNLOADING")
            print("="*80)
            downloaded = downloader.download_dataset(runs, config.signal_keys, config.catalog_limit)
        else:
            downloaded = {
                'background': list(Path(config.data_path).glob("catalogs/*.json")),
                'signal': list(Path(config.data_path).glob("signal_catalogs/*.json"))
            }

        # Convert to (path, None) tuples
        catalogs = downloaded['background'] + downloaded['signal']
        file_list.extend([(str(c), None) for c in catalogs])

    # Load & preprocess
    print("\nLOADING & PREPROCESSING")
    print("="*80)
    branches = get_branches(config)
    print(f"Files to process: {len(file_list)}")

    # Determine worker count
    use_parallel = not args.no_parallel and len(file_list) > 1
    max_workers = args.workers
    if max_workers is None:
        max_workers = min(os.cpu_count() or 4, 8)  # Cap at 8 workers by default

    events = []

    if use_parallel:
        # PARALLEL PROCESSING
        print(f"Using {max_workers} parallel workers for {len(file_list)} files")

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            # Submit all file processing jobs
            futures = {
                executor.submit(
                    process_catalog,
                    file_path,
                    branches,
                    args.config,  # Pass config path, not object
                    config.event_limit,
                    1,  # file_limit
                    dsid,  # DSID (None for open data)
                    is_sm_mc  # Flag for SM MC mode
                ): (file_path, dsid)
                for file_path, dsid in file_list
            }

            # Collect results as they complete
            for future in tqdm(as_completed(futures), total=len(file_list), desc="Files"):
                file_events = future.result()
                events.extend(file_events)
    else:
        # SEQUENTIAL PROCESSING (fallback or disabled)
        print(f"Sequential processing (use --workers N for parallel)")

        for file_path, dsid in tqdm(file_list, desc="Files"):
            # Read event metadata ONCE per file (SM MC only)
            if is_sm_mc and dsid:
                try:
                    file_metadata = loader.read_event_metadata(file_path, dsid, require_weights=True)
                    all_weights = file_metadata.get('weights', [])
                    all_event_numbers = file_metadata.get('event_numbers', [])
                except Exception as e:
                    print(f"Warning: Failed to read metadata for {file_path}: {e}")
                    all_weights = []
                    all_event_numbers = []
            else:
                all_weights = []
                all_event_numbers = []

            global_event_idx = 0  # Track global event index across batches

            for batch in loader.read_catalog_events(file_path, branches, config.event_limit, 1):
                batch_size = len(batch['InDetTrackParticlesAuxDyn.theta'])

                # Slice metadata for this batch
                if len(all_weights) > 0:
                    batch_metadata = {
                        'weights': all_weights[global_event_idx:global_event_idx + batch_size],
                        'event_numbers': all_event_numbers[global_event_idx:global_event_idx + batch_size],
                        'dsid': dsid
                    }
                    processed = preprocessor.process_batch_with_metadata(batch, batch_metadata)
                else:
                    processed = preprocessor.process_batch(batch)

                # Track original batch indices so branch targets map to the correct event
                valid_with_orig_idx = [(i, e) for i, e in enumerate(processed)
                                       if e.tracks is not None or e.jets is not None or e.electrons is not None]
                valid = [e for _, e in valid_with_orig_idx]

                # Extract regression targets
                _extract_regression_targets(
                    getattr(config, 'regression_targets', None), valid_with_orig_idx, batch)

                events.extend(valid)

                # Update global event index
                global_event_idx += batch_size

    print(f"\nTotal events loaded: {len(events)}")

    # Apply per-DSID event limit if SM MC (before global limit)
    if is_sm_mc and hasattr(config, 'events_per_dsid_limit') and config.events_per_dsid_limit is not None:
        print(f"\nApplying per-DSID event limit: {config.events_per_dsid_limit}")
        print("="*80)

        # Group events by DSID
        dsid_groups = {}
        for event in events:
            dsid = event.dsid if event.dsid else "unknown"
            if dsid not in dsid_groups:
                dsid_groups[dsid] = []
            dsid_groups[dsid].append(event)

        # Truncate each DSID to limit (keep DSID order)
        limited_events = []
        for dsid in sorted(dsid_groups.keys()):  # Keep consistent order
            dsid_evts = dsid_groups[dsid]
            if len(dsid_evts) > config.events_per_dsid_limit:
                print(f"  {dsid}: {len(dsid_evts)} → {config.events_per_dsid_limit}")
                limited_events.extend(dsid_evts[:config.events_per_dsid_limit])
            else:
                print(f"  {dsid}: {len(dsid_evts)} (no truncation)")
                limited_events.extend(dsid_evts)

        events = limited_events
        print(f"Total after per-DSID limit: {len(events)}")

    # Apply global event limit if SM MC (truncate by DSID order)
    if is_sm_mc and hasattr(config, 'event_limit') and config.event_limit is not None:
        if len(events) > config.event_limit:
            print(f"Applying global event limit: {len(events)} → {config.event_limit}")
            events = events[:config.event_limit]

    # NEW SPLITTING LOGIC: Per-DSID splitting, then merge
    print("\nSPLITTING DATA")
    print("="*80)

    if is_sm_mc:
        # Group events by DSID
        dsid_events = {}
        for event in events:
            dsid = event.dsid if event.dsid else "unknown"
            if dsid not in dsid_events:
                dsid_events[dsid] = []
            dsid_events[dsid].append(event)

        print(f"DSIDs found: {list(dsid_events.keys())}")
        for dsid, evts in dsid_events.items():
            print(f"  {dsid}: {len(evts)} events")

        # Split each DSID separately (no shuffle)
        splits = {'train': [], 'val': [], 'test': []}
        split_composition = {'train': {}, 'val': {}, 'test': {}}
        split_nonneg_counts = {'train': {}, 'val': {}, 'test': {}}  # Track non-negative weight counts

        for dsid, dsid_evts in dsid_events.items():
            n_total = len(dsid_evts)
            n_train = int(n_total * config.train_fraction)
            n_val = int(n_total * config.val_fraction)

            # Split by DSID (no shuffle within DSID)
            dsid_train = dsid_evts[:n_train]
            dsid_val = dsid_evts[n_train:n_train+n_val]
            dsid_test = dsid_evts[n_train+n_val:]

            splits['train'].extend(dsid_train)
            splits['val'].extend(dsid_val)
            splits['test'].extend(dsid_test)

            # Count total events per DSID per split
            split_composition['train'][dsid] = len(dsid_train)
            split_composition['val'][dsid] = len(dsid_val)
            split_composition['test'][dsid] = len(dsid_test)

            # Count non-negative weight events per DSID per split (w_raw >= 0)
            split_nonneg_counts['train'][dsid] = sum(1 for evt in dsid_train if evt.event_weight >= 0)
            split_nonneg_counts['val'][dsid] = sum(1 for evt in dsid_val if evt.event_weight >= 0)
            split_nonneg_counts['test'][dsid] = sum(1 for evt in dsid_test if evt.event_weight >= 0)

        print(f"\nPer-DSID split (no shuffle, organized by DSID order):")
        for split_name in ['train', 'val', 'test']:
            print(f"  {split_name}: {len(splits[split_name])} total events")
            for dsid, count in split_composition[split_name].items():
                nonneg = split_nonneg_counts[split_name][dsid]
                neg = count - nonneg
                print(f"    {dsid}: {count} events ({nonneg} non-negative, {neg} negative)")

    else:
        # Real data or exotic MC: use old logic (shuffle, then split)
        print("Using global shuffle and split (non-SM-MC mode)")
        n_train = int(len(events) * config.train_fraction)
        if config.shuffle:
            np.random.seed(config.random_seed)
            events = [events[i] for i in np.random.permutation(len(events))]

        n_val = int(len(events) * config.val_fraction)
        splits = {
            'train': events[:n_train],
            'val': events[n_train:n_train+n_val],
            'test': events[n_train+n_val:]
        }
        split_composition = None  # Not tracked for non-SM-MC

    # Normalize (optional)
    if getattr(config, 'apply_normalization', False):
        print("\nNORMALIZATION")
        print("="*80)
        preprocessor.compute_normalization_stats(splits['train'])
        print(f"Computed from {len(splits['train'])} training events")
    else:
        print("\nSKIPPING NORMALIZATION")
        print("="*80)

    # Compute w_ss for SM MC test split
    if is_sm_mc:
        print("\nCOMPUTING PHYSICS WEIGHTS (w_ss)")
        print("="*80)

        # Compute w_ss for test split only
        test_dsid_sum_weights = {}
        for event in splits['test']:
            dsid = event.dsid
            if dsid not in test_dsid_sum_weights:
                test_dsid_sum_weights[dsid] = 0.0
            test_dsid_sum_weights[dsid] += event.w_raw

        print("Sum of w_raw in test split (per DSID):")
        for dsid, sum_w in test_dsid_sum_weights.items():
            print(f"  {dsid}: {sum_w:.2e}")

        # Assign w_ss to events
        for event in splits['test']:
            dsid = event.dsid
            meta = dsid_metadata[dsid]
            physics_factor = meta['cross_section_pb'] * meta['kFactor'] * meta['genFiltEff']
            sum_w_test = test_dsid_sum_weights[dsid]
            event.w_ss = event.w_raw / sum_w_test * physics_factor

        # Set w_ss = nan for train/val
        for event in splits['train'] + splits['val']:
            event.w_ss = np.nan

        print("w_ss computed for test split, nan for train/val")

    # Save
    print("\nSAVING")
    print("="*80)
    out = Path(config.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    for name, evts in splits.items():
        if not evts:
            continue

        # Apply normalization if enabled
        if getattr(config, 'apply_normalization', False):
            final_evts = [preprocessor.normalize_event(e) for e in tqdm(evts, desc=name)]
        else:
            final_evts = evts

        data = {}
        for obj in ['tracks', 'jets', 'electrons']:
            arrs = [getattr(e, obj) for e in final_evts if getattr(e, obj) is not None]
            masks = [getattr(e, f"{obj[:-1]}_mask") for e in final_evts if getattr(e, obj) is not None]
            if arrs:
                data[obj] = np.array(arrs)
                data[f"{obj}_masks"] = np.array(masks)

        # Save metadata arrays (SM MC or real data)
        if is_sm_mc:
            dsids = [e.dsid for e in final_evts]
            w_raw_arr = [e.w_raw if e.w_raw is not None else 1.0 for e in final_evts]
            w_ss_arr = [e.w_ss if e.w_ss is not None else np.nan for e in final_evts]
            event_numbers = [e.event_number if e.event_number is not None else -1 for e in final_evts]

            # Use fixed-length Unicode strings (U50) instead of object dtype
            # This avoids pickle serialization and ensures NumPy 1.x/2.x compatibility
            data['dsids'] = np.array(dsids, dtype='U50')
            data['w_raw'] = np.array(w_raw_arr, dtype=np.float32)
            data['w_ss'] = np.array(w_ss_arr, dtype=np.float32)
            data['event_numbers'] = np.array(event_numbers, dtype=np.int64)
        else:
            # Real data: set dsid="real_data", w_raw=1.0, w_ss=nan
            n_events = len(final_evts)
            # Use fixed-length Unicode strings (U50) for cross-version compatibility
            data['dsids'] = np.array(['real_data'] * n_events, dtype='U50')
            data['w_raw'] = np.ones(n_events, dtype=np.float32)
            data['w_ss'] = np.full(n_events, np.nan, dtype=np.float32)
            data['event_numbers'] = np.full(n_events, -1, dtype=np.int64)

        # Compute and save regression targets (if configured)
        regression_target_configs = getattr(config, 'regression_targets', None)
        if regression_target_configs and 'tracks' in data:
            from src.utils.physics import compute_event_targets, apply_preprocessing

            # Collect computed targets needed
            computed_features = list(set(
                t['computed_feature'] for t in regression_target_configs
                if t.get('source') == 'computed'
            ))
            computed = {}
            if computed_features:
                feature_names = getattr(config, 'model_input_features', config.track_features)
                computed = compute_event_targets(
                    data['tracks'], data['tracks_masks'],
                    feature_names, computed_features
                )

            # Save each target
            for target_config in regression_target_configs:
                target_name = target_config['name']
                source = target_config.get('source', 'computed')

                if source == 'computed':
                    raw_values = computed[target_config['computed_feature']]
                elif source in ('branch', 'truth_met', 'leading_jet_btag',
                               *_LEADING_JET_KINEMATICS):
                    # Collect from per-event regression_targets dict
                    raw_values = np.array(
                        [e.regression_targets.get(target_name, np.nan)
                         if e.regression_targets else np.nan
                         for e in final_evts],
                        dtype=np.float32
                    )
                else:
                    raise ValueError(f"Unknown regression target source: {source}")

                # Apply preprocessing before saving
                preproc = target_config.get('preprocessing')
                if preproc:
                    values = apply_preprocessing(
                        raw_values, preproc['method'],
                        **preproc.get('params', {})
                    )
                else:
                    values = raw_values

                key = f"targets_{target_name}"
                data[key] = values.astype(np.float32)

            # Print regression target summary
            target_keys = [k for k in data if k.startswith('targets_')]
            if target_keys:
                print(f"  Regression targets for {name}:")
                for k in target_keys:
                    arr = data[k]
                    print(f"    {k}: min={arr.min():.4f}, max={arr.max():.4f}, mean={arr.mean():.4f}")

        np.savez(out/f"{name}.npz", **data)
        print(f"{name}: {len(evts)} events")

    # Save metadata JSON for SM MC
    if dsid_metadata:
        with open(out/"sm_mc_metadata.json", 'w') as f:
            json.dump(dsid_metadata, f, indent=2)
        print(f"Saved SM MC metadata: {len(dsid_metadata)} DSIDs")

    # Save dataset split info (NEW)
    if split_composition is not None:
        split_info = {}
        for split_name in ['train', 'val', 'test']:
            split_info[split_name] = {
                'total_events': len(splits[split_name]),
                'dsid_composition': split_composition[split_name],
                'dsid_nonneg_counts': split_nonneg_counts[split_name]  # Events with w_raw >= 0
            }
        with open(out/"dataset_split_info.json", 'w') as f:
            json.dump(split_info, f, indent=2)
        print(f"Saved dataset split info: {out/'dataset_split_info.json'}")

    with open(out/"norm.json", 'w') as f:
        json.dump(preprocessor.get_normalization_params(), f, indent=2)
    with open(out/"features.json", 'w') as f:
        json.dump({'track': config.track_features, 'jet': config.jet_features,
                   'electron': config.electron_features}, f, indent=2)

    print(f"\n{'='*80}\nDONE: {out}\n{'='*80}")


if __name__ == "__main__":
    main()
