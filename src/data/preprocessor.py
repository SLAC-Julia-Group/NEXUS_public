"""
Data preprocessor for applying cuts, transformations, and preparing model inputs.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

from ..utils.physics import (
    calculate_pt, calculate_eta, apply_padding, normalize_features
)
from ..utils.config import Cut, Config


@dataclass
class ProcessedEvent:
    """Container for a single processed event."""
    # Physics objects
    tracks: Optional[np.ndarray] = None  # Shape: (n_tracks, n_track_features)
    jets: Optional[np.ndarray] = None    # Shape: (n_jets, n_jet_features)
    electrons: Optional[np.ndarray] = None  # Shape: (n_electrons, n_electron_features)

    track_mask: Optional[np.ndarray] = None  # Boolean mask for valid tracks
    jet_mask: Optional[np.ndarray] = None
    electron_mask: Optional[np.ndarray] = None

    # Metadata (optional, for SM MC or real data)
    dsid: Optional[str] = None              # DSID for MC (e.g., "700338"), "real_data" for real data
    w_raw: Optional[float] = None           # Raw weight: event_weight for MC, 1.0 for real data
    w_ss: Optional[float] = None            # Physics weight (test split only), nan for train/val
    event_number: Optional[int] = None      # Event ID (MC only)

    # Regression targets (optional, for downstream regression tasks)
    regression_targets: Optional[Dict[str, float]] = None  # e.g., {'scalar_sum_pt': 123.4}

    # DEPRECATED (kept for backward compatibility during transition)
    event_weight: Optional[float] = None    # Old name for w_raw (will be removed)

    def to_dict(self) -> Dict[str, np.ndarray]:
        """Convert to dictionary format."""
        result = {}
        if self.tracks is not None:
            result['tracks'] = self.tracks
            result['track_mask'] = self.track_mask
        if self.jets is not None:
            result['jets'] = self.jets
            result['jet_mask'] = self.jet_mask
        if self.electrons is not None:
            result['electrons'] = self.electrons
            result['electron_mask'] = self.electron_mask

        # Include metadata if present
        if self.dsid is not None:
            result['dsid'] = self.dsid
        if self.w_raw is not None:
            result['w_raw'] = self.w_raw
        if self.w_ss is not None:
            result['w_ss'] = self.w_ss
        if self.event_number is not None:
            result['event_number'] = self.event_number
        # Backward compatibility
        if self.event_weight is not None:
            result['event_weight'] = self.event_weight

        return result


class DataPreprocessor:
    """
    Preprocesses raw ATLAS data by:
    1. Calculating derived features (eta, pt from theta, qOverP)
    2. Applying cuts
    3. Sorting by feature (e.g., pt)
    4. Selecting top-N objects
    5. Applying preprocessing transformations (log, scale, etc.)
    6. Padding to fixed length
    """

    def __init__(self, config: Config):
        """Initialize preprocessor with config."""
        self.config = config

        # Statistics for normalization (will be computed from data)
        self.track_mean = None
        self.track_std = None
        self.jet_mean = None
        self.jet_std = None
        self.electron_mean = None
        self.electron_std = None

    def process_tracks(self, raw_batch: Dict[str, np.ndarray],
                      event_idx: int, apply_cuts: bool = True,
                      apply_selection: bool = True,
                      apply_preprocessing: bool = True) -> Tuple[np.ndarray, int]:
        """
        Process tracks for a single event.

        Args:
            raw_batch: Dictionary of raw branch data for batch of events
            event_idx: Index of event in batch
            apply_cuts: Whether to apply cuts (default: True)
            apply_selection: Whether to apply sorting and top-N selection (default: True)
            apply_preprocessing: Whether to apply preprocessing transformations (default: True)

        Returns:
            Tuple of (processed_track_features, actual_length)
        """
        # Extract raw track data for this event
        theta = raw_batch.get('InDetTrackParticlesAuxDyn.theta', [None])[event_idx]
        phi = raw_batch.get('InDetTrackParticlesAuxDyn.phi', [None])[event_idx]
        qOverP = raw_batch.get('InDetTrackParticlesAuxDyn.qOverP', [None])[event_idx]
        d0 = raw_batch.get('InDetTrackParticlesAuxDyn.d0', [None])[event_idx]
        z0 = raw_batch.get('InDetTrackParticlesAuxDyn.z0', [None])[event_idx]
        vz = raw_batch.get('InDetTrackParticlesAuxDyn.vz', [None])[event_idx]
        chiSquared = raw_batch.get('InDetTrackParticlesAuxDyn.chiSquared', [None])[event_idx]

        # Check if event has tracks
        if theta is None or len(theta) == 0:
            return np.array([]), 0

        # Convert to numpy arrays
        theta = np.asarray(theta)
        phi = np.asarray(phi)
        qOverP = np.asarray(qOverP)
        d0 = np.asarray(d0)
        z0 = np.asarray(z0)
        vz = np.asarray(vz) if vz is not None else np.zeros_like(theta)
        chiSquared = np.asarray(chiSquared) if chiSquared is not None else np.zeros_like(theta)

        # Calculate derived features: eta and pt
        eta = calculate_eta(theta)
        pt = calculate_pt(qOverP, theta)

        # Build feature dict for easy access
        feature_dict = {
            'theta': theta,
            'phi': phi,
            'qOverP': qOverP,
            'd0': d0,
            'z0': z0,
            'vz': vz,
            'chiSquared': chiSquared,
            'eta': eta,
            'pt': pt
        }

        # Apply cuts (optional)
        if apply_cuts:
            mask = np.ones(len(theta), dtype=bool)
            for cut in self.config.track_cuts:
                # Extract feature name (remove prefix if present)
                feature_name = cut.feature.split('.')[-1]
                if feature_name not in feature_dict:
                    continue

                cut_mask = cut.apply(feature_dict[feature_name])
                mask &= cut_mask

            # Apply mask
            valid_indices = np.where(mask)[0]
            if len(valid_indices) == 0:
                return np.array([]), 0
        else:
            # No cuts - use all tracks
            valid_indices = np.arange(len(theta))

        # Apply sorting and top-N selection (optional)
        if apply_selection:
            # Sort by specified feature (typically pt)
            sort_feature = self.config.sort_by
            if sort_feature in feature_dict:
                sort_values = feature_dict[sort_feature][valid_indices]
                sorted_indices = np.argsort(sort_values)[::-1]  # Descending order
                valid_indices = valid_indices[sorted_indices]

            # Select top-N tracks
            if self.config.max_tracks:
                valid_indices = valid_indices[:self.config.max_tracks]

        # Extract selected features
        selected_features = []
        for feature_name in self.config.track_features:
            # Remove prefix if present
            feat_name = feature_name.split('.')[-1]
            if feat_name in feature_dict:
                selected_features.append(feature_dict[feat_name][valid_indices])

        if not selected_features:
            return np.array([]), 0

        # Stack features: shape (n_tracks, n_features)
        track_array = np.stack(selected_features, axis=1)
        actual_length = len(track_array)

        # Apply preprocessing transformations (optional)
        if apply_preprocessing and self.config.track_preprocessing:
            from ..utils.physics import apply_preprocessing as apply_preproc
            for i, feature_name in enumerate(self.config.track_features):
                feat_name = feature_name.split('.')[-1]
                if feat_name in self.config.track_preprocessing:
                    preproc_config = self.config.track_preprocessing[feat_name]
                    method = preproc_config.get('method', 'none')
                    kwargs = {k: v for k, v in preproc_config.items() if k != 'method'}
                    track_array[:, i] = apply_preproc(track_array[:, i], method, **kwargs)

        return track_array, actual_length

    def process_tracks_all_stages(self, raw_batch: Dict[str, np.ndarray],
                                   event_idx: int) -> Dict[str, Tuple[np.ndarray, int]]:
        """
        Process tracks for a single event and return ALL visualization stages in one pass.
        This is significantly faster than calling process_tracks() multiple times.

        Args:
            raw_batch: Dictionary of raw branch data for batch of events
            event_idx: Index of event in batch

        Returns:
            Dictionary with keys 'raw', 'zero_biased', 'selected', 'preprocessed',
            each containing tuple of (processed_track_features, actual_length)
        """
        # Extract raw track data ONCE
        theta = raw_batch.get('InDetTrackParticlesAuxDyn.theta', [None])[event_idx]
        phi = raw_batch.get('InDetTrackParticlesAuxDyn.phi', [None])[event_idx]
        qOverP = raw_batch.get('InDetTrackParticlesAuxDyn.qOverP', [None])[event_idx]
        d0 = raw_batch.get('InDetTrackParticlesAuxDyn.d0', [None])[event_idx]
        z0 = raw_batch.get('InDetTrackParticlesAuxDyn.z0', [None])[event_idx]
        vz = raw_batch.get('InDetTrackParticlesAuxDyn.vz', [None])[event_idx]
        chiSquared = raw_batch.get('InDetTrackParticlesAuxDyn.chiSquared', [None])[event_idx]

        # Check if event has tracks
        if theta is None or len(theta) == 0:
            empty = (np.array([]), 0)
            return {'raw': empty, 'zero_biased': empty, 'selected': empty, 'preprocessed': empty}

        # Convert to numpy arrays ONCE
        theta = np.asarray(theta)
        phi = np.asarray(phi)
        qOverP = np.asarray(qOverP)
        d0 = np.asarray(d0)
        z0 = np.asarray(z0)
        vz = np.asarray(vz) if vz is not None else np.zeros_like(theta)
        chiSquared = np.asarray(chiSquared) if chiSquared is not None else np.zeros_like(theta)

        # Calculate derived features ONCE: eta and pt
        eta = calculate_eta(theta)
        pt = calculate_pt(qOverP, theta)

        # Build feature dict ONCE
        feature_dict = {
            'theta': theta,
            'phi': phi,
            'qOverP': qOverP,
            'd0': d0,
            'z0': z0,
            'vz': vz,
            'chiSquared': chiSquared,
            'eta': eta,
            'pt': pt
        }

        # Helper function to extract features by indices
        def extract_features(indices):
            selected_features = []
            for feature_name in self.config.track_features:
                feat_name = feature_name.split('.')[-1]
                if feat_name in feature_dict:
                    selected_features.append(feature_dict[feat_name][indices])
            if not selected_features:
                return np.array([]), 0
            track_array = np.stack(selected_features, axis=1)
            return track_array, len(track_array)

        # STAGE 1: RAW (no processing)
        all_indices = np.arange(len(theta))
        raw_data, raw_length = extract_features(all_indices)

        # STAGE 2: ZERO_BIASED (cuts only)
        mask = np.ones(len(theta), dtype=bool)
        for cut in self.config.track_cuts:
            feature_name = cut.feature.split('.')[-1]
            if feature_name not in feature_dict:
                continue
            cut_mask = cut.apply(feature_dict[feature_name])
            mask &= cut_mask

        cut_indices = np.where(mask)[0]
        if len(cut_indices) == 0:
            empty = (np.array([]), 0)
            return {
                'raw': (raw_data, raw_length),
                'zero_biased': empty,
                'selected': empty,
                'preprocessed': empty
            }

        zero_biased_data, zero_biased_length = extract_features(cut_indices)

        # STAGE 3: SELECTED (cuts + sorting + top-N selection)
        sort_feature = self.config.sort_by
        selected_indices = cut_indices.copy()
        if sort_feature in feature_dict:
            sort_values = feature_dict[sort_feature][selected_indices]
            sorted_indices = np.argsort(sort_values)[::-1]  # Descending
            selected_indices = selected_indices[sorted_indices]

        # Select top-N tracks
        if self.config.max_tracks:
            selected_indices = selected_indices[:self.config.max_tracks]

        selected_data, selected_length = extract_features(selected_indices)

        # STAGE 4: PREPROCESSED (cuts + selection + preprocessing)
        preprocessed_data = selected_data.copy()
        if self.config.track_preprocessing:
            from ..utils.physics import apply_preprocessing as apply_preproc
            for i, feature_name in enumerate(self.config.track_features):
                feat_name = feature_name.split('.')[-1]
                if feat_name in self.config.track_preprocessing:
                    preproc_config = self.config.track_preprocessing[feat_name]
                    method = preproc_config.get('method', 'none')
                    kwargs = {k: v for k, v in preproc_config.items() if k != 'method'}
                    preprocessed_data[:, i] = apply_preproc(preprocessed_data[:, i], method, **kwargs)

        return {
            'raw': (raw_data, raw_length),
            'zero_biased': (zero_biased_data, zero_biased_length),
            'selected': (selected_data, selected_length),
            'preprocessed': (preprocessed_data, selected_length)
        }

    def process_jets(self, raw_batch: Dict[str, np.ndarray],
                    event_idx: int) -> Tuple[np.ndarray, int]:
        """
        Process jets for a single event.

        Args:
            raw_batch: Dictionary of raw branch data
            event_idx: Index of event in batch

        Returns:
            Tuple of (processed_jet_features, actual_length)
        """
        # Skip if no jet features configured
        if not self.config.jet_features:
            return np.array([]), 0

        # Extract raw jet data
        pt = raw_batch.get('AnalysisJetsAuxDyn.pt', [None])[event_idx]
        eta = raw_batch.get('AnalysisJetsAuxDyn.eta', [None])[event_idx]
        phi = raw_batch.get('AnalysisJetsAuxDyn.phi', [None])[event_idx]
        m = raw_batch.get('AnalysisJetsAuxDyn.m', [None])[event_idx]

        # Check if event has jets
        if pt is None or len(pt) == 0:
            return np.array([]), 0

        # Convert to numpy
        pt = np.asarray(pt)
        eta = np.asarray(eta)
        phi = np.asarray(phi)
        m = np.asarray(m)

        feature_dict = {
            'pt': pt,
            'eta': eta,
            'phi': phi,
            'm': m
        }

        # Apply cuts
        mask = np.ones(len(pt), dtype=bool)
        for cut in self.config.jet_cuts:
            feature_name = cut.feature.split('.')[-1]
            if feature_name not in feature_dict:
                continue
            cut_mask = cut.apply(feature_dict[feature_name])
            mask &= cut_mask

        valid_indices = np.where(mask)[0]
        if len(valid_indices) == 0:
            return np.array([]), 0

        # Sort by pt (descending)
        pt_values = pt[valid_indices]
        sorted_indices = np.argsort(pt_values)[::-1]
        valid_indices = valid_indices[sorted_indices]

        # Select top-N jets
        if self.config.max_jets:
            valid_indices = valid_indices[:self.config.max_jets]

        # Extract selected features
        selected_features = []
        for feature_name in self.config.jet_features:
            feat_name = feature_name.split('.')[-1]
            if feat_name in feature_dict:
                selected_features.append(feature_dict[feat_name][valid_indices])

        if not selected_features:
            return np.array([]), 0

        jet_array = np.stack(selected_features, axis=1)
        actual_length = len(jet_array)

        return jet_array, actual_length

    def process_electrons(self, raw_batch: Dict[str, np.ndarray],
                         event_idx: int) -> Tuple[np.ndarray, int]:
        """
        Process electrons for a single event.

        Args:
            raw_batch: Dictionary of raw branch data
            event_idx: Index of event in batch

        Returns:
            Tuple of (processed_electron_features, actual_length)
        """
        # Skip if no electron features configured
        if not self.config.electron_features:
            return np.array([]), 0

        # Extract raw electron data
        pt = raw_batch.get('AnalysisElectronsAuxDyn.pt', [None])[event_idx]
        eta = raw_batch.get('AnalysisElectronsAuxDyn.eta', [None])[event_idx]
        phi = raw_batch.get('AnalysisElectronsAuxDyn.phi', [None])[event_idx]

        if pt is None or len(pt) == 0:
            return np.array([]), 0

        pt = np.asarray(pt)
        eta = np.asarray(eta)
        phi = np.asarray(phi)

        feature_dict = {
            'pt': pt,
            'eta': eta,
            'phi': phi
        }

        # Apply cuts
        mask = np.ones(len(pt), dtype=bool)
        for cut in self.config.electron_cuts:
            feature_name = cut.feature.split('.')[-1]
            if feature_name not in feature_dict:
                continue
            cut_mask = cut.apply(feature_dict[feature_name])
            mask &= cut_mask

        valid_indices = np.where(mask)[0]
        if len(valid_indices) == 0:
            return np.array([]), 0

        # Sort by pt
        pt_values = pt[valid_indices]
        sorted_indices = np.argsort(pt_values)[::-1]
        valid_indices = valid_indices[sorted_indices]

        # Select top-N
        if self.config.max_electrons:
            valid_indices = valid_indices[:self.config.max_electrons]

        # Extract features
        selected_features = []
        for feature_name in self.config.electron_features:
            feat_name = feature_name.split('.')[-1]
            if feat_name in feature_dict:
                selected_features.append(feature_dict[feat_name][valid_indices])

        if not selected_features:
            return np.array([]), 0

        electron_array = np.stack(selected_features, axis=1)
        actual_length = len(electron_array)

        return electron_array, actual_length

    def process_tracks_batch_all_stages(self, raw_batch: Dict[str, np.ndarray]) -> List[Dict[str, Tuple[np.ndarray, int]]]:
        """
        Process all events in a batch and return ALL visualization stages in one pass.

        Args:
            raw_batch: Dictionary of raw branch data for batch of events

        Returns:
            List of dictionaries, one per event, each containing all stages
        """
        batch_size = len(next(iter(raw_batch.values())))
        return [self.process_tracks_all_stages(raw_batch, idx) for idx in range(batch_size)]

    def process_batch(self, raw_batch: Dict[str, np.ndarray]) -> List[ProcessedEvent]:
        """
        Process a batch of events.

        Args:
            raw_batch: Dictionary of raw branch data

        Returns:
            List of ProcessedEvent objects
        """
        # Determine batch size from any branch
        batch_size = len(next(iter(raw_batch.values())))

        processed_events = []

        for event_idx in range(batch_size):
            # Process each object type
            tracks, track_len = self.process_tracks(raw_batch, event_idx)
            jets, jet_len = self.process_jets(raw_batch, event_idx)
            electrons, electron_len = self.process_electrons(raw_batch, event_idx)

            # Apply padding
            if len(tracks) > 0 and self.config.max_tracks:
                tracks = apply_padding(tracks, self.config.max_tracks, self.config.padding_value)
                track_mask = np.arange(self.config.max_tracks) < track_len
            else:
                track_mask = None

            if len(jets) > 0 and self.config.max_jets:
                jets = apply_padding(jets, self.config.max_jets, self.config.padding_value)
                jet_mask = np.arange(self.config.max_jets) < jet_len
            else:
                jet_mask = None

            if len(electrons) > 0 and self.config.max_electrons:
                electrons = apply_padding(electrons, self.config.max_electrons, self.config.padding_value)
                electron_mask = np.arange(self.config.max_electrons) < electron_len
            else:
                electron_mask = None

            event = ProcessedEvent(
                tracks=tracks if len(tracks) > 0 else None,
                jets=jets if len(jets) > 0 else None,
                electrons=electrons if len(electrons) > 0 else None,
                track_mask=track_mask,
                jet_mask=jet_mask,
                electron_mask=electron_mask
            )

            processed_events.append(event)

        return processed_events

    def process_batch_with_metadata(
        self,
        raw_batch: Dict[str, np.ndarray],
        metadata: Optional[Dict[str, np.ndarray]] = None
    ) -> List[ProcessedEvent]:
        """
        Process a batch of events and attach metadata.

        Args:
            raw_batch: Dictionary of raw branch data
            metadata: Optional dictionary with metadata:
                - 'weights': (batch_size,) numpy array of event weights
                - 'event_numbers': (batch_size,) numpy array of event numbers
                - 'dsid': str - single DSID string (same for all events in batch)

        Returns:
            List of ProcessedEvent objects with metadata attached
        """
        # First process physics objects normally
        processed_events = self.process_batch(raw_batch)

        # If metadata provided, attach to each event
        if metadata is not None:
            weights = metadata.get('weights', None)
            event_numbers = metadata.get('event_numbers', None)
            dsid = metadata.get('dsid', None)  # Single DSID string, not array

            for i, event in enumerate(processed_events):
                if weights is not None and i < len(weights):
                    event.w_raw = float(weights[i])
                    event.event_weight = float(weights[i])  # Backward compatibility
                if event_numbers is not None and i < len(event_numbers):
                    event.event_number = int(event_numbers[i])
                if dsid is not None:
                    event.dsid = dsid  # Same DSID for all events in batch
                # w_ss will be computed per-split in prepare_data.py (not here)

        return processed_events

    def compute_normalization_stats(self, events: List[ProcessedEvent]):
        """
        Compute mean and std for normalization from processed events.

        Args:
            events: List of processed events
        """
        # Collect all valid (non-padded) features
        all_tracks = []
        all_jets = []
        all_electrons = []

        for event in events:
            if event.tracks is not None and event.track_mask is not None:
                valid_tracks = event.tracks[event.track_mask]
                if len(valid_tracks) > 0:
                    all_tracks.append(valid_tracks)

            if event.jets is not None and event.jet_mask is not None:
                valid_jets = event.jets[event.jet_mask]
                if len(valid_jets) > 0:
                    all_jets.append(valid_jets)

            if event.electrons is not None and event.electron_mask is not None:
                valid_electrons = event.electrons[event.electron_mask]
                if len(valid_electrons) > 0:
                    all_electrons.append(valid_electrons)

        # Compute statistics
        if all_tracks:
            all_tracks = np.concatenate(all_tracks, axis=0)
            self.track_mean = np.mean(all_tracks, axis=0)
            self.track_std = np.std(all_tracks, axis=0)

        if all_jets:
            all_jets = np.concatenate(all_jets, axis=0)
            self.jet_mean = np.mean(all_jets, axis=0)
            self.jet_std = np.std(all_jets, axis=0)

        if all_electrons:
            all_electrons = np.concatenate(all_electrons, axis=0)
            self.electron_mean = np.mean(all_electrons, axis=0)
            self.electron_std = np.std(all_electrons, axis=0)

    def normalize_event(self, event: ProcessedEvent) -> ProcessedEvent:
        """
        Apply normalization to a processed event.

        Args:
            event: Processed event

        Returns:
            Normalized event
        """
        if event.tracks is not None and self.track_mean is not None:
            # Only normalize valid (non-padded) entries
            normalized_tracks = event.tracks.copy()
            if event.track_mask is not None:
                normalized_tracks[event.track_mask], _, _ = normalize_features(
                    event.tracks[event.track_mask],
                    self.track_mean,
                    self.track_std
                )
            event.tracks = normalized_tracks

        if event.jets is not None and self.jet_mean is not None:
            normalized_jets = event.jets.copy()
            if event.jet_mask is not None:
                normalized_jets[event.jet_mask], _, _ = normalize_features(
                    event.jets[event.jet_mask],
                    self.jet_mean,
                    self.jet_std
                )
            event.jets = normalized_jets

        if event.electrons is not None and self.electron_mean is not None:
            normalized_electrons = event.electrons.copy()
            if event.electron_mask is not None:
                normalized_electrons[event.electron_mask], _, _ = normalize_features(
                    event.electrons[event.electron_mask],
                    self.electron_mean,
                    self.electron_std
                )
            event.electrons = normalized_electrons

        return event

    def get_normalization_params(self) -> Dict:
        """Get normalization parameters for saving."""
        return {
            'track_mean': self.track_mean.tolist() if self.track_mean is not None else None,
            'track_std': self.track_std.tolist() if self.track_std is not None else None,
            'jet_mean': self.jet_mean.tolist() if self.jet_mean is not None else None,
            'jet_std': self.jet_std.tolist() if self.jet_std is not None else None,
            'electron_mean': self.electron_mean.tolist() if self.electron_mean is not None else None,
            'electron_std': self.electron_std.tolist() if self.electron_std is not None else None,
        }

    def set_normalization_params(self, params: Dict):
        """Set normalization parameters from saved values."""
        if params.get('track_mean') is not None:
            self.track_mean = np.array(params['track_mean'])
            self.track_std = np.array(params['track_std'])
        if params.get('jet_mean') is not None:
            self.jet_mean = np.array(params['jet_mean'])
            self.jet_std = np.array(params['jet_std'])
        if params.get('electron_mean') is not None:
            self.electron_mean = np.array(params['electron_mean'])
            self.electron_std = np.array(params['electron_std'])
