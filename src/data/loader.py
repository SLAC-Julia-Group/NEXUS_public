"""
Data loader for reading ATLAS ROOT files using uproot.
"""

import uproot
import numpy as np
import json
from pathlib import Path
from typing import List, Dict, Optional, Iterator, Tuple
from dataclasses import dataclass


@dataclass
class BranchGroup:
    """Configuration for a group of related branches."""
    prefix: str  # e.g., "InDetTrackParticlesAuxDyn"
    features: List[str]  # e.g., ["theta", "phi", "qOverP", "d0", "z0"]

    def get_branch_names(self) -> List[str]:
        """Get full branch names with prefix."""
        return [f"{self.prefix}.{feat}" for feat in self.features]


class ATLASDataLoader:
    """
    Loads ATLAS data from ROOT files (catalog JSON files).
    """

    def __init__(self, batch_size: int = 1000):
        """
        Initialize data loader.

        Args:
            batch_size: Number of events to read at once
        """
        self.batch_size = batch_size

    def read_catalog(self, catalog_path: Path) -> List[str]:
        """
        Read catalog file to get list of ROOT file URLs.

        Handles three cases:
        1. If catalog_path is a ROOT file path/URL, return it directly
        2. If catalog_path is a XRootD URL (starts with root://), return it directly
        3. If catalog_path is a .json file, read list of ROOT file URLs from it

        Args:
            catalog_path: Path to catalog file (.root, .json, or root:// URL)

        Returns:
            List of ROOT file URLs/paths
        """
        catalog_str = str(catalog_path)

        # If it's a ROOT file or XRootD URL, return it directly
        if catalog_str.endswith('.root') or catalog_str.startswith('root://') or '.root.' in catalog_str:
            return [catalog_str]

        # Otherwise, read JSON catalog
        with open(catalog_path, 'r') as f:
            catalog = json.load(f)

        # Catalog structure: list of dicts with 'pfn' (physical file name)
        root_files = [entry['pfn'] for entry in catalog if 'pfn' in entry]

        return root_files

    def get_available_branches(self, root_file_path: str) -> List[str]:
        """
        Get list of available branches in ROOT file.

        Args:
            root_file_path: Path or URL to ROOT file

        Returns:
            List of branch names
        """
        try:
            with uproot.open(root_file_path) as file:
                tree = file["CollectionTree"]
                return tree.keys()
        except Exception as e:
            print(f"Error reading {root_file_path}: {e}")
            return []

    def validate_branches(self, root_file_path: str,
                         required_branches: List[str]) -> Tuple[List[str], List[str]]:
        """
        Check which required branches are available in the file.

        Args:
            root_file_path: Path or URL to ROOT file
            required_branches: List of branch names to check

        Returns:
            Tuple of (available_branches, missing_branches)
        """
        available = set(self.get_available_branches(root_file_path))
        required = set(required_branches)

        available_branches = sorted(available & required)
        missing_branches = sorted(required - available)

        return available_branches, missing_branches

    def read_events(self, root_file_path: str,
                   branches: List[str],
                   event_limit: Optional[int] = None) -> Iterator[Dict[str, np.ndarray]]:
        """
        Read events from ROOT file in batches.

        Args:
            root_file_path: Path or URL to ROOT file
            branches: List of branch names to read
            event_limit: Maximum number of events to read (None = all)

        Yields:
            Dictionary mapping branch names to numpy arrays for each batch
        """
        try:
            with uproot.open(root_file_path) as file:
                tree = file["CollectionTree"]

                # Check which branches exist
                available_branches = set(tree.keys())
                valid_branches = [b for b in branches if b in available_branches]

                if not valid_branches:
                    print(f"Warning: No valid branches found in {root_file_path}")
                    return

                missing = set(branches) - set(valid_branches)
                if missing:
                    print(f"Warning: Missing branches: {missing}")

                # Read in batches
                num_entries = min(tree.num_entries, event_limit) if event_limit else tree.num_entries

                for batch_arrays in tree.iterate(
                    expressions=valid_branches,
                    library="np",
                    step_size=self.batch_size,
                    entry_stop=num_entries
                ):
                    yield batch_arrays

        except Exception as e:
            print(f"Error reading events from {root_file_path}: {e}")
            return

    def read_catalog_events(self, catalog_path: Path,
                           branches: List[str],
                           event_limit: Optional[int] = None,
                           file_limit: Optional[int] = None) -> Iterator[Dict[str, np.ndarray]]:
        """
        Read events from all ROOT files in a catalog.

        Args:
            catalog_path: Path to catalog JSON file
            branches: List of branch names to read
            event_limit: Maximum events per file (None = all)
            file_limit: Maximum number of files to read from catalog (None = all)

        Yields:
            Dictionary mapping branch names to numpy arrays for each batch
        """
        # Read catalog to get ROOT file URLs
        root_files = self.read_catalog(catalog_path)

        if file_limit:
            root_files = root_files[:file_limit]

        # Get catalog name for logging (handle both Path and str)
        catalog_name = Path(catalog_path).name if '/' in str(catalog_path) else str(catalog_path)[:50]
        print(f"Reading {len(root_files)} ROOT files from {catalog_name}")

        # Process each ROOT file
        events_read = 0
        for i, root_file in enumerate(root_files):
            if event_limit and events_read >= event_limit:
                break

            remaining_events = None
            if event_limit:
                remaining_events = event_limit - events_read

            for batch in self.read_events(root_file, branches, remaining_events):
                batch_size = len(next(iter(batch.values())))
                events_read += batch_size
                yield batch

                if event_limit and events_read >= event_limit:
                    break

        print(f"Read {events_read} events from {catalog_name}")

    def convert_awkward_to_numpy(self, awkward_array) -> np.ndarray:
        """
        Convert awkward array (variable-length) to list of numpy arrays.

        Args:
            awkward_array: Awkward array from uproot

        Returns:
            List of numpy arrays (one per event)
        """
        try:
            import awkward as ak
            # Convert to list of numpy arrays
            return [np.asarray(event) for event in awkward_array]
        except ImportError:
            # If awkward not available, try direct conversion
            return [np.asarray(event) for event in awkward_array]

    def read_multiple_catalogs(self, catalog_paths: List[Path],
                              branches: List[str],
                              event_limit_per_catalog: Optional[int] = None,
                              file_limit_per_catalog: Optional[int] = None) -> Iterator[Dict[str, np.ndarray]]:
        """
        Read events from multiple catalog files.

        Args:
            catalog_paths: List of catalog file paths
            branches: Branch names to read
            event_limit_per_catalog: Max events per catalog
            file_limit_per_catalog: Max files per catalog

        Yields:
            Batches of events from all catalogs
        """
        for catalog_path in catalog_paths:
            yield from self.read_catalog_events(
                catalog_path,
                branches,
                event_limit_per_catalog,
                file_limit_per_catalog
            )

    def read_event_metadata(self, root_file_path: str, dsid: str,
                          require_weights: bool = True) -> Dict[str, np.ndarray]:
        """
        Extract event-level metadata from ROOT file.

        Reads ATLAS PHYSLITE EventInfo branches:
        - EventInfoAuxDyn.mcEventWeights (vector<float>) - MC event weights
        - EventInfoAuxDyn.mcEventNumber - MC event number

        Args:
            root_file_path: Path or URL to ROOT file
            dsid: Dataset ID for this file (e.g., "700338")
            require_weights: If True, raise error if mcEventWeights missing

        Returns:
            Dictionary with:
                - 'weights': (n_events,) array of nominal event weights (first element)
                - 'event_numbers': (n_events,) array of MC event numbers
                - 'dsid': DSID string repeated for each event

        Raises:
            ValueError: If require_weights=True and mcEventWeights branch missing
        """
        metadata_branches = [
            'EventInfoAuxDyn.mcEventWeights',
            'EventInfoAuxDyn.mcEventNumber'
        ]

        try:
            with uproot.open(root_file_path) as file:
                tree = file["CollectionTree"]

                # Check branch availability
                available_branches = set(tree.keys())
                has_weights = 'EventInfoAuxDyn.mcEventWeights' in available_branches
                has_event_numbers = 'EventInfoAuxDyn.mcEventNumber' in available_branches

                # Validate weight requirement
                if require_weights and not has_weights:
                    raise ValueError(
                        f"SM MC mode requires mcEventWeights branch, but it's missing in {root_file_path}. "
                        f"Available EventInfo branches: {[b for b in available_branches if 'EventInfo' in b]}"
                    )

                # Read branches
                metadata = {}

                if has_weights:
                    # Read weight array (vector<float>)
                    weights_array = tree['EventInfoAuxDyn.mcEventWeights'].array(library='np')
                    # Extract nominal weight (first element of each event's weight vector)
                    metadata['weights'] = np.array([w[0] if len(w) > 0 else 1.0 for w in weights_array])
                else:
                    # If weights not required and not available, skip
                    metadata['weights'] = None

                if has_event_numbers:
                    metadata['event_numbers'] = tree['EventInfoAuxDyn.mcEventNumber'].array(library='np')
                else:
                    # Use placeholder if not available
                    n_events = len(metadata['weights']) if metadata['weights'] is not None else 0
                    metadata['event_numbers'] = np.arange(n_events, dtype=np.int64)

                # Add DSID for each event
                n_events = len(metadata['weights']) if metadata['weights'] is not None else len(metadata['event_numbers'])
                metadata['dsid'] = np.array([dsid] * n_events, dtype=object)

                return metadata

        except Exception as e:
            if require_weights:
                raise ValueError(f"Failed to read event metadata from {root_file_path}: {e}")
            else:
                print(f"Warning: Could not read event metadata from {root_file_path}: {e}")
                return {'weights': None, 'event_numbers': None, 'dsid': None}


def get_branch_groups() -> Dict[str, BranchGroup]:
    """
    Define standard branch groups for different object types.

    Returns:
        Dictionary mapping object type to BranchGroup
    """
    return {
        'tracks': BranchGroup(
            prefix="InDetTrackParticlesAuxDyn",
            features=["theta", "phi", "qOverP", "d0", "z0", "vz", "chiSquared"]
        ),
        'jets': BranchGroup(
            prefix="AnalysisJetsAuxDyn",
            features=["pt", "eta", "phi", "m"]
        ),
        'electrons': BranchGroup(
            prefix="AnalysisElectronsAuxDyn",
            features=["pt", "eta", "phi"]
        ),
        'muons': BranchGroup(
            prefix="AnalysisMuonsAuxDyn",
            features=["pt", "eta", "phi"]
        ),
        'photons': BranchGroup(
            prefix="AnalysisPhotonsAuxDyn",
            features=["pt", "eta", "phi"]
        )
    }


def main():
    """Example usage of data loader."""
    # Initialize loader
    loader = ATLASDataLoader(batch_size=100)

    # Define branches to read
    branch_groups = get_branch_groups()
    tracks = branch_groups['tracks']
    jets = branch_groups['jets']
    electrons = branch_groups['electrons']

    branches = tracks.get_branch_names() + jets.get_branch_names() + electrons.get_branch_names()

    print(f"Will read branches: {branches}")

    # Example: Read from a catalog (assuming it exists)
    catalog_path = Path("atlas_data/catalogs/run_311481_catalog_0.json")

    if not catalog_path.exists():
        print(f"Catalog not found: {catalog_path}")
        print("Please download data first using downloader.py")
        return

    # Read events
    event_count = 0
    for batch_idx, batch in enumerate(loader.read_catalog_events(
        catalog_path,
        branches,
        event_limit=1000  # Read only 1000 events for testing
    )):
        batch_size = len(next(iter(batch.values())))
        event_count += batch_size

        print(f"Batch {batch_idx}: {batch_size} events")

        # Show structure of first batch
        if batch_idx == 0:
            print("\nBatch structure:")
            for branch_name, data in batch.items():
                if hasattr(data, 'shape'):
                    print(f"  {branch_name}: shape={data.shape}, dtype={data.dtype}")
                else:
                    print(f"  {branch_name}: type={type(data)}, len={len(data)}")

    print(f"\nTotal events read: {event_count}")


if __name__ == "__main__":
    main()
