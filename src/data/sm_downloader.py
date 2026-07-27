"""
SM MC Data Downloader using atlasopenmagic.

Downloads Standard Model Monte Carlo datasets from ATLAS Open Data
and tracks metadata (cross-section, kFactor, genFiltEff, etc.).
"""

import json
import requests
from pathlib import Path
from typing import List, Dict, Optional, Any
from tqdm import tqdm


class SMDataDownloader:
    """Download SM MC datasets using atlasopenmagic API."""

    def __init__(self, release: str = '2024r-pp', data_dir: str = 'atlas_data/sm_mc'):
        """
        Initialize SM MC downloader.

        Args:
            release: atlasopenmagic release (e.g., '2024r-pp')
            data_dir: Directory to store downloaded files
        """
        try:
            import atlasopenmagic as atom
            self.atom = atom
        except ImportError:
            raise ImportError(
                "atlasopenmagic is required for SM MC download. "
                "Install with: pip install atlasopenmagic"
            )

        self.release = release
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # Set release
        self.atom.set_release(release)
        print(f"SM MC Downloader initialized with release: {release}")

    def get_metadata(self, dsid: str) -> Dict[str, Any]:
        """
        Fetch metadata for a DSID from atlasopenmagic.

        Args:
            dsid: Dataset ID (e.g., "700338")

        Returns:
            Dictionary with keys:
                - physics_short: Physics process name
                - cross_section_pb: Cross-section in pb
                - kFactor: K-factor (NLO correction)
                - genFiltEff: Generator filter efficiency
                - sumOfWeights: Sum of MC event weights
                - nEvents: Total number of events
                - process: Process description
                - generator: MC generator name
                - keywords: List of tags
                - ... (other metadata fields)
        """
        try:
            metadata = self.atom.get_metadata(dsid)
            return metadata
        except Exception as e:
            raise ValueError(f"Failed to fetch metadata for DSID {dsid}: {e}")

    def get_file_urls(self, dsid: str, limit: Optional[int] = None,
                     skim: str = '', protocol: str = 'https') -> List[str]:
        """
        Get ROOT file URLs for a DSID.

        Args:
            dsid: Dataset ID
            limit: Maximum number of files to return (None = all)
            skim: Optional skim specification (empty string = 'noskim')
            protocol: URL protocol ('https', 'root', or 'eos')

        Returns:
            List of ROOT file URLs
        """
        try:
            # Use 'noskim' when skim is empty
            skim_param = skim if skim else 'noskim'

            # Get URLs with specified protocol
            urls = self.atom.get_urls(dsid, skim=skim_param, protocol=protocol, cache=False)

            if limit is not None:
                urls = urls[:limit]
            return urls
        except Exception as e:
            raise ValueError(f"Failed to fetch URLs for DSID {dsid}: {e}")

    def download_file(self, url: str, output_path: Path, force: bool = False) -> bool:
        """
        Download a file from URL to local path with progress bar.

        Args:
            url: Source URL (HTTP or HTTPS)
            output_path: Local path to save file
            force: If True, re-download even if file exists

        Returns:
            True if downloaded, False if skipped (already exists)
        """
        # Check if file already exists
        if output_path.exists() and not force:
            print(f"  ✓ Already exists: {output_path.name}")
            return False

        # Create parent directory
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Download with progress bar
        try:
            response = requests.get(url, stream=True, timeout=60)
            response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))
            block_size = 8192

            with open(output_path, 'wb') as f, tqdm(
                total=total_size,
                unit='B',
                unit_scale=True,
                unit_divisor=1024,
                desc=f"  Downloading {output_path.name}"
            ) as pbar:
                for chunk in response.iter_content(chunk_size=block_size):
                    if chunk:
                        f.write(chunk)
                        pbar.update(len(chunk))

            return True

        except requests.exceptions.RequestException as e:
            if output_path.exists():
                output_path.unlink()  # Remove partial file
            raise RuntimeError(f"Failed to download {url}: {e}")

    def count_events_in_file(self, file_path: str) -> int:
        """
        Count total events in a ROOT file without loading data.

        Args:
            file_path: Path or URL to ROOT file

        Returns:
            Number of events in file
        """
        try:
            import uproot
            with uproot.open(file_path) as f:
                tree = f["CollectionTree"]
                return tree.num_entries
        except Exception as e:
            print(f"    Warning: Failed to count events in {file_path}: {e}")
            return 0

    def download_sm_dataset(
        self,
        dsids: List[str],
        skim: str = '',
        files_per_dsid: Optional[int] = None,
        events_per_dsid: Optional[int] = None,
        total_event_limit: Optional[int] = None,
        download_files: bool = True
    ) -> Dict[str, Any]:
        """
        Download SM MC datasets for given DSIDs with three-level event limits.

        Event limits applied in this order:
        1. files_per_dsid: Maximum files per DSID (catalog_limit in config)
        2. events_per_dsid: Maximum events per DSID (download stops when reached)
        3. total_event_limit: Maximum total events across all DSIDs (truncate by DSID order)

        Args:
            dsids: List of dataset IDs (e.g., ["700338", "700339"])
            skim: Optional skim specification
            files_per_dsid: Per-DSID file limit (None = unlimited)
            events_per_dsid: Per-DSID event limit (None = unlimited)
            total_event_limit: Global event limit for all DSIDs (None = unlimited)
            download_files: If True, download files via HTTPS to local storage.
                          If False, return HTTPS URLs directly (for remote access).

        Returns:
            Dictionary with:
                - 'files': List of (file_path, dsid) tuples
                  - If download_files=True: local file paths
                  - If download_files=False: HTTPS URLs
                - 'metadata': Dict mapping dsid to metadata dict
                - 'event_counts': Dict mapping dsid to total events loaded
        """
        if not dsids:
            raise ValueError("No DSIDs specified")

        print(f"\nSM MC Dataset Download")
        print("=" * 80)
        print(f"Release: {self.release}")
        print(f"DSIDs: {dsids}")
        print(f"Files per DSID: {files_per_dsid if files_per_dsid else 'unlimited'}")
        print(f"Events per DSID: {events_per_dsid if events_per_dsid else 'unlimited'}")
        print(f"Total event limit: {total_event_limit if total_event_limit else 'unlimited'}")
        print(f"Download mode: {'HTTPS (local files)' if download_files else 'HTTPS (remote)'}")
        print("=" * 80)

        file_list = []
        metadata_dict = {}
        event_counts = {}  # Track event counts per DSID

        for dsid in dsids:
            print(f"\nProcessing DSID {dsid}...")

            # Fetch metadata
            try:
                metadata = self.get_metadata(dsid)
                metadata_dict[dsid] = metadata

                # Print key metadata
                print(f"  Process: {metadata.get('physics_short', 'N/A')}")
                print(f"  Cross-section: {metadata.get('cross_section_pb', 'N/A')} pb")
                print(f"  kFactor: {metadata.get('kFactor', 'N/A')}")
                print(f"  genFiltEff: {metadata.get('genFiltEff', 'N/A')}")
                print(f"  Generator: {metadata.get('generator', 'N/A')}")

            except Exception as e:
                print(f"  Warning: Failed to fetch metadata: {e}")
                metadata_dict[dsid] = {}

            # Get file URLs
            try:
                https_urls = self.get_file_urls(
                    dsid,
                    limit=files_per_dsid,
                    skim=skim,
                    protocol='https'
                )
                print(f"  Files found: {len(https_urls)}")

                dsid_event_count = 0  # Track events for this DSID
                dsid_files = []       # Track files for this DSID

                if download_files:
                    # Download files via HTTPS to local storage
                    dsid_dir = self.data_dir / dsid
                    dsid_dir.mkdir(parents=True, exist_ok=True)

                    print(f"  Downloading to: {dsid_dir}")

                    for i, https_url in enumerate(https_urls, 1):
                        # Check if we've reached per-DSID event limit
                        if events_per_dsid is not None and dsid_event_count >= events_per_dsid:
                            print(f"  Reached per-DSID event limit ({events_per_dsid}), stopping")
                            break

                        # Extract filename from URL
                        filename = https_url.split('/')[-1]
                        local_path = dsid_dir / filename

                        print(f"  [{i}/{len(https_urls)}] {filename}")

                        try:
                            downloaded = self.download_file(https_url, local_path)
                            if downloaded:
                                file_size_mb = local_path.stat().st_size / 1024 / 1024
                                print(f"    ✓ Downloaded ({file_size_mb:.1f} MB)")

                            # Count events in this file
                            n_events = self.count_events_in_file(str(local_path))
                            print(f"    Events: {n_events}")
                            dsid_event_count += n_events

                            # Add local path to file list
                            dsid_files.append((str(local_path), dsid))

                        except Exception as e:
                            print(f"    ✗ Failed to download: {e}")
                            continue

                else:
                    # Return HTTPS URLs directly (no download)
                    # Note: Event counting requires downloading/accessing files
                    print("  Warning: Event counting not available without download")
                    for url in https_urls:
                        dsid_files.append((url, dsid))

                # Store event count for this DSID
                event_counts[dsid] = dsid_event_count
                file_list.extend(dsid_files)
                print(f"  Total events for DSID {dsid}: {dsid_event_count}")

            except Exception as e:
                print(f"  Warning: Failed to fetch file URLs: {e}")
                continue

        print(f"\n{'=' * 80}")
        print(f"Total files: {len(file_list)}")
        print(f"Total DSIDs: {len(metadata_dict)}")
        total_events = sum(event_counts.values())
        print(f"Total events (before any truncation): {total_events}")

        # Apply global event limit if specified (Note: truncation happens in prepare_data.py)
        if total_event_limit is not None and total_events > total_event_limit:
            print(f"Note: Global event limit ({total_event_limit}) will be applied during data preparation")

        print(f"{'=' * 80}")

        # Save index
        self.save_index(dsids, metadata_dict)

        return {
            'files': file_list,
            'metadata': metadata_dict,
            'event_counts': event_counts
        }

    def save_index(self, dsids: List[str], metadata: Dict[str, Dict]) -> None:
        """
        Save SM MC index file.

        Args:
            dsids: List of DSIDs
            metadata: Metadata dictionary
        """
        index_path = self.data_dir / "sm_mc_index.json"

        index_data = {
            'release': self.release,
            'dsids': dsids,
            'metadata_summary': {
                dsid: {
                    'physics_short': meta.get('physics_short', 'N/A'),
                    'process': meta.get('process', 'N/A'),
                    'nEvents': meta.get('nEvents', 0)
                }
                for dsid, meta in metadata.items()
            }
        }

        with open(index_path, 'w') as f:
            json.dump(index_data, f, indent=2)

        print(f"\nIndex saved to: {index_path}")

    def save_metadata_json(self, metadata: Dict[str, Dict], output_path: Path) -> None:
        """
        Save DSID metadata to JSON file.

        Args:
            metadata: Dictionary mapping DSID to metadata
            output_path: Path to save JSON file
        """
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        print(f"Metadata saved to: {output_path}")
