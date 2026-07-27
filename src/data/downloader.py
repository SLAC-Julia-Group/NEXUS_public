"""
Data downloader for ATLAS Open Data from CERN Open Data Portal.
"""

import os
import json
import requests
from pathlib import Path
from typing import List, Optional, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm


class ATLASDataDownloader:
    """
    Downloads ATLAS data from CERN Open Data Portal with parallel downloading support.
    """

    BASE_URL = "https://opendata.cern.ch"
    BACKGROUND_RECORD_ID = "80001"  # ATLAS background data record ID
    SIGNAL_RECORD_ID = "80011"      # ATLAS signal/BSM data record ID

    def __init__(self, data_dir: str = "atlas_data", num_workers: int = 4):
        """
        Initialize downloader.

        Args:
            data_dir: Directory to store downloaded data
            num_workers: Number of parallel download workers
        """
        self.data_dir = Path(data_dir)
        self.catalogs_dir = self.data_dir / "catalogs"
        self.signal_catalogs_dir = self.data_dir / "signal_catalogs"
        self.num_workers = num_workers

        # Create directories
        self.catalogs_dir.mkdir(parents=True, exist_ok=True)
        self.signal_catalogs_dir.mkdir(parents=True, exist_ok=True)

    def download_file(self, url: str, save_path: Path,
                     desc: Optional[str] = None) -> bool:
        """
        Download a single file from URL.

        Args:
            url: URL to download from
            save_path: Local path to save file
            desc: Description for progress bar

        Returns:
            True if download successful, False otherwise
        """
        # Skip if file already exists
        if save_path.exists():
            return True

        try:
            response = requests.get(url, stream=True, timeout=300)
            response.raise_for_status()

            total_size = int(response.headers.get('content-length', 0))

            # Create parent directory if needed
            save_path.parent.mkdir(parents=True, exist_ok=True)

            # Download with progress bar
            with open(save_path, 'wb') as f:
                if total_size > 0:
                    pbar = tqdm(total=total_size, unit='B', unit_scale=True,
                               desc=desc or save_path.name, leave=False)
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)
                            pbar.update(len(chunk))
                    pbar.close()
                else:
                    # No content length, just download
                    for chunk in response.iter_content(chunk_size=8192):
                        if chunk:
                            f.write(chunk)

            return True

        except Exception as e:
            print(f"Error downloading {url}: {e}")
            # Clean up partial download
            if save_path.exists():
                save_path.unlink()
            return False

    def get_catalog_url(self, run_number: str, file_index: int) -> str:
        """
        Construct URL for a background catalog file.

        Args:
            run_number: ATLAS run number (e.g., "00311481")
            file_index: Catalog file index

        Returns:
            Full URL to catalog file
        """
        # Pad run number to 8 digits
        padded_run = run_number.zfill(8)
        filename = f"data16_13TeV_Run_{padded_run}_file_index.json_{file_index}"
        url = f"{self.BASE_URL}/record/{self.BACKGROUND_RECORD_ID}/files/{filename}"
        return url

    def download_run_catalogs(self, run_number: str, num_catalogs: int,
                             catalog_limit: Optional[int] = None) -> List[Path]:
        """
        Download catalogs for a specific run number.

        Args:
            run_number: ATLAS run number
            num_catalogs: Total number of catalogs available
            catalog_limit: Maximum number of catalogs to download (None = all)

        Returns:
            List of downloaded catalog file paths
        """
        num_to_download = min(num_catalogs, catalog_limit) if catalog_limit else num_catalogs

        print(f"Downloading {num_to_download} catalogs for run {run_number}...")

        downloaded_paths = []

        # Prepare download tasks
        tasks = []
        for i in range(num_to_download):
            url = self.get_catalog_url(run_number, i)
            save_path = self.catalogs_dir / f"run_{run_number}_catalog_{i}.root"
            tasks.append((url, save_path))

        # Download in parallel
        with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
            futures = {
                executor.submit(self.download_file, url, path,
                              desc=f"Run {run_number} [{i}/{num_to_download}]"):
                (path, i)
                for i, (url, path) in enumerate(tasks)
            }

            for future in tqdm(as_completed(futures), total=len(futures),
                             desc=f"Run {run_number}"):
                path, idx = futures[future]
                success = future.result()
                if success:
                    downloaded_paths.append(path)

        print(f"Downloaded {len(downloaded_paths)}/{num_to_download} catalogs for run {run_number}")
        return downloaded_paths

    def download_signal_catalogs(self, signal_key: str,
                                  catalog_name: str,
                                  catalog_limit: Optional[int] = None) -> List[Path]:
        """
        Download signal catalogs (may have multiple files).

        Args:
            signal_key: Signal identifier (e.g., "zprime_tt")
            catalog_name: Full catalog name from atlas_index.json
            catalog_limit: Maximum number of catalogs to download (None = all)

        Returns:
            List of downloaded catalog file paths
        """
        print(f"Downloading signal catalog: {signal_key}")

        downloaded_paths = []
        file_index = 0

        # Try downloading catalogs with indices 0, 1, 2, ... until we hit 404 or reach limit
        while True:
            if catalog_limit and file_index >= catalog_limit:
                break

            # Signal files have format: {catalog_name}_file_index.json_{index}
            filename = f"{catalog_name}_file_index.json_{file_index}"
            url = f"{self.BASE_URL}/record/{self.SIGNAL_RECORD_ID}/files/{filename}"
            save_path = self.signal_catalogs_dir / f"{signal_key}_catalog_{file_index}.root"

            # Skip if already exists
            if save_path.exists():
                print(f"  Catalog {file_index} already exists, skipping")
                downloaded_paths.append(save_path)
                file_index += 1
                continue

            desc = f"{signal_key} [{file_index}]"
            success = self.download_file(url, save_path, desc=desc)

            if success:
                downloaded_paths.append(save_path)
                file_index += 1
            else:
                # 404 means no more catalogs available
                break

        print(f"Downloaded {len(downloaded_paths)} catalog(s) for {signal_key}")
        return downloaded_paths

    def load_atlas_index(self, index_path: str = None) -> Dict:
        """
        Load ATLAS index file containing run numbers and catalog information.

        Args:
            index_path: Path to atlas_index.json (if None, looks in hep_foundation)

        Returns:
            Dictionary with catalog_counts and signal_catalogs
        """
        if index_path is None:
            # Try to find in local atlas_data or hep_foundation project
            possible_paths = [
                Path("atlas_data/atlas_index.json"),
                Path("../hep_foundation/atlas_data/atlas_index.json"),
                Path("../../hep_foundation/atlas_data/atlas_index.json"),
            ]
            for path in possible_paths:
                if path.exists():
                    index_path = path
                    break

        if index_path is None or not Path(index_path).exists():
            raise FileNotFoundError(
                "Could not find atlas_index.json. Please provide path or copy from hep_foundation."
            )

        with open(index_path, 'r') as f:
            return json.load(f)

    def download_dataset(self, run_numbers: List[str],
                        signal_keys: Optional[List[str]] = None,
                        catalog_limit: Optional[int] = None,
                        atlas_index_path: Optional[str] = None) -> Dict[str, List[Path]]:
        """
        Download complete dataset including background runs and signal samples.

        Args:
            run_numbers: List of ATLAS run numbers to download
            signal_keys: List of signal identifiers to download (optional)
            catalog_limit: Maximum catalogs per run
            atlas_index_path: Path to atlas_index.json

        Returns:
            Dictionary with 'background' and 'signal' keys containing file paths
        """
        # Load atlas index
        atlas_index = self.load_atlas_index(atlas_index_path)
        catalog_counts = atlas_index.get('catalog_counts', {})
        signal_catalogs = atlas_index.get('signal_catalogs', {})

        downloaded = {
            'background': [],
            'signal': []
        }

        # Download background runs
        for run_number in run_numbers:
            if run_number not in catalog_counts:
                print(f"Warning: Run {run_number} not found in atlas_index")
                continue

            num_catalogs = catalog_counts[run_number]
            paths = self.download_run_catalogs(run_number, num_catalogs, catalog_limit)
            downloaded['background'].extend(paths)

        # Download signal samples
        if signal_keys:
            for signal_key in signal_keys:
                if signal_key not in signal_catalogs:
                    print(f"Warning: Signal {signal_key} not found in atlas_index")
                    continue

                catalog_name = signal_catalogs[signal_key]
                paths = self.download_signal_catalogs(signal_key, catalog_name, catalog_limit)
                downloaded['signal'].extend(paths)

        print(f"\nDownload complete:")
        print(f"  Background catalogs: {len(downloaded['background'])}")
        print(f"  Signal catalogs: {len(downloaded['signal'])}")

        return downloaded


def main():
    """Example usage of downloader."""
    # Initialize downloader
    downloader = ATLASDataDownloader(data_dir="atlas_data", num_workers=4)

    # Example: Download a few catalogs from specific runs
    run_numbers = ["311481", "311473"]  # Example run numbers
    signal_keys = ["zprime_tt"]  # Example signal

    downloaded = downloader.download_dataset(
        run_numbers=run_numbers,
        signal_keys=signal_keys,
        catalog_limit=2  # Download only first 2 catalogs per run for testing
    )

    print(f"\nDownloaded files:")
    for key, paths in downloaded.items():
        print(f"\n{key.upper()}:")
        for path in paths[:5]:  # Show first 5
            print(f"  {path}")


if __name__ == "__main__":
    main()
