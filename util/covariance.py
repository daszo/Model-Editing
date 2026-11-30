"""Second-moment cache for the preserved corpus.

Extracted from the upstream DOME.py; the code is unchanged.
"""

from pathlib import Path
from typing import Callable, Dict, List, Tuple, Optional, Any
import hashlib
import json
import pandas as pd
import pickle
import sys
import torch




# ============================================================
# COVARIANCE CACHE MANAGEMENT
# ============================================================

class CovarianceManager:
    """
    Intelligent covariance matrix cache manager.

    Provides functionality to:
    1. Cache covariance matrices to disk intelligently
    2. Generate unique cache keys based on data content and model parameters
    3. Automatically detect stale caches
    4. Load and save covariance matrices with metadata

    The cache key is generated from:
    - Model name
    - Module name
    - Data file content hash (MD5)
    - Sample size
    - Data type

    This ensures cache invalidation when any of these parameters change.
    """

    def __init__(self, cache_dir: str = "cache/covariance"):
        """
        Initialize covariance cache manager.

        Args:
            cache_dir: Directory for storing cache files
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _generate_cache_key(
            self,
            model_name: str,
            module_name: str,
            cov_data_file: str,
            sample_size: int,
            dtype: str
    ) -> str:
        """
        Generate unique cache key for covariance matrix.

        Creates a fingerprint by hashing the data file content and
        combining it with model/module parameters.

        Args:
            model_name: Name of the model
            module_name: Name of the module
            cov_data_file: Path to data file
            sample_size: Number of samples
            dtype: Data type string

        Returns:
            Unique cache key string
        """
        # Hash data file content for cache invalidation
        try:
            with open(cov_data_file, 'r', encoding='utf-8') as f:
                file_content = f.read()
            file_hash = hashlib.md5(file_content.encode()).hexdigest()
        except Exception as e:
            print(f"Warning: Failed to hash data file {cov_data_file}: {e}")
            file_hash = "no_hash"

        # Construct cache key components
        cache_components = [
            model_name.replace("/", "_").replace("\\", "_"),
            module_name.replace(".", "_"),
            file_hash[:12],  # Use first 12 chars of hash
            str(sample_size),
            dtype
        ]

        return "_".join(cache_components)

    def _get_cache_filepath(self, cache_key: str) -> Path:
        """Get cache file path for covariance matrix."""
        return self.cache_dir / f"cov_{cache_key}.pkl"

    def _get_metadata_filepath(self, cache_key: str) -> Path:
        """Get metadata file path for cache entry."""
        return self.cache_dir / f"meta_{cache_key}.json"

    def save_covariance(
            self,
            covariance_matrix: torch.Tensor,
            cache_key: str,
            metadata: Optional[Dict[str, Any]] = None
    ):
        """
        Save covariance matrix to cache with metadata.

        Args:
            covariance_matrix: The covariance matrix to cache
            cache_key: Unique cache identifier
            metadata: Additional metadata to store
        """
        cache_filepath = self._get_cache_filepath(cache_key)
        metadata_filepath = self._get_metadata_filepath(cache_key)

        try:
            # Save covariance matrix
            with open(cache_filepath, 'wb') as f:
                pickle.dump(covariance_matrix.cpu(), f)

            # Prepare and save metadata
            if metadata is None:
                metadata = {}

            metadata.update({
                "cache_key": cache_key,
                "matrix_shape": list(covariance_matrix.shape),
                "matrix_dtype": str(covariance_matrix.dtype),
                "created_at": str(pd.Timestamp.now()) if 'pandas' in sys.modules else "unknown",
                "cache_version": "1.0"
            })

            with open(metadata_filepath, 'w') as f:
                json.dump(metadata, f, indent=2)

            print(f"✓ Covariance matrix cached at: {cache_filepath}")
            print(f"✓ Metadata saved at: {metadata_filepath}")

        except Exception as e:
            print(f"Error saving covariance to cache: {e}")
            # Clean up partial files
            for filepath in [cache_filepath, metadata_filepath]:
                if filepath.exists():
                    filepath.unlink()

    def load_covariance(self, cache_key: str) -> Optional[torch.Tensor]:
        """
        Load covariance matrix from cache.

        Args:
            cache_key: Unique cache identifier

        Returns:
            Covariance matrix if found, None otherwise
        """
        cache_filepath = self._get_cache_filepath(cache_key)
        metadata_filepath = self._get_metadata_filepath(cache_key)

        if not cache_filepath.exists():
            return None

        try:
            # Validate metadata if available
            if metadata_filepath.exists():
                with open(metadata_filepath, 'r') as f:
                    metadata = json.load(f)
                print(f"Loading cached covariance: {metadata.get('matrix_shape', 'unknown shape')}")

            # Load covariance matrix
            with open(cache_filepath, 'rb') as f:
                covariance_matrix = pickle.load(f)

            print(f"✓ Covariance matrix loaded from cache: {cache_filepath}")
            return covariance_matrix

        except Exception as e:
            print(f"Error loading covariance from cache: {e}")
            print(f"Cache file might be corrupted, will recompute...")
            # Remove corrupted cache files
            for filepath in [cache_filepath, metadata_filepath]:
                if filepath.exists():
                    try:
                        filepath.unlink()
                    except:
                        pass
            return None

    def cache_exists(self, cache_key: str) -> bool:
        """Check if cache exists for given key."""
        return self._get_cache_filepath(cache_key).exists()

    def clear_cache(self, cache_key: Optional[str] = None):
        """
        Clear cache files.

        Args:
            cache_key: Specific cache to clear, or None to clear all
        """
        if cache_key:
            # Clear specific cache
            cache_filepath = self._get_cache_filepath(cache_key)
            metadata_filepath = self._get_metadata_filepath(cache_key)
            for filepath in [cache_filepath, metadata_filepath]:
                if filepath.exists():
                    filepath.unlink()
                    print(f"Removed cache file: {filepath}")
        else:
            # Clear all caches
            for cache_file in self.cache_dir.glob("cov_*.pkl"):
                cache_file.unlink()
            for meta_file in self.cache_dir.glob("meta_*.json"):
                meta_file.unlink()
            print(f"Cleared all covariance cache in {self.cache_dir}")

    def list_cache(self):
        """List all cached covariance matrices with details."""
        cache_files = list(self.cache_dir.glob("cov_*.pkl"))
        print(f"Found {len(cache_files)} cached covariance matrices:")

        for cache_file in cache_files:
            cache_key = cache_file.stem.replace("cov_", "")
            metadata_file = self.cache_dir / f"meta_{cache_key}.json"

            file_size = cache_file.stat().st_size / (1024 * 1024)  # MB

            metadata_info = ""
            if metadata_file.exists():
                try:
                    with open(metadata_file, 'r') as f:
                        metadata = json.load(f)
                    shape = metadata.get('matrix_shape', 'unknown')
                    created = metadata.get('created_at', 'unknown')
                    metadata_info = f" | Shape: {shape} | Created: {created}"
                except:
                    metadata_info = " | Metadata error"

            print(f"  {cache_key} ({file_size:.1f}MB){metadata_info}")
