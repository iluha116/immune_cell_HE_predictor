"""Disk-aware acquisition and cleanup of HEST sample assets."""

import logging
import re
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

from immune_morphology.core.entities import SampleAssets

logger = logging.getLogger(__name__)

_SAFE_SAMPLE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")


class HestSampleAssetManager:
    """Materialize one HEST sample locally and remove only disposable patches."""

    def __init__(
        self,
        data_dir: Path,
        *,
        repo_id: str,
        revision: str,
        minimum_free_bytes: int = 2 * 1024**3,
    ) -> None:
        if minimum_free_bytes < 0:
            raise ValueError("minimum_free_bytes must not be negative")
        self._data_dir = data_dir
        self._repo_id = repo_id
        self._revision = revision
        self._minimum_free_bytes = minimum_free_bytes

    def acquire(self, sample_id: str) -> SampleAssets:
        """Download missing patch/expression assets for exactly one sample."""

        assets = self._assets(sample_id)
        if assets.patch_path.is_file() and assets.expression_path.is_file():
            logger.info("HEST assets are already local for %s", sample_id)
            return assets

        self._data_dir.mkdir(parents=True, exist_ok=True)
        free_bytes = shutil.disk_usage(self._data_dir).free
        if free_bytes < self._minimum_free_bytes:
            raise OSError(
                "Insufficient free disk space before downloading "
                f"{sample_id}: {free_bytes / 1024**3:.1f} GiB available, "
                f"{self._minimum_free_bytes / 1024**3:.1f} GiB required"
            )

        logger.info(
            "Downloading missing HEST assets for %s from %s at %s",
            sample_id,
            self._repo_id,
            self._revision,
        )
        snapshot_download(
            repo_id=self._repo_id,
            repo_type="dataset",
            revision=self._revision,
            local_dir=self._data_dir,
            allow_patterns=[
                f"patches/{sample_id}.h5",
                f"st/{sample_id}.h5ad",
                f"metadata/{sample_id}*",
                f"thumbnails/{sample_id}*",
                f"spatial_plots/{sample_id}*",
            ],
        )
        missing = [
            str(path)
            for path in (assets.patch_path, assets.expression_path)
            if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"HEST download for {sample_id} did not produce required files: {missing}"
            )
        return assets

    def delete_patch(self, sample_id: str) -> bool:
        """Permanently remove only the sample's patch HDF5, if present."""

        patch_path = self._assets(sample_id).patch_path
        if not patch_path.exists():
            return False
        expected_parent = (self._data_dir / "patches").resolve()
        if patch_path.parent.resolve() != expected_parent:
            raise ValueError(f"Refusing to delete an unexpected path: {patch_path}")
        size_bytes = patch_path.stat().st_size
        patch_path.unlink()
        logger.info(
            "Deleted validated patch source %s (%.1f MiB); expression data retained",
            patch_path,
            size_bytes / 1024**2,
        )
        return True

    def _assets(self, sample_id: str) -> SampleAssets:
        if not _SAFE_SAMPLE_ID.fullmatch(sample_id):
            raise ValueError(f"Unsafe HEST sample ID: {sample_id!r}")
        return SampleAssets(
            sample_id=sample_id,
            patch_path=self._data_dir / "patches" / f"{sample_id}.h5",
            expression_path=self._data_dir / "st" / f"{sample_id}.h5ad",
        )
