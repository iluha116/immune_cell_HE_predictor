"""Backed AnnData adapter for validated HEST raw-count expression."""

import logging
from pathlib import Path
from typing import Any, cast

import anndata as ad
import numpy as np
from scipy import sparse

from immune_morphology.core.entities import ExpressionSample, SpotIdentifier

logger = logging.getLogger(__name__)


def validate_raw_count_values(
    values: np.ndarray[Any, Any],
    sample_id: str,
) -> None:
    """Reject values that are incompatible with an integer raw-count matrix."""

    if not np.isfinite(values).all():
        raise ValueError(f"Expression contains non-finite values in {sample_id}")
    if np.any(values < 0):
        raise ValueError(f"Expression contains negative counts in {sample_id}")
    if not np.equal(values, np.floor(values)).all():
        raise ValueError(f"Expression is not integer-valued raw counts in {sample_id}")


class HestExpressionSource:
    """Load requested genes while validating the full sparse count matrix."""

    _ARRAY_COLUMNS = ("array_row", "array_col")
    _PIXEL_COLUMNS = ("pxl_row_in_fullres", "pxl_col_in_fullres")

    def __init__(self, data_dir: Path, validation_chunk_size: int = 512) -> None:
        if validation_chunk_size <= 0:
            raise ValueError("validation_chunk_size must be positive")
        self._data_dir = data_dir
        self._validation_chunk_size = validation_chunk_size

    def load(
        self,
        sample_id: str,
        gene_names: tuple[str, ...],
    ) -> ExpressionSample:
        """Validate raw counts and load a small requested gene matrix."""

        if not gene_names or len(gene_names) != len(set(gene_names)):
            raise ValueError("Requested gene names must be non-empty and unique")
        path = self._data_dir / "st" / f"{sample_id}.h5ad"
        logger.info("Validating raw expression for %s", sample_id)
        adata = ad.read_h5ad(path, backed="r")
        try:
            if adata.X is None:
                raise ValueError(f"Expression matrix is missing in {path}")
            if not adata.obs_names.is_unique:
                raise ValueError(f"Observation barcodes are not unique in {path}")
            if not adata.var_names.is_unique:
                raise ValueError(f"Gene identifiers are not unique in {path}")
            missing_genes = sorted(set(gene_names) - set(adata.var_names))
            if missing_genes:
                raise ValueError(
                    f"Signature genes are missing from {sample_id}: {missing_genes}"
                )
            required_columns = set(self._ARRAY_COLUMNS + self._PIXEL_COLUMNS)
            missing_columns = sorted(required_columns - set(adata.obs.columns))
            if missing_columns:
                raise ValueError(
                    f"Spatial coordinate columns are missing from {sample_id}: "
                    f"{missing_columns}"
                )

            matrix = cast(Any, adata.X)
            gene_indices = [int(adata.var_names.get_loc(gene)) for gene in gene_names]
            selected_counts = np.empty(
                (adata.n_obs, len(gene_names)),
                dtype=np.float32,
            )
            library_sizes = np.empty(adata.n_obs, dtype=np.float64)
            for start in range(0, adata.n_obs, self._validation_chunk_size):
                end = min(start + self._validation_chunk_size, adata.n_obs)
                block = matrix[start:end]
                if sparse.issparse(block):
                    sparse_block = cast(Any, block)
                    values = np.asarray(sparse_block.data)
                    library_sizes[start:end] = np.asarray(
                        sparse_block.sum(axis=1)
                    ).reshape(-1)
                    selected_counts[start:end] = np.asarray(
                        sparse_block[:, gene_indices].toarray(),
                        dtype=np.float32,
                    )
                else:
                    dense_block = np.asarray(block)
                    values = dense_block.reshape(-1)
                    library_sizes[start:end] = dense_block.sum(axis=1)
                    selected_counts[start:end] = np.asarray(
                        dense_block[:, gene_indices],
                        dtype=np.float32,
                    )
                validate_raw_count_values(values, sample_id)

            if np.any(library_sizes <= 0) or not np.isfinite(library_sizes).all():
                raise ValueError(f"Invalid or zero library sizes in {sample_id}")
            if "total_counts" in adata.obs:
                annotated_totals = np.asarray(
                    adata.obs["total_counts"],
                    dtype=np.float64,
                )
                if not np.allclose(
                    library_sizes,
                    annotated_totals,
                    rtol=1e-5,
                    atol=1e-3,
                ):
                    raise ValueError(
                        f"Computed counts disagree with obs.total_counts in {sample_id}"
                    )

            raw_array_coordinates = np.asarray(
                adata.obs.loc[:, list(self._ARRAY_COLUMNS)],
                dtype=np.float64,
            )
            pixel_coordinates = np.asarray(
                adata.obs.loc[:, list(self._PIXEL_COLUMNS)],
                dtype=np.float32,
            )
            if (
                not np.isfinite(raw_array_coordinates).all()
                or not np.isfinite(pixel_coordinates).all()
            ):
                raise ValueError(
                    f"Spatial coordinates contain missing values in {sample_id}"
                )
            if not np.equal(
                raw_array_coordinates,
                np.floor(raw_array_coordinates),
            ).all():
                raise ValueError(
                    f"Array coordinates are not integer-valued in {sample_id}"
                )

            spot_ids = tuple(
                SpotIdentifier(sample_id=sample_id, barcode=str(barcode))
                for barcode in adata.obs_names
            )
            logger.info(
                "Validated %d observations and %d genes for %s",
                adata.n_obs,
                adata.n_vars,
                sample_id,
            )
            return ExpressionSample(
                spot_ids=spot_ids,
                gene_names=gene_names,
                counts=selected_counts,
                library_sizes=np.asarray(library_sizes, dtype=np.float32),
                array_coordinates=np.asarray(raw_array_coordinates, dtype=np.int64),
                pixel_coordinates=pixel_coordinates,
            )
        finally:
            adata.file.close()
