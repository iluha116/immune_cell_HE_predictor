"""Backed HEST expression adapter for target-quality auditing."""

import logging
from pathlib import Path
from typing import Any, cast

import anndata as ad
import numpy as np
from scipy import sparse

from immune_morphology.core.entities import ExpressionQcSample, SpotIdentifier
from immune_morphology.data.hest_expression import validate_raw_count_values

logger = logging.getLogger(__name__)


class HestExpressionQcSource:
    """Load signature genes while deriving QC values from the full count matrix."""

    def __init__(self, data_dir: Path, chunk_size: int = 512) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        self._data_dir = data_dir
        self._chunk_size = chunk_size

    def load(
        self,
        sample_id: str,
        gene_names: tuple[str, ...],
    ) -> ExpressionQcSample:
        """Validate raw counts and return selected counts plus per-spot QC."""

        if not gene_names or len(gene_names) != len(set(gene_names)):
            raise ValueError("Requested QC genes must be non-empty and unique")
        path = self._data_dir / "st" / f"{sample_id}.h5ad"
        logger.info("Auditing raw expression for %s", sample_id)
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
                    f"QC genes are missing from {sample_id}: {missing_genes}"
                )

            matrix = cast(Any, adata.X)
            indices = [int(adata.var_names.get_loc(gene)) for gene in gene_names]
            selected_counts = np.empty(
                (adata.n_obs, len(gene_names)),
                dtype=np.float32,
            )
            library_sizes = np.empty(adata.n_obs, dtype=np.float64)
            detected_gene_counts = np.empty(adata.n_obs, dtype=np.int64)
            for start in range(0, adata.n_obs, self._chunk_size):
                end = min(start + self._chunk_size, adata.n_obs)
                block = matrix[start:end]
                if sparse.issparse(block):
                    sparse_block = cast(Any, block)
                    values = np.asarray(sparse_block.data)
                    library_sizes[start:end] = np.asarray(
                        sparse_block.sum(axis=1)
                    ).reshape(-1)
                    detected_gene_counts[start:end] = np.asarray(
                        (sparse_block > 0).sum(axis=1),
                        dtype=np.int64,
                    ).reshape(-1)
                    selected_counts[start:end] = np.asarray(
                        sparse_block[:, indices].toarray(),
                        dtype=np.float32,
                    )
                else:
                    dense_block = np.asarray(block)
                    values = dense_block.reshape(-1)
                    library_sizes[start:end] = dense_block.sum(axis=1)
                    detected_gene_counts[start:end] = np.count_nonzero(
                        dense_block,
                        axis=1,
                    )
                    selected_counts[start:end] = np.asarray(
                        dense_block[:, indices],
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

            result = ExpressionQcSample(
                spot_ids=tuple(
                    SpotIdentifier(sample_id, str(barcode))
                    for barcode in adata.obs_names
                ),
                gene_names=gene_names,
                counts=selected_counts,
                library_sizes=np.asarray(library_sizes, dtype=np.float32),
                detected_gene_counts=detected_gene_counts,
                total_gene_count=adata.n_vars,
            )
            logger.info(
                "Audited %d observations and %d genes for %s",
                adata.n_obs,
                adata.n_vars,
                sample_id,
            )
            return result
        finally:
            adata.file.close()

    def gene_coverage(
        self,
        sample_id: str,
        gene_names: tuple[str, ...],
    ) -> dict[str, bool]:
        """Report identifier coverage without reading the expression matrix."""

        path = self._data_dir / "st" / f"{sample_id}.h5ad"
        adata = ad.read_h5ad(path, backed="r")
        try:
            available = set(str(name) for name in adata.var_names)
            return {gene: gene in available for gene in gene_names}
        finally:
            adata.file.close()
