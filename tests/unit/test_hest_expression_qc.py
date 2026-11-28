from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from immune_morphology.data.hest_expression_qc import HestExpressionQcSource


def test_qc_source_reads_selected_genes_and_full_matrix_depth(tmp_path: Path) -> None:
    values = np.asarray(
        [[1.0, 0.0, 3.0], [0.0, 2.0, 1.0]],
        dtype=np.float32,
    )
    obs = pd.DataFrame(
        {"total_counts": values.sum(axis=1)},
        index=["barcode-b", "barcode-a"],
    )
    var = pd.DataFrame(index=["A", "B", "C"])
    path = tmp_path / "st" / "sample.h5ad"
    path.parent.mkdir(parents=True)
    ad.AnnData(X=sparse.csr_matrix(values), obs=obs, var=var).write_h5ad(path)
    source = HestExpressionQcSource(tmp_path, chunk_size=1)

    sample = source.load("sample", ("C", "A"))

    assert [spot.barcode for spot in sample.spot_ids] == ["barcode-b", "barcode-a"]
    np.testing.assert_array_equal(sample.counts, [[3.0, 1.0], [1.0, 0.0]])
    np.testing.assert_array_equal(sample.library_sizes, [4.0, 3.0])
    np.testing.assert_array_equal(sample.detected_gene_counts, [2, 2])
    assert sample.total_gene_count == 3
    assert source.gene_coverage("sample", ("A", "missing")) == {
        "A": True,
        "missing": False,
    }
