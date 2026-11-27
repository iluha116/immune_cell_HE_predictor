from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from immune_morphology.data.hest_expression import HestExpressionSource


def write_expression(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True)
    obs = pd.DataFrame(
        {
            "array_row": [0, 1],
            "array_col": [2, 3],
            "pxl_row_in_fullres": [10.0, 20.0],
            "pxl_col_in_fullres": [30.0, 40.0],
            "total_counts": values.sum(axis=1),
        },
        index=["barcode-b", "barcode-a"],
    )
    var = pd.DataFrame(index=["A", "B", "C"])
    ad.AnnData(X=sparse.csr_matrix(values), obs=obs, var=var).write_h5ad(path)


def test_hest_expression_source_validates_and_preserves_order(tmp_path: Path) -> None:
    write_expression(
        tmp_path / "st" / "sample.h5ad",
        np.asarray([[1.0, 2.0, 3.0], [4.0, 0.0, 1.0]], dtype=np.float32),
    )

    sample = HestExpressionSource(tmp_path, validation_chunk_size=1).load(
        "sample",
        ("C", "A"),
    )

    assert [spot.barcode for spot in sample.spot_ids] == ["barcode-b", "barcode-a"]
    assert sample.gene_names == ("C", "A")
    np.testing.assert_array_equal(
        sample.counts,
        np.asarray([[3.0, 1.0], [1.0, 4.0]], dtype=np.float32),
    )
    np.testing.assert_array_equal(sample.library_sizes, [6.0, 5.0])


def test_hest_expression_source_rejects_noninteger_expression(tmp_path: Path) -> None:
    write_expression(
        tmp_path / "st" / "sample.h5ad",
        np.asarray([[1.5, 2.0, 3.0], [4.0, 0.0, 1.0]], dtype=np.float32),
    )

    with pytest.raises(ValueError, match="not integer-valued raw counts"):
        HestExpressionSource(tmp_path).load("sample", ("A",))
