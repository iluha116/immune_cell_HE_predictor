from pathlib import Path

import pytest

from immune_morphology.data.hest_assets import HestSampleAssetManager


def make_manager(root: Path) -> HestSampleAssetManager:
    return HestSampleAssetManager(
        root,
        repo_id="test/hest",
        revision="test-revision",
        minimum_free_bytes=0,
    )


def test_delete_patch_preserves_expression_file(tmp_path: Path) -> None:
    patch_path = tmp_path / "patches" / "sample.h5"
    expression_path = tmp_path / "st" / "sample.h5ad"
    patch_path.parent.mkdir(parents=True)
    expression_path.parent.mkdir(parents=True)
    patch_path.write_bytes(b"patches")
    expression_path.write_bytes(b"expression")

    deleted = make_manager(tmp_path).delete_patch("sample")

    assert deleted
    assert not patch_path.exists()
    assert expression_path.read_bytes() == b"expression"


def test_acquire_downloads_only_required_sample_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def fake_snapshot_download(**kwargs: object) -> str:
        captured.update(kwargs)
        local_dir = Path(str(kwargs["local_dir"]))
        (local_dir / "patches").mkdir(parents=True)
        (local_dir / "st").mkdir(parents=True)
        (local_dir / "patches" / "sample.h5").write_bytes(b"patches")
        (local_dir / "st" / "sample.h5ad").write_bytes(b"expression")
        return str(local_dir)

    monkeypatch.setattr(
        "immune_morphology.data.hest_assets.snapshot_download",
        fake_snapshot_download,
    )

    assets = make_manager(tmp_path).acquire("sample")

    assert assets.patch_path.is_file()
    assert assets.expression_path.is_file()
    assert captured["repo_id"] == "test/hest"
    assert captured["revision"] == "test-revision"
    assert captured["allow_patterns"] == [
        "patches/sample.h5",
        "st/sample.h5ad",
        "metadata/sample*",
        "thumbnails/sample*",
        "spatial_plots/sample*",
    ]


def test_asset_manager_rejects_unsafe_sample_id(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsafe"):
        make_manager(tmp_path).acquire("../other")
