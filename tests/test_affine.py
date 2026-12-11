"""Tests for :any:`Dataset.affine` and its loss on formats that cannot hold one.

The OME-Zarr 0.6 side of the affine lives in ``test_zarr_0_6.py``; this covers the ``Dataset`` API
itself and the warning every other writer raises.
"""

import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest

import anu_ctlab_io
from anu_ctlab_io.raw import dataset_to_raw

try:
    import anu_ctlab_io.netcdf

    _HAS_NETCDF = True
except ImportError:
    _HAS_NETCDF = False

try:
    import anu_ctlab_io.zarr
    from anu_ctlab_io.zarr import OMEZarrVersion

    _HAS_ZARR = True
except ImportError:
    _HAS_ZARR = False

SHAPE = (4, 6, 8)


# ---------------------------------------------------------------------------------------------
# Dataset API
# ---------------------------------------------------------------------------------------------


def test_affine_must_be_square_and_match_the_dimensions(_make_dataset):
    with pytest.raises(ValueError, match="homogeneous matrix"):
        _make_dataset(SHAPE, affine=np.eye(3))


def test_from_modified_preserves_the_affine(_make_dataset, rigid_affine):
    dataset, _ = _make_dataset(SHAPE, affine=rigid_affine)
    modified = anu_ctlab_io.Dataset.from_modified(dataset, data=dataset.data[:2])
    assert np.allclose(modified.affine, rigid_affine)


def test_the_affine_is_a_read_only_copy(_make_dataset, rigid_affine):
    dataset, _ = _make_dataset(SHAPE, affine=rigid_affine)
    rigid_affine[0, 3] = 99.0
    assert dataset.affine[0, 3] != 99.0
    with pytest.raises(ValueError, match="read-only"):
        dataset.affine[0, 3] = 99.0


def test_from_modified_drops_an_affine_that_no_longer_fits(_make_dataset, rigid_affine):
    dataset, _ = _make_dataset(SHAPE, affine=rigid_affine)
    modified = anu_ctlab_io.Dataset.from_modified(
        dataset, data=dataset.data[0], dimension_names=("y", "x")
    )
    assert modified.affine is None


# ---------------------------------------------------------------------------------------------
# Formats that cannot hold an affine
# ---------------------------------------------------------------------------------------------


def test_writing_an_affine_to_raw_warns(_make_dataset, rigid_affine):
    dataset, _ = _make_dataset(SHAPE, affine=rigid_affine)
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.warns(
            anu_ctlab_io.TransformNotRepresentableWarning, match="raw binary"
        ):
            dataset_to_raw(dataset, Path(tmpdir) / "out.raw")


@pytest.mark.skipif(not _HAS_NETCDF, reason="Requires 'netcdf' extra")
def test_writing_an_affine_to_netcdf_warns(_make_dataset, rigid_affine):
    dataset, _ = _make_dataset(SHAPE, affine=rigid_affine)
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.warns(
            anu_ctlab_io.TransformNotRepresentableWarning, match="NetCDF"
        ):
            anu_ctlab_io.netcdf.dataset_to_netcdf(dataset, Path(tmpdir) / "out.nc")


@pytest.mark.skipif(not _HAS_ZARR, reason="Requires 'zarr' extra")
def test_writing_an_affine_to_0_5_warns(_make_dataset, rigid_affine):
    dataset, _ = _make_dataset(SHAPE, affine=rigid_affine)
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.warns(
            anu_ctlab_io.TransformNotRepresentableWarning, match="OME-Zarr 0.5"
        ):
            anu_ctlab_io.zarr.dataset_to_zarr(
                dataset, Path(tmpdir) / "out.zarr", ome_zarr_version=OMEZarrVersion.v05
            )


@pytest.mark.skipif(not _HAS_ZARR, reason="Requires 'zarr' extra")
def test_writing_an_affine_to_a_plain_array_warns(_make_dataset, rigid_affine):
    dataset, _ = _make_dataset(SHAPE, affine=rigid_affine)
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.warns(
            anu_ctlab_io.TransformNotRepresentableWarning, match="plain Zarr array"
        ):
            anu_ctlab_io.zarr.dataset_to_zarr(
                dataset, Path(tmpdir) / "out.zarr", ome_zarr_version=None
            )


@pytest.mark.skipif(not _HAS_ZARR, reason="Requires 'zarr' extra")
def test_the_warning_points_at_the_callers_line(_make_dataset, rigid_affine):
    dataset, _ = _make_dataset(SHAPE, affine=rigid_affine)
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.warns(anu_ctlab_io.TransformNotRepresentableWarning) as record:
            dataset.to_path(Path(tmpdir) / "out.zarr", ome_zarr_version=None)
    assert record[0].filename == __file__


@pytest.mark.skipif(not _HAS_ZARR, reason="Requires 'zarr' extra")
@pytest.mark.parametrize("version", ["0.5", "0.6"])
def test_writing_without_an_affine_does_not_warn(_make_dataset, version):
    """The warning must be about losing something, not about the format."""
    dataset, _ = _make_dataset(SHAPE)
    with tempfile.TemporaryDirectory() as tmpdir:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error", anu_ctlab_io.TransformNotRepresentableWarning
            )
            anu_ctlab_io.zarr.dataset_to_zarr(
                dataset,
                Path(tmpdir) / "out.zarr",
                ome_zarr_version=OMEZarrVersion(version),
            )
