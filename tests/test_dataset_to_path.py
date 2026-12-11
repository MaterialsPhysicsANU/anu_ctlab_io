import gc
import inspect
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from anu_ctlab_io._format import _ZARR_ONLY_KWARGS, Format, infer_format

try:
    import anu_ctlab_io.netcdf

    _HAS_NETCDF = True
except ImportError:
    _HAS_NETCDF = False

import anu_ctlab_io

pytestmark = pytest.mark.skipif(not _HAS_NETCDF, reason="Requires 'netcdf' extra")


def test_to_path_auto_nc_extension(_make_dataset):
    """Test Dataset.to_path with automatic NetCDF detection via .nc extension."""
    shape = (10, 20, 30)
    dataset, data = _make_dataset(shape)

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "tomo_output.nc"

        # Use the new to_path method with auto-detection
        dataset.to_path(output_path, dataset_id="test_auto_nc")

        # Read it back
        read_dataset = anu_ctlab_io.Dataset.from_path(output_path, parse_history=False)

        # Verify
        assert read_dataset.data.shape == shape
        assert np.array_equal(read_dataset.data.compute(), data.compute())


def test_to_path_explicit_netcdf(_make_dataset):
    """Test Dataset.to_path with explicit NetCDF filetype."""
    shape = (5, 10, 15)
    dataset, _ = _make_dataset(shape)

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "tomo_output"

        # Use explicit filetype
        dataset.to_path(output_path, filetype="NetCDF", dataset_id="test_explicit")

        # Should have created .nc file
        expected_path = Path(str(output_path) + ".nc")
        assert expected_path.exists()

        # Read it back
        read_dataset = anu_ctlab_io.Dataset.from_path(
            expected_path, parse_history=False
        )
        assert read_dataset.data.shape == shape


def test_to_path_with_split(_make_dataset):
    """Test Dataset.to_path with file splitting."""
    shape = (100, 20, 30)
    dataset, data = _make_dataset(shape, chunks=(10, 20, 30))

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "tomo_split"

        # Use to_path with splitting
        dataset.to_path(output_path, dataset_id="test_split", elements_per_file=1048)

        # Should have created directory
        dir_path = Path(str(output_path) + "_nc")
        assert dir_path.exists()
        assert dir_path.is_dir()

        # Should have multiple blocks
        block_files = list(dir_path.glob("block*.nc"))
        assert len(block_files) > 1

        # Read it back
        read_dataset = anu_ctlab_io.Dataset.from_path(dir_path, parse_history=False)
        assert read_dataset.data.shape == shape
        assert np.array_equal(read_dataset.data.compute(), data.compute())


def test_to_path_roundtrip():
    """Test complete roundtrip: read -> to_path -> from_path."""
    # Read original
    original = anu_ctlab_io.Dataset.from_path("tests/data/tomoLoRes_SS.nc")

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "tomo_roundtrip.nc"

        # Write using to_path
        original.to_path(output_path, dataset_id="roundtrip_test")

        # Read back
        roundtrip = anu_ctlab_io.Dataset.from_path(output_path, parse_history=False)

        # Verify
        assert roundtrip.data.shape == original.data.shape
        assert np.array_equal(roundtrip.data.compute(), original.data.compute())
        assert roundtrip.voxel_unit == original.voxel_unit
        assert np.allclose(roundtrip.voxel_size, original.voxel_size)


def test_to_path_error_on_unknown_extension(_make_dataset):
    """Test that to_path raises error for unknown file extensions."""
    shape = (5, 10, 15)
    dataset, _ = _make_dataset(shape)

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "output.unknown"

        # Should raise ValueError for unknown extension
        with pytest.raises(ValueError, match="Unable to determine output format"):
            dataset.to_path(output_path)


def test_to_path_split_with_nc_extension(_make_dataset):
    """Test that split files replace .nc with _nc in directory name."""
    shape = (50, 20, 30)
    dataset, data = _make_dataset(shape, chunks=(10, 20, 30))

    with tempfile.TemporaryDirectory() as tmpdir:
        # Path ends with .nc
        output_path = Path(tmpdir) / "tomo_output.nc"

        # Write with splitting
        dataset.to_path(output_path, dataset_id="test_nc_split", elements_per_file=1048)

        # Should have created directory with .nc replaced by _nc
        expected_dir = Path(tmpdir) / "tomo_output_nc"
        assert expected_dir.exists(), f"Expected directory {expected_dir} not found"
        assert expected_dir.is_dir()

        # Should NOT have created tomo_output.nc_nc
        wrong_dir = Path(tmpdir) / "tomo_output.nc_nc"
        assert not wrong_dir.exists(), f"Incorrect directory {wrong_dir} was created"

        # Should have multiple blocks
        block_files = list(expected_dir.glob("block*.nc"))
        assert len(block_files) > 1

        # Read it back
        read_dataset = anu_ctlab_io.Dataset.from_path(expected_dir, parse_history=False)
        assert read_dataset.data.shape == shape
        assert np.array_equal(read_dataset.data.compute(), data.compute())


def test_to_path_netcdf_ignores_zarr_options(_make_dataset, tmp_path):
    dataset, _ = _make_dataset((2, 2, 2))
    path = tmp_path / "tomo_output.nc"
    dataset.to_path(path, shards=None, input_aligned_chunks=True)
    with xr.open_dataset(path, engine="h5netcdf") as written:
        assert not {"shards", "input_aligned_chunks"} & written.attrs.keys()


def test_zarr_only_kwargs_match_zarr_writer():
    zarr_writer = pytest.importorskip("anu_ctlab_io.zarr._writer")
    zarr_params = inspect.signature(zarr_writer.dataset_to_zarr).parameters
    netcdf_params = inspect.signature(anu_ctlab_io.netcdf.dataset_to_netcdf).parameters
    assert _ZARR_ONLY_KWARGS == zarr_params.keys() - netcdf_params.keys()


def test_infer_format():
    assert infer_format(Path("out/tomo_x_nc")) == Format.NETCDF
    assert infer_format(Path("x.zarr")) == Format.ZARR
    assert infer_format(Path("tomo_x"), anu_ctlab_io.DataType.TOMO) == Format.NETCDF
    assert infer_format(Path("tomo_x")) is None


def test_unknown_writer_option_is_a_deprecated_attribute(_make_dataset, tmp_path):
    dataset, _ = _make_dataset((2, 2, 2))
    path = tmp_path / "tomo_output.nc"
    with pytest.warns(DeprecationWarning, match="'shard'"):
        dataset.to_path(path, shard=4, extra_attrs={"operator": "me"})
    with xr.open_dataset(path, engine="h5netcdf") as written:
        assert written.attrs["shard"] == 4
        assert written.attrs["operator"] == "me"


@pytest.mark.parametrize("compute", [True, False])
@pytest.mark.parametrize("name", ["tomo_x.nc", "x.zarr"])
def test_to_path_can_overwrite_the_source(_make_dataset, tmp_path, name, compute):
    if name.endswith(".zarr"):
        pytest.importorskip("anu_ctlab_io.zarr")
    path = tmp_path / name
    _make_dataset((4, 4, 4))[0].to_path(path)
    source = anu_ctlab_io.Dataset.from_path(path)
    expected = source.data.compute() + 1

    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        written = anu_ctlab_io.Dataset.from_modified(
            source, data=source.data + 1
        ).to_path(path, compute=compute, overwrite_original=True)
    if not compute:
        written.compute()
    # xarray>=2026.12 shares one open handle per filename, so a live source serves the replaced file.
    del source, written
    gc.collect()

    assert np.array_equal(anu_ctlab_io.Dataset.from_path(path).data.compute(), expected)
    assert [p.name for p in tmp_path.iterdir()] == [name]


def test_overwriting_the_source_without_overwrite_original_is_deprecated(
    _make_dataset, tmp_path
):
    path = tmp_path / "tomo_x.nc"
    _make_dataset((2, 2, 2))[0].to_path(path)
    with pytest.warns(DeprecationWarning, match="overwrite_original=True"):
        anu_ctlab_io.Dataset.from_path(path).to_path(path)
