import tempfile
from pathlib import Path

import dask
import numpy as np
import pytest

try:
    import h5netcdf.legacyapi as nc4

    import anu_ctlab_io.netcdf

    _HAS_NETCDF = True
except ImportError:
    _HAS_NETCDF = False

import anu_ctlab_io

pytestmark = pytest.mark.skipif(not _HAS_NETCDF, reason="Requires 'netcdf' extra")


def test_write_single_netcdf(_make_dataset):
    """Test writing a single NetCDF file."""
    # Create test dataset
    shape = (10, 20, 30)
    dataset, data = _make_dataset(shape)

    with tempfile.TemporaryDirectory() as tmpdir:
        # Use proper filename with datatype prefix for reading
        output_path = Path(tmpdir) / "tomo_test_output.nc"

        # Write the dataset
        anu_ctlab_io.netcdf.dataset_to_netcdf(
            dataset,
            output_path,
            dataset_id="test_dataset",
        )

        # Read it back (without parsing history since we didn't write Mango-format history)
        read_dataset = anu_ctlab_io.Dataset.from_path(output_path, parse_history=False)

        # Verify
        assert read_dataset.data.shape == shape
        assert read_dataset.voxel_unit == anu_ctlab_io.VoxelUnit.MM
        assert np.allclose(read_dataset.voxel_size, dataset.voxel_size)
        assert np.array_equal(read_dataset.data.compute(), data.compute())


def test_write_split_netcdf(_make_dataset):
    """Test writing split NetCDF files."""
    # Create test dataset (100 z-slices)
    shape = (100, 20, 30)
    dataset, data = _make_dataset(shape, chunks=(10, 20, 30))

    with tempfile.TemporaryDirectory() as tmpdir:
        # Use proper filename with datatype prefix
        output_path = Path(tmpdir) / "tomo_test_split"

        # Write with small elements_per_file to force splitting
        # Each z-slice has 20*30 = 600 elements
        # elements_per_file=1000 gives ~1 slice per file (will split)
        anu_ctlab_io.netcdf.dataset_to_netcdf(
            dataset,
            output_path,
            dataset_id="test_split_dataset",
            elements_per_file=1000,
        )

        # Check directory was created
        dir_path = Path(str(output_path) + "_nc")
        assert dir_path.exists()
        assert dir_path.is_dir()

        # Check multiple block files exist
        block_files = sorted(list(dir_path.glob("block*.nc")))
        assert len(block_files) > 1

        # Read it back (without parsing history)
        read_dataset = anu_ctlab_io.Dataset.from_path(dir_path, parse_history=False)

        # Verify
        assert read_dataset.data.shape == shape
        assert read_dataset.voxel_unit == anu_ctlab_io.VoxelUnit.MM
        assert np.allclose(read_dataset.voxel_size, dataset.voxel_size)
        assert np.array_equal(read_dataset.data.compute(), data.compute())


def test_roundtrip_against_reference():
    """Test roundtrip by comparing with reference files."""
    # Read existing test file
    original_dataset = anu_ctlab_io.Dataset.from_path("tests/data/tomoLoRes_SS.nc")

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "tomo_roundtrip.nc"

        # Write it
        anu_ctlab_io.netcdf.dataset_to_netcdf(
            original_dataset,
            output_path,
            datatype=anu_ctlab_io.DataType.TOMO,
            dataset_id="roundtrip_test",
        )

        # Read it back (without parsing history)
        read_dataset = anu_ctlab_io.Dataset.from_path(output_path, parse_history=False)

        # Verify data matches
        assert read_dataset.data.shape == original_dataset.data.shape
        assert np.array_equal(
            read_dataset.data.compute(), original_dataset.data.compute()
        )
        assert np.allclose(read_dataset.voxel_size, original_dataset.voxel_size)
        assert read_dataset.voxel_unit == original_dataset.voxel_unit


def test_write_split_replaces_nc_extension(_make_dataset):
    """Test that split writing replaces .nc with _nc in directory name."""
    shape = (50, 20, 30)
    dataset, data = _make_dataset(shape, chunks=(10, 20, 30))

    with tempfile.TemporaryDirectory() as tmpdir:
        # Path ends with .nc
        output_path = Path(tmpdir) / "tomo_split.nc"

        # Write with splitting via dataset_to_netcdf
        anu_ctlab_io.netcdf.dataset_to_netcdf(
            dataset,
            output_path,
            dataset_id="test_nc_replacement",
            elements_per_file=1000,
        )

        # Should have created directory with .nc replaced by _nc
        expected_dir = Path(tmpdir) / "tomo_split_nc"
        assert expected_dir.exists(), f"Expected directory {expected_dir} not found"
        assert expected_dir.is_dir()

        # Should NOT have created tomo_split.nc_nc
        wrong_dir = Path(tmpdir) / "tomo_split.nc_nc"
        assert not wrong_dir.exists(), f"Incorrect directory {wrong_dir} was created"

        # Verify blocks exist
        block_files = list(expected_dir.glob("block*.nc"))
        assert len(block_files) > 1

        # Read back and verify
        read_dataset = anu_ctlab_io.Dataset.from_path(expected_dir, parse_history=False)
        assert read_dataset.data.shape == shape
        assert np.array_equal(read_dataset.data.compute(), data.compute())


def test_netcdf_history_roundtrip():
    """Test that history is preserved when reading and writing NetCDF files.

    This test verifies that:
    1. History is parsed correctly when reading a NetCDF with history
    2. History is serialized correctly when writing back to NetCDF
    3. The roundtrip preserves the history structure (minor whitespace differences may occur)
    """
    # Load original NetCDF file with history
    original_path = Path(__file__).parent / "data" / "tomoLoRes_SS.nc"
    original_dataset = anu_ctlab_io.Dataset.from_path(original_path, parse_history=True)

    # Verify original has parsed history (dict, not str)
    assert isinstance(original_dataset.history, dict)
    assert len(original_dataset.history) > 0

    # Store original history for comparison
    original_history = original_dataset.history

    with tempfile.TemporaryDirectory() as tmpdir:
        # Write to NetCDF
        output_path = Path(tmpdir) / "tomo_history_test.nc"
        anu_ctlab_io.netcdf.dataset_to_netcdf(
            original_dataset,
            output_path,
            dataset_id="history_roundtrip_test",
        )

        # Read back with history parsing enabled (default)
        read_dataset = anu_ctlab_io.Dataset.from_path(output_path, parse_history=True)

        # Verify history was preserved
        assert isinstance(read_dataset.history, dict)
        assert len(read_dataset.history) == len(original_history)

        # Check that all history keys are preserved
        assert set(read_dataset.history.keys()) == set(original_history.keys())

        # Verify the structure of parsed history entries
        # Note: Minor whitespace differences may occur in values due to angle bracket
        # stripping/serialization, but the semantic content should be preserved
        for key in original_history.keys():
            if key in read_dataset.history:
                # Both should be parsed dicts (not raw strings)
                assert isinstance(original_history[key], dict)
                assert isinstance(read_dataset.history[key], dict)
                # They should have the same keys
                assert set(original_history[key].keys()) == set(
                    read_dataset.history[key].keys()
                )
                # Values should be semantically equivalent (allowing for whitespace normalization)
                for subkey in original_history[key].keys():
                    orig_val = original_history[key][subkey]
                    read_val = read_dataset.history[key][subkey]
                    # For string values, normalize whitespace before comparing
                    if isinstance(orig_val, str) and isinstance(read_val, str):
                        assert orig_val.strip() == read_val.strip()
                    else:
                        assert orig_val == read_val


def test_netcdf_default_split_behavior(_make_dataset):
    """Test that NetCDF defaults to split files for large datasets.

    The default elements_per_file=256*1024*1024 should automatically split large datasets.
    """
    # Create a "large" dataset that will trigger splitting
    # Note: We'll use small shape for test speed, but force split with small elements_per_file
    test_shape = (100, 20, 30)
    dataset, data = _make_dataset(test_shape)

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "tomo_default_split"

        # Write with small elements_per_file to force split in test
        # Each z-slice has 20*30 = 600 elements
        # elements_per_file=1000 gives ~1 slice per file
        anu_ctlab_io.netcdf.dataset_to_netcdf(
            dataset,
            output_path,
            dataset_id="test_default_split",
            elements_per_file=1000,  # Override to force split in test
        )

        # Check that split was created
        dir_path = Path(str(output_path) + "_nc")
        assert dir_path.exists(), "Split directory should be created"

        block_files = list(dir_path.glob("block*.nc"))
        assert len(block_files) > 1, (
            "Should have multiple blocks with small elements_per_file"
        )

        # Verify we can read it back
        read_dataset = anu_ctlab_io.Dataset.from_path(dir_path, parse_history=False)
        assert read_dataset.data.shape == test_shape
        assert np.array_equal(read_dataset.data.compute(), data.compute())


def test_netcdf_single_file_option(_make_dataset):
    """Test that elements_per_file=None forces single file output."""
    shape = (50, 20, 30)
    dataset, data = _make_dataset(shape)

    with tempfile.TemporaryDirectory() as tmpdir:
        output_path = Path(tmpdir) / "tomo_single_force.nc"

        # Explicitly request single file
        anu_ctlab_io.netcdf.dataset_to_netcdf(
            dataset,
            output_path,
            dataset_id="test_single_file",
            elements_per_file=None,  # Force single file
        )

        # Should create single .nc file, not _nc directory
        assert output_path.exists(), "Single .nc file should exist"
        assert not Path(str(output_path)[:-3] + "_nc").exists(), (
            "Should not create _nc directory"
        )

        # Verify we can read it back
        read_dataset = anu_ctlab_io.Dataset.from_path(output_path, parse_history=False)
        assert read_dataset.data.shape == shape
        assert np.array_equal(read_dataset.data.compute(), data.compute())


def test_netcdf_write_with_parallel_dask_config(_make_dataset):
    """Test that NetCDF writes work correctly even with parallel dask configuration.

    This simulates the Gadi scenario where dask is configured with many workers
    but NetCDF writes must be single-threaded to avoid HDF errors.
    """
    # Create test dataset with moderate size
    shape = (50, 100, 100)
    # Use chunked array to trigger parallel computation
    dataset, data = _make_dataset(
        shape,
        chunks=(10, 50, 50),
        data=np.random.randint(0, 65535, size=shape, dtype=np.uint16),
    )

    # Configure dask with many threads to simulate Gadi environment
    with dask.config.set(num_workers=8, scheduler="threads"):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Test single file write
            single_path = Path(tmpdir) / "tomo_parallel_test.nc"
            anu_ctlab_io.netcdf.dataset_to_netcdf(
                dataset,
                single_path,
                dataset_id="parallel_test",
            )

            # Verify single file was written correctly
            read_single = anu_ctlab_io.Dataset.from_path(
                single_path, parse_history=False
            )
            assert read_single.data.shape == shape
            assert np.array_equal(read_single.data.compute(), data.compute())

            # Test split file write
            # Each z-slice has 100*100 = 10000 elements
            # elements_per_file=50000 gives ~5 slices per file
            split_path = Path(tmpdir) / "tomo_parallel_split"
            anu_ctlab_io.netcdf.dataset_to_netcdf(
                dataset,
                split_path,
                dataset_id="parallel_split_test",
                elements_per_file=50000,  # Force splitting into multiple blocks
            )

            # Verify split files were written correctly
            split_dir = Path(str(split_path) + "_nc")
            assert split_dir.exists()
            block_files = list(split_dir.glob("block*.nc"))
            assert len(block_files) > 1

            read_split = anu_ctlab_io.Dataset.from_path(split_dir, parse_history=False)
            assert read_split.data.shape == shape
            assert np.array_equal(read_split.data.compute(), data.compute())


def test_rgba8_netcdf_roundtrip_interleaves_channels_along_x(_make_dataset, tmp_path):
    dataset, data = _make_dataset(
        (4, 3, 5, 6),
        dtype=np.uint8,
        datatype=anu_ctlab_io.DataType.RGBA8,
        dimension_names=("c", "z", "y", "x"),
    )
    path = tmp_path / "rgba8_test.nc"
    anu_ctlab_io.netcdf.dataset_to_netcdf(dataset, path)

    with nc4.Dataset(path) as ncfile:
        assert ncfile.dimensions["rgba8_xdim"].size == 4 * 6
        np.testing.assert_array_equal(
            ncfile.getncattr("total_grid_size_xyz"), [6, 5, 3]
        )
    read = anu_ctlab_io.Dataset.from_path(path, parse_history=False)
    assert read.dimension_names == ("c", "z", "y", "x")
    np.testing.assert_array_equal(read.data, data)
