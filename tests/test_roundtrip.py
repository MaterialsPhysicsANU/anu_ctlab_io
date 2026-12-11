import tempfile
from pathlib import Path

import numpy as np
import pytest

try:
    import anu_ctlab_io.netcdf

    _HAS_NETCDF = True
except ImportError:
    _HAS_NETCDF = False

try:
    import anu_ctlab_io.zarr

    _HAS_ZARR = True
except ImportError:
    _HAS_ZARR = False

import anu_ctlab_io


@pytest.mark.skipif(
    not (_HAS_NETCDF and _HAS_ZARR), reason="Requires both 'netcdf' and 'zarr' extras"
)
def test_roundtrip_netcdf_zarr_netcdf():
    """Roundtrip test: NetCDF → OME-Zarr → Simple Zarr → NetCDF.

    This test validates the complete chain of conversions to ensure
    data and metadata preservation across all formats.
    """
    # Load original NetCDF file from test data
    original_path = Path("tests/data/tomoLoRes_SS.nc")
    original_dataset = anu_ctlab_io.Dataset.from_path(original_path)
    original_data = original_dataset.data.compute()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)

        # Step 1: Write to OME-Zarr
        zarr_ome_path = tmpdir_path / "roundtrip_ome.zarr"
        anu_ctlab_io.zarr.dataset_to_zarr(
            original_dataset,
            zarr_ome_path,
            datatype=anu_ctlab_io.DataType.TOMO,
            dataset_id="roundtrip_test_ome",
            ome_zarr_version=anu_ctlab_io.zarr.OMEZarrVersion.v05,
        )

        # Step 2: Read back from OME-Zarr and verify
        zarr_ome_dataset = anu_ctlab_io.Dataset.from_path(zarr_ome_path)
        zarr_ome_data = zarr_ome_dataset.data.compute()

        assert np.array_equal(zarr_ome_data, original_data)
        assert zarr_ome_dataset.data.shape == original_dataset.data.shape
        assert zarr_ome_dataset.data.dtype == original_dataset.data.dtype

        # Step 3: Write to simple Zarr array
        zarr_array_path = tmpdir_path / "roundtrip_array.zarr"
        anu_ctlab_io.zarr.dataset_to_zarr(
            original_dataset,
            zarr_array_path,
            datatype=anu_ctlab_io.DataType.TOMO,
            dataset_id="roundtrip_test_array",
            ome_zarr_version=None,
        )

        # Step 4: Read back from simple Zarr and verify
        zarr_array_dataset = anu_ctlab_io.Dataset.from_path(zarr_array_path)
        zarr_array_data = zarr_array_dataset.data.compute()

        assert np.array_equal(zarr_array_data, original_data)
        assert zarr_array_dataset.data.shape == original_dataset.data.shape

        # Step 5: Write Zarr back to NetCDF
        netcdf_path = tmpdir_path / "tomo_roundtrip.nc"
        anu_ctlab_io.netcdf.dataset_to_netcdf(
            zarr_ome_dataset,
            netcdf_path,
            datatype=anu_ctlab_io.DataType.TOMO,
            dataset_id="roundtrip_test_final",
        )

        # Step 6: Read back final NetCDF and verify correctness
        final_dataset = anu_ctlab_io.Dataset.from_path(netcdf_path)
        final_data = final_dataset.data.compute()

        # Verify data matches exactly
        assert np.array_equal(final_data, original_data)

        # Verify all metadata preserved
        assert final_dataset.data.shape == original_dataset.data.shape
        assert final_dataset.data.dtype == original_dataset.data.dtype
        assert final_dataset.voxel_unit == original_dataset.voxel_unit
        assert np.allclose(final_dataset.voxel_size, original_dataset.voxel_size)
        assert final_dataset.dimension_names == original_dataset.dimension_names


@pytest.mark.skipif(
    not (_HAS_NETCDF and _HAS_ZARR), reason="Requires both 'netcdf' and 'zarr' extras"
)
def test_attributes_roundtrip_netcdf_zarr_netcdf(tmp_path):
    source = anu_ctlab_io.Dataset.from_path("tests/data/tomoLoRes_SS.nc")
    source.attributes["intensity_f2i_offset_scale"] = np.array(
        [-0.5, 2000.0], dtype=np.float32
    )
    source.to_path(tmp_path / "tomo.zarr")
    anu_ctlab_io.Dataset.from_path(tmp_path / "tomo.zarr").to_path(tmp_path / "tomo.nc")
    result = anu_ctlab_io.Dataset.from_path(tmp_path / "tomo.nc")

    assert set(result.attributes) == set(source.attributes)
    np.testing.assert_array_equal(
        result.attributes["intensity_f2i_offset_scale"], [-0.5, 2000.0]
    )


@pytest.mark.skipif(not _HAS_NETCDF, reason="Requires 'netcdf' extra")
def test_netcdf_writes_nested_attribute_as_json(tmp_path):
    source = anu_ctlab_io.Dataset.from_path("tests/data/tomoLoRes_SS.nc")
    source.attributes["nested"] = {"a": [1, "b"]}
    with pytest.warns(UserWarning, match="'nested' as a JSON string"):
        source.to_path(tmp_path / "tomo.nc")

    result = anu_ctlab_io.Dataset.from_path(tmp_path / "tomo.nc")
    assert result.attributes["nested"] == '{"a": [1, "b"]}'
