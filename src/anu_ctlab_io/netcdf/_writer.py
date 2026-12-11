"""Write data to the ANU CTLab netcdf data format."""

from __future__ import annotations

import json
import warnings
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import dask
import dask.array as da
import h5netcdf.legacyapi as nc4
import numpy as np
from dask.delayed import Delayed

from anu_ctlab_io._dataset import Dataset
from anu_ctlab_io._datatype import DataType
from anu_ctlab_io._parse_history import History, serialize_history
from anu_ctlab_io._warnings import (
    _PACKAGE_DIR,
    merge_extra_attrs,
    warn_if_affine_discarded,
)


def dataset_to_netcdf(
    dataset: Dataset,
    path: Path | str,
    # *, # FIXME: Add this on breaking release
    datatype: DataType | str | None = None,
    dataset_id: str | None = None,
    max_file_size_mb: float | None = None,
    compression_level: int = 0,
    history: History | None = None,
    # elements_per_file is the mango default of 256 MB per file (mango ignores the element size).
    elements_per_file: int | None = 256 * 1024 * 1024,
    mango_compatible_slices_per_file_rounding: bool = True,
    compute: bool = True,
    extra_attrs: Mapping[str, Any] | None = None,
    **unknown_kwargs: Any,
) -> Delayed | None:
    """Write a :any:`Dataset` to netcdf format.

    :param dataset: The :any:`Dataset` to write.
    :param path: Path to write the netcdf file or directory (if splitting).
    :param datatype: Data type identifier. Inferred from dataset if None.
    :param dataset_id: Unique dataset identifier. Auto-generated if not provided.
    :param max_file_size_mb: Deprecated, ignored. Use ``elements_per_file`` instead.
    :param compression_level: NetCDF compression level (0-9). Default 0 (no compression).
    :param history: History entries to add. Keys are identifiers, values are strings
        or parsed history dicts. If None, uses dataset's history attribute.
    :param elements_per_file: Number (approximate) of array elements per file.
        Large arrays are split into multiple files along z-axis.
        Set to None for single file output. Matches the mango default.
    :param mango_compatible_slices_per_file_rounding: If True, rounds slices per file calculated from
        ``elements_per_file`` to a value divisible by common factors
        (2, 4, 6, 8, 12, 16, 24, 40, 60, 80, 100, 120, 200) to avoid prime numbers, matching mango's behavior.
        Defaults to True.
    :param compute: If ``True`` (default), compute immediately. If ``False``, return
        a :any:`dask.delayed.Delayed` for deferred execution.
    :param extra_attrs: Additional global attributes to include.
    :param unknown_kwargs: Deprecated: also written as global attributes, with a warning.
    """
    if max_file_size_mb is not None:
        warnings.warn(
            "max_file_size_mb is deprecated and ignored. Use elements_per_file instead.",
            DeprecationWarning,
            stacklevel=2,
        )

    warn_if_affine_discarded(dataset, "NetCDF")
    extra_attrs = merge_extra_attrs(extra_attrs, unknown_kwargs)

    if isinstance(path, str):
        path = Path(path)

    # Infer or validate datatype
    if datatype is None:
        datatype = dataset.datatype
        if datatype is None:
            raise ValueError("datatype must be provided when dataset has no datatype")
    elif isinstance(datatype, str):
        datatype = DataType.from_basename(datatype)

    # Generate dataset_id if not provided
    if dataset_id is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_id = f"{timestamp}_{datatype}"

    # Handle history: use dataset history if not explicitly provided
    if history is None:
        history = dataset.history

    # Serialize any parsed history dicts to strings
    serialized_history: dict[str, str] = {}
    for key, value in history.items():
        if isinstance(value, dict):
            # It's a parsed history dict, serialize it
            serialized_history[key] = serialize_history(value)
        else:
            # It's already a string, use as-is
            serialized_history[key] = str(value)

    # Prepare data array
    data_array = dataset.data.astype(datatype._dtype_uncorrected)  # type: ignore[no-untyped-call]
    if datatype is DataType.RGBA8:
        # Mango interleaves the channels of each voxel along x.
        _, zdim, ydim, xdim = data_array.shape
        data_array = data_array.transpose(1, 2, 3, 0).reshape(zdim, ydim, 4 * xdim)
    else:
        zdim, ydim, xdim = data_array.shape

    # Build common attributes
    common_attrs = {
        "data_description": f"Raw reconstructed tomogram data <{np.dtype(datatype.dtype).name}>",
        "voxel_size_xyz": np.array(dataset.voxel_size, dtype=np.float32),
        "voxel_unit": str(dataset.voxel_unit),
        "coord_transform": "\n",
        "intensity_f2i_offset_scale": np.array([0.0, 1.0], dtype=np.float32),
        "offset_to_coordinate_origin_xyz": np.array([0.0, 0.0, 0.0], dtype=np.float32),
        "total_grid_size_xyz": np.array([xdim, ydim, zdim], dtype=np.int32),
        "coordinate_origin_xyz": np.array([0, 0, 0], dtype=np.int32),
        "dataset_id": dataset_id,
        **{
            k: _netcdf_attribute(k, v)
            for k, v in {**dataset.attributes, **extra_attrs}.items()
        },
    }

    # Determine split strategy using mega-elements per file (matches mango default)
    if elements_per_file is not None:
        elements_per_slice = ydim * xdim
        slices_per_file = min(
            zdim, 1 + int((elements_per_file - 1) // elements_per_slice)
        )  # Matches mango `slicesPerFile` calculation

        # Apply mango-compatible rounding to avoid prime numbers
        if mango_compatible_slices_per_file_rounding and slices_per_file < zdim:
            slices_per_file = _mango_round_slices_per_file(
                slices_per_file, elements_per_file, elements_per_slice
            )

        if zdim > slices_per_file:
            return _write_split_netcdf(
                data_array,
                path,
                datatype,
                slices_per_file,
                common_attrs,
                compression_level,
                serialized_history,
                compute,
            )

    return _write_single_netcdf(
        data_array,
        path,
        datatype,
        common_attrs,
        compression_level,
        serialized_history,
        compute,
    )


def _netcdf_attribute(key: str, value: Any) -> Any:
    """Convert a JSON attribute value, as Zarr stores it, to a value NetCDF can store."""
    if isinstance(value, list) and all(
        isinstance(v, int | float) and not isinstance(v, bool) for v in value
    ):
        return np.asarray(value)
    if isinstance(value, dict | list) or value is None:
        warnings.warn(
            f"Writing attribute {key!r} as a JSON string, as NetCDF cannot store this value: "
            f"{value!r}",
            stacklevel=2,
            skip_file_prefixes=(_PACKAGE_DIR,),
        )
        return json.dumps(value)
    return value


def _create_dimensions(
    ncfile: nc4.Dataset,
    datatype_str: str,
    zdim: int,
    ydim: int,
    xdim: int,
) -> None:
    """Create standard NetCDF dimensions."""
    ncfile.createDimension(f"{datatype_str}_zdim", zdim)
    ncfile.createDimension(f"{datatype_str}_ydim", ydim)
    ncfile.createDimension(f"{datatype_str}_xdim", xdim)


def _set_global_attributes(
    ncfile: nc4.Dataset,
    zdim: int,
    zdim_total: int,
    z_start: int,
    z_end: int,
    num_files: int,
    common_attrs: dict[str, Any],
    serialized_history: dict[str, str] | None,
    include_history: bool,
) -> None:
    """Set global NetCDF attributes."""
    ncfile.setncattr("zdim_total", np.int32(zdim_total))
    ncfile.setncattr("number_of_files", np.int32(num_files))
    ncfile.setncattr("zdim_range", np.array([z_start, z_end], dtype=np.int32))
    for key, value in common_attrs.items():  # NOTE: h5netcdf lacks setncatts
        # h5netcdf stores Python str as UTF-8 NC_STRING; encode to bytes so it
        # is stored as ASCII NC_CHAR, matching what the reference files use.
        # Booleans are not supported by NetCDF, so convert to int.
        if isinstance(value, str):
            value = np.bytes_(value.encode("ascii"))
        elif isinstance(value, bool):
            value = np.int_(int(value))
        ncfile.setncattr(key, value)

    if include_history and serialized_history:
        for key, value in serialized_history.items():
            if isinstance(value, str):
                value = np.bytes_(value.encode("ascii"))
            ncfile.setncattr(f"history_{key}", value)


def _create_data_variable(
    ncfile: nc4.Dataset,
    datatype: DataType,
    compression_level: int,
) -> nc4.Variable:
    """Create the main data variable in a NetCDF file."""
    datatype_str = str(datatype)
    storage_dtype_nc = _numpy_to_netcdf_dtype(np.dtype(datatype._dtype_uncorrected))
    return ncfile.createVariable(
        datatype_str,
        storage_dtype_nc,
        (f"{datatype_str}_zdim", f"{datatype_str}_ydim", f"{datatype_str}_xdim"),
        zlib=True,
        complevel=compression_level,
    )


def _get_split_directory_path(base_path: Path) -> Path:
    """Get the directory path for split NetCDF files."""
    path_str = str(base_path)
    if path_str.endswith(".nc"):
        return Path(path_str[:-3] + "_nc")
    elif path_str.endswith("_nc"):
        return base_path
    else:
        return Path(path_str + "_nc")


def _write_single_netcdf(
    data_array: da.Array,
    path: Path,
    datatype: DataType,
    common_attrs: dict[str, Any],
    compression_level: int,
    serialized_history: dict[str, str] | None,
    compute: bool = True,
) -> Delayed | None:
    """Write a single netcdf file."""
    if not str(path).endswith(".nc"):
        path = Path(str(path) + ".nc")

    zdim, _ydim, _xdim = data_array.shape
    task: Delayed = dask.delayed(_write_block)(  # type: ignore[attr-defined]
        data_array,
        path,
        datatype,
        zdim,
        0,
        zdim - 1,
        1,
        common_attrs,
        compression_level,
        serialized_history,
        True,
    )
    if compute:
        task.compute()  # type: ignore[no-untyped-call]
        return None
    return task


def _write_block(
    block_data: np.ndarray,
    block_path: Path,
    datatype: DataType,
    zdim_total: int,
    z_start: int,
    z_end: int,
    num_files: int,
    common_attrs: dict[str, Any],
    compression_level: int,
    serialized_history: dict[str, str] | None,
    include_history: bool,
) -> None:
    """Create and write a single NetCDF block file (runs inside a dask task)."""
    block_zdim, ydim, xdim = block_data.shape
    datatype_str = str(datatype)

    with nc4.Dataset(block_path, "w", format="NETCDF4", libver="earliest") as ncfile:
        _create_dimensions(ncfile, datatype_str, block_zdim, ydim, xdim)
        _set_global_attributes(
            ncfile,
            block_zdim,
            zdim_total,
            z_start,
            z_end,
            num_files,
            common_attrs,
            serialized_history,
            include_history,
        )
        data_var = _create_data_variable(ncfile, datatype, compression_level)
        data_var[:] = block_data


def _write_split_netcdf(
    data_array: da.Array,
    base_path: Path,
    datatype: DataType,
    slices_per_file: int,
    common_attrs: dict[str, Any],
    compression_level: int,
    serialized_history: dict[str, str] | None,
    compute: bool = True,
) -> Delayed | None:
    """Write split netcdf files into a directory."""
    dir_path = _get_split_directory_path(base_path)
    dir_path.mkdir(parents=True, exist_ok=True)

    zdim, ydim, xdim = data_array.shape
    num_files = (zdim + slices_per_file - 1) // slices_per_file

    # Rechunk so each chunk corresponds to exactly one NetCDF block
    data_array = data_array.rechunk({0: slices_per_file, 1: -1, 2: -1})  # type: ignore[no-untyped-call]
    z_delayed = data_array.to_delayed().squeeze(axis=(1, 2))  # type: ignore[no-untyped-call]

    tasks = []
    for block_idx, z_block in enumerate(z_delayed):
        z_start = block_idx * slices_per_file
        z_end = min((block_idx + 1) * slices_per_file, zdim) - 1
        block_path = dir_path / f"block{block_idx:08d}.nc"

        tasks.append(
            dask.delayed(_write_block)(  # type: ignore[attr-defined]
                z_block,
                block_path,
                datatype,
                zdim,
                z_start,
                z_end,
                num_files,
                common_attrs,
                compression_level,
                serialized_history,
                block_idx == 0,
            )
        )

    task: Delayed = dask.delayed(lambda *_: None)(*tasks)  # type: ignore[attr-defined]
    if compute:
        task.compute()  # type: ignore[no-untyped-call]
        return None
    return task


_NUMPY_TO_NETCDF_DTYPE_MAP = {
    np.dtype(np.int8): "i1",
    np.dtype(np.int16): "i2",
    np.dtype(np.int32): "i4",
    np.dtype(np.int64): "i8",
    np.dtype(np.uint8): "u1",
    np.dtype(np.uint16): "u2",
    np.dtype(np.uint32): "u4",
    np.dtype(np.uint64): "u8",
    np.dtype(np.float16): "f2",
    np.dtype(np.float32): "f4",
    np.dtype(np.float64): "f8",
}


def _numpy_to_netcdf_dtype(dtype: np.dtype) -> str:
    """Convert numpy dtype to netCDF4 dtype string."""
    dtype = np.dtype(dtype)
    try:
        return _NUMPY_TO_NETCDF_DTYPE_MAP[dtype]
    except KeyError:
        raise ValueError(f"Unsupported dtype: {dtype}") from None


_MANGO_DIVISORS = [2, 4, 6, 8, 12, 16, 24, 40, 60, 80, 100, 120, 200]


def _mango_round_slices_per_file(
    slices_per_file: int,
    elements_per_file: int,
    elements_per_slice: int,
) -> int:
    """Round slices_per_file to a value divisible by common factors.

    This matches mango's logic to avoid prime numbers for better compression.
    """
    for divisor in _MANGO_DIVISORS:
        # Round up to the next multiple of divisor
        tmp_value = divisor * ((slices_per_file + divisor // 2) // divisor)
        t = tmp_value * elements_per_slice
        if abs(t - elements_per_file) / float(elements_per_file) < 0.08:
            slices_per_file = tmp_value

    return slices_per_file
