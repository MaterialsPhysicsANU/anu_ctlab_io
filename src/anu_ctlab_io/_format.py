from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

from dask.delayed import Delayed

from anu_ctlab_io._datatype import DataType

if TYPE_CHECKING:
    from anu_ctlab_io._dataset import Dataset


class Format(StrEnum):
    NETCDF = "NetCDF"
    ZARR = "zarr"
    RAW = "raw"


def infer_format(path: Path, datatype: DataType | None = None) -> Format | None:
    """The :any:`Format` that ``path`` names, or ``None`` if it names none.

    A name that contains ``datatype`` (e.g. ``tomo_output``) names NetCDF, by the Mango convention.
    """
    if path.name.endswith((".nc", "_nc")):
        return Format.NETCDF
    if path.name.endswith(".zarr"):
        return Format.ZARR
    if path.name.endswith(".raw"):
        return Format.RAW
    if datatype is not None and str(datatype) in path.name:
        return Format.NETCDF
    return None


# dataset_to_netcdf would write these dataset_to_zarr options as attributes.
_ZARR_ONLY_KWARGS = frozenset(
    {
        "ome_zarr_version",
        "max_shard_size_mb",
        "chunk_size_mb",
        "chunks",
        "shards",
        "create_array_kwargs",
        "dimension_separator_threshold",
        "input_aligned_chunks",
        "multiscale",
        "downsample_method",
        "slice_thumbnails",
    }
)


def _raise_missing_extra(extra: str, cause: ImportError) -> NoReturn:
    raise ImportError(
        f"anu_ctlab_io.{extra} is missing. Please install with the '{extra}' extra: "
        f"pip install anu-ctlab-io[{extra}]"
    ) from cause


def read(path: Path, filetype: str, **kwargs: Any) -> "Dataset":
    match infer_format(path) if filetype == "auto" else Format(filetype):
        case Format.NETCDF:
            try:
                from anu_ctlab_io.netcdf import dataset_from_netcdf
            except ImportError as e:
                _raise_missing_extra("netcdf", e)
            return dataset_from_netcdf(path, **kwargs)
        case Format.ZARR:
            try:
                from anu_ctlab_io.zarr import dataset_from_zarr
            except ImportError as e:
                _raise_missing_extra("zarr", e)
            return dataset_from_zarr(path, **kwargs)

    raise ValueError(
        "Unable to construct Dataset from given `path`, perhaps specify `filetype`?",
        path,
    )


def write(
    dataset: "Dataset", path: Path, filetype: str, **kwargs: Any
) -> Delayed | None:
    match (
        infer_format(path, dataset._datatype)
        if filetype == "auto"
        else Format(filetype)
    ):
        case Format.NETCDF:
            try:
                from anu_ctlab_io.netcdf import dataset_to_netcdf
            except ImportError as e:
                _raise_missing_extra("netcdf", e)
            netcdf_kwargs = {
                k: v for k, v in kwargs.items() if k not in _ZARR_ONLY_KWARGS
            }
            return dataset_to_netcdf(dataset, path, **netcdf_kwargs)
        case Format.ZARR:
            try:
                from anu_ctlab_io.zarr import dataset_to_zarr
            except ImportError as e:
                _raise_missing_extra("zarr", e)
            return dataset_to_zarr(dataset, path, **kwargs)
        case Format.RAW:
            from anu_ctlab_io.raw import dataset_to_raw

            return dataset_to_raw(dataset, path, **kwargs)

    raise ValueError(
        "Unable to determine output format from given `path`, perhaps specify `filetype`?",
        path,
    )
