from enum import StrEnum
from pathlib import Path

from anu_ctlab_io._datatype import DataType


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
