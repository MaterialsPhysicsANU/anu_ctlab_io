"""Read and write data from/to the ANU CTLab zarr data format.

This is an optional extra module, and must be explicitly installed to be used (e.g., ``pip install anu_ctlab_io[zarr]``)."""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import zarr
from ome_zarr_models.common.coordinate_transformations import (
    ScaleTransform,
    TranslationTransform,
    VectorScale,
)

from anu_ctlab_io._dataset import Dataset, _mango_attributes
from anu_ctlab_io._datatype import DataType
from anu_ctlab_io._parse_history import History
from anu_ctlab_io._voxel_properties import VoxelUnit
from anu_ctlab_io.zarr._writer import OMEZarrVersion, dataset_to_zarr

ValidTransform = (
    tuple[ScaleTransform] | tuple[ScaleTransform, TranslationTransform]
)  # ValidTransform is not in __all__ of ome_zarr_models

__all__ = ["OMEZarrVersion", "dataset_from_zarr", "dataset_to_zarr"]


def dataset_from_zarr(path: Path, *, level: int = 0, **kwargs: Any) -> Dataset:
    """Loads a :any:`Dataset` from the path to a zarr.

    This method is used by :any:`Dataset.from_path`, by preference call that constructor directly.

    :param Path: The path to the zarr to be loaded
    :param level: The OME-Zarr multiscale level to load. Level 0 is full resolution.
    :param kwargs: Currently this method consumes no kwargs, but will pass provided kwargs to ``dask.Array.from_path``."""
    data = zarr.open(path, zarr_format=3)
    if isinstance(data, zarr.Array):
        if level != 0:
            raise ValueError(
                f"level {level} requested, but {path} is a plain zarr array with no multiscale levels."
            )
        return _dataset_from_zarr_array(path, **kwargs)
    elif isinstance(data, zarr.Group):
        return _dataset_from_zarr_group(path, level, **kwargs)
    else:
        raise TypeError(f"Unsupported zarr data type: {type(data)}") from None


def _dataset_from_zarr_array(path: Path, **kwargs: Any) -> Dataset:
    za = zarr.open_array(path, zarr_format=3)
    data = da.from_zarr(za, **kwargs)  # type: ignore[no-untyped-call]
    dimension_names: tuple[str, ...] = za.metadata.dimension_names  # type: ignore[assignment, union-attr]

    if "mango" not in za.attrs:
        # Handle a plain Zarr array that has no mango attributes
        voxel_unit = VoxelUnit.VOXEL
        voxel_size = (np.float32(1.0), np.float32(1.0), np.float32(1.0))
        datatype = None
        history: History = {}
        dataset_id = None
        attributes = {}
    else:
        attrs: dict[str, Any] = dict(za.attrs)["mango"]  # type: ignore[assignment]
        voxel_unit = VoxelUnit.from_str(attrs["voxel_unit"])
        voxel_size = attrs["voxel_size_xyz"]
        datatype = DataType.from_basename(attrs["basename"])
        history = attrs["history"]
        dataset_id_raw = attrs.get("dataset_id")
        dataset_id = str(dataset_id_raw) if dataset_id_raw is not None else None
        attributes = _mango_attributes(attrs)

    return Dataset(
        data=data,
        dimension_names=dimension_names,
        datatype=datatype,
        voxel_unit=voxel_unit,
        voxel_size=voxel_size,
        history=history,
        dataset_id=dataset_id,
        attributes=attributes,
    )


def _dataset_from_zarr_group(path: Path, level: int, **kwargs: Any) -> Dataset:
    zg = zarr.open_group(path, zarr_format=3)

    # Dispatch before validating: the version-specific models pin `version` to a literal, so
    # handing 0.6 metadata to the 0.5 model fails with a confusing schema error rather than a
    # useful one.
    ome_attrs = zg.attrs.get("ome")
    version = ome_attrs.get("version") if isinstance(ome_attrs, Mapping) else None
    if version == "0.6":
        return _dataset_from_ome_0_6_group(path, zg, level, **kwargs)
    return _dataset_from_ome_0_5_group(path, zg, level, **kwargs)


def _multiscale_level(datasets: Sequence[Any], level: int) -> Any:
    if not 0 <= level < len(datasets):
        raise ValueError(
            f"level {level} is out of range: the zarr has {len(datasets)} multiscale levels."
        )
    return datasets[level]


def _mango_metadata(
    attrs: Mapping[str, Any],
) -> tuple[DataType | None, History, str | None, dict[str, Any]]:
    """Read the metadata out of a group's ``mango`` attribute.

    :param attrs: The group's attributes.
    :return: ``(datatype, history, dataset_id, attributes)``, with neutral values when there is
        no ``mango`` attribute - a plain OME-Zarr dataset written by some other tool.
    """
    if "mango" not in attrs:
        return None, {}, None, {}

    mango_attrs = attrs["mango"]
    if not isinstance(mango_attrs, Mapping):
        raise TypeError(
            f'Expected "mango" attribute to be a Mapping, got {type(mango_attrs)}'
        ) from None
    basename = mango_attrs["basename"]
    if not isinstance(basename, str):
        raise TypeError(
            f'Expected mango "basename" to be a str, got {type(basename)}'
        ) from None
    dataset_id_raw = mango_attrs.get("dataset_id")
    return (
        DataType.from_basename(basename),
        mango_attrs["history"],
        str(dataset_id_raw) if dataset_id_raw is not None else None,
        _mango_attributes(mango_attrs),
    )


def _dataset_from_ome_0_6_group(
    path: Path, zg: zarr.Group, level: int, **kwargs: Any
) -> Dataset:
    """Read an OME-Zarr 0.6 image group."""
    from ome_zarr_models.v06.coordinate_transforms import Identity

    from anu_ctlab_io.zarr._ome_0_6 import (
        intrinsic_to_output,
        is_scale_like,
        parse_ome_attrs,
        transform_to_matrix,
    )

    attrs = parse_ome_attrs(zg.attrs["ome"])
    multiscales = attrs.multiscales
    if len(multiscales) > 1:
        raise NotImplementedError(
            "Only single multiscale images are currently supported."
        ) from None

    multiscale = multiscales[0]
    dataset = _multiscale_level(multiscale.datasets, level)
    data = da.from_zarr(path, component=dataset.path, **kwargs)  # type: ignore[no-untyped-call]

    # In 0.6 the axes live on the coordinate systems rather than the multiscale.
    intrinsic = multiscale.intrinsic_coordinate_system

    _check_axes(intrinsic.axes, data.ndim)

    dimension_names = tuple(str(axis.name) for axis in intrinsic.axes)
    voxel_unit = _space_axes_unit(intrinsic.axes)

    ndim = len(dimension_names)
    # The dataset transform maps array indices to the intrinsic system, a multiscale-level
    # transform maps that on to an output system. Everything but the scale becomes the affine.
    index_to_intrinsic = transform_to_matrix(dataset.coordinateTransformations[0], ndim)
    to_output = intrinsic_to_output(multiscale, intrinsic.name, ndim)

    if not is_scale_like(index_to_intrinsic, ndim):
        raise NotImplementedError(
            "The dataset coordinateTransformations of the provided zarr are not a scale, "
            "optionally with a translation. A rotation or shear between array indices and the "
            f"{intrinsic.name!r} coordinate system cannot be represented as a voxel size."
        ) from None

    # The voxel size is the dataset scale, which is where this library writes it. Only an
    # identity there leaves it to a scale on the multiscale, the placement 0.5 used. Checking the
    # type, not the matrix, keeps a written voxel size of 1 apart from no voxel size.
    full = to_output @ index_to_intrinsic
    scale_source = (
        full
        if isinstance(dataset.coordinateTransformations[0], Identity)
        and is_scale_like(to_output, ndim)
        else index_to_intrinsic
    )

    # A voxel size is a length; a negative scale is an axis flip, which goes in the affine.
    scale = np.abs(np.diagonal(scale_source)[:ndim])
    if np.any(scale == 0.0):
        raise ValueError(
            f"Provided zarr has a degenerate voxel size {tuple(scale)}, derived from its "
            f"coordinateTransformations."
        ) from None

    scale_only = np.eye(ndim + 1, dtype=np.float64)
    scale_only[:ndim, :ndim] = np.diag(scale)
    transform = full @ np.linalg.inv(scale_only)
    affine = None if np.allclose(transform, np.eye(ndim + 1)) else transform

    voxel_size = (np.float32(scale[-3]), np.float32(scale[-2]), np.float32(scale[-1]))

    datatype, history, dataset_id, attributes = _mango_metadata(zg.attrs)

    return Dataset(
        data=data,
        dimension_names=dimension_names,
        datatype=datatype,
        voxel_unit=voxel_unit,
        voxel_size=voxel_size,
        history=history,
        dataset_id=dataset_id,
        affine=affine,
        attributes=attributes,
    )


def _cast_unit(unit: str | Any | None) -> str | None:
    if unit is None or isinstance(unit, str):
        return unit
    raise ValueError(f"Unsupported unit type: {unit}")


def _check_axes(axes: Sequence[Any], ndim: int) -> None:
    """Require 3 space axes, optionally after one channel axis, one per array dimension."""
    types = [axis.type for axis in axes]
    if types not in (["space"] * 3, ["channel", *["space"] * 3]):
        raise ValueError(
            f"Provided zarr has axes of types {types}, should have 3 space axes, "
            "optionally after one channel axis."
        ) from None
    if len(axes) != ndim:
        raise ValueError(
            f"Provided zarr has {len(axes)} axes for an array with {ndim} dimensions."
        ) from None


def _space_axes_unit(axes: Sequence[Any]) -> VoxelUnit:
    return _single_voxel_unit(
        tuple(_cast_unit(axis.unit) for axis in axes if axis.type == "space")
    )


def _single_voxel_unit(units: tuple[str | None, ...]) -> VoxelUnit:
    """Collapse per-axis units to the one :any:`VoxelUnit` a :any:`Dataset` can hold."""
    if not all(u == units[0] for u in units):
        raise ValueError(
            f"Provided zarr has differing units {units}, these should all be equal."
        ) from None
    if units[0] is None:
        return VoxelUnit.VOXEL
    return VoxelUnit.from_str(units[0])


def _dataset_from_ome_0_5_group(
    path: Path, zg: zarr.Group, level: int, **kwargs: Any
) -> Dataset:
    from ome_zarr_models.v05.image import Image

    ome = Image.from_zarr(zg)
    multiscales = ome.ome_attributes.multiscales
    if len(multiscales) > 1:
        raise NotImplementedError(
            "Only single multiscale images are currently supported."
        ) from None

    multiscale = multiscales[0]
    dataset = _multiscale_level(multiscale.datasets, level)
    data = da.from_zarr(path, component=dataset.path, **kwargs)  # type: ignore[no-untyped-call]

    _check_axes(multiscale.axes, data.ndim)

    dimension_names = tuple(
        [str(axis.name) for axis in multiscale.axes]
    )  # NOTE: str cast needed due to a mismatch in ome_zarr_models with the ome_zarr spec

    voxel_unit = _space_axes_unit(multiscale.axes)

    # Calculate the voxel size from the transformations
    def extract_vector_scale(
        transformations: ValidTransform | None,
    ) -> tuple[float, ...]:
        """Extracts the scale from a list of coordinate transformations, expects VectorScale."""
        if transformations and len(transformations) > 0:
            scale_transform = transformations[0]
            if isinstance(scale_transform, VectorScale):
                scale = scale_transform.scale
                if len(scale) != len(dimension_names):
                    raise ValueError(
                        f"Provided zarr has {len(scale)} scale factors provided, should have {len(dimension_names)}."
                    ) from None
                return tuple(scale)
            else:
                raise NotImplementedError(
                    "Only vector scales are currently supported for coordinate transformations."
                ) from None
        return (1.0,) * len(dimension_names)

    voxel_size_dataset = extract_vector_scale(dataset.coordinateTransformations)
    voxel_size_root = extract_vector_scale(multiscale.coordinateTransformations)
    # The space axes are last, as OME-Zarr requires.
    voxel_size = tuple(np.array(voxel_size_dataset) * np.array(voxel_size_root))[-3:]

    datatype, history, dataset_id, attributes = _mango_metadata(zg.attrs)

    return Dataset(
        data=data,
        dimension_names=dimension_names,
        datatype=datatype,
        voxel_unit=voxel_unit,
        voxel_size=voxel_size,
        history=history,
        dataset_id=dataset_id,
        attributes=attributes,
    )
