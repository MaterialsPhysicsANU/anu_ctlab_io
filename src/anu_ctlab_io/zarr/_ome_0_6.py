"""OME-Zarr 0.6 metadata, built on :py:mod:`ome_zarr_models.v06`."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import numpy as np
from ome_zarr_models.v06.coordinate_transforms import (
    Affine,
    Axis,
    CoordinateSystem,
    CoordinateSystemIdentifier,
    Scale,
    Sequence,
    Translation,
)
from ome_zarr_models.v06.image import ImageAttrs
from ome_zarr_models.v06.multiscales import Dataset as OMEDataset
from ome_zarr_models.v06.multiscales import Multiscale

if TYPE_CHECKING:
    from anu_ctlab_io.zarr._ome_writer import _OMELevel

__all__ = [
    "INTRINSIC_COORDINATE_SYSTEM",
    "PHYSICAL_COORDINATE_SYSTEM",
    "build_ome_attrs",
    "parse_ome_attrs",
]

INTRINSIC_COORDINATE_SYSTEM = "intrinsic"
"""The array's own physical space, reached by scaling array indices by the voxel size.

0.6 uses this term for exactly this space, and mango writes the same name.
"""

PHYSICAL_COORDINATE_SYSTEM = "physical"
"""The space reached from :data:`INTRINSIC_COORDINATE_SYSTEM` by applying the affine."""


def _affine_to_rows(affine: np.ndarray) -> tuple[tuple[float, ...], ...]:
    """The upper ``ndim x (ndim + 1)`` block of a homogeneous matrix, as 0.6 stores it."""
    ndim = affine.shape[0] - 1
    return tuple(tuple(float(v) for v in row) for row in affine[:ndim, :])


def build_ome_attrs(
    *,
    dimension_names: tuple[str, ...],
    voxel_unit: str | None,
    voxel_size: tuple[float, ...],
    affine: np.ndarray | None,
    levels: Iterable[_OMELevel],
    name: str = "",
) -> dict[str, Any]:
    """Build the ``ome`` attribute for an OME-Zarr 0.6 image group.

    :param dimension_names: Axis names, in array order.
    :param voxel_unit: Full unit name for every axis, or ``None`` for unitless.
    :param voxel_size: Physical size of one voxel along each axis.
    :param affine: Optional transform applied after the voxel scaling, as a homogeneous matrix.
    :param levels: The pyramid levels, full resolution first.
    :param name: The multiscale's name.
    :return: A JSON-ready dict.
    """
    axes = tuple(
        Axis(name=axis_name, type="space", unit=voxel_unit)
        for axis_name in dimension_names
    )

    coordinate_systems = [CoordinateSystem(name=INTRINSIC_COORDINATE_SYSTEM, axes=axes)]
    multiscale_transforms: tuple[Affine, ...] = ()

    if affine is not None:
        # 0.6 requires every declared coordinate system to be reachable, so "physical" only
        # exists when there is a transform mapping into it.
        coordinate_systems.append(
            CoordinateSystem(name=PHYSICAL_COORDINATE_SYSTEM, axes=axes)
        )
        multiscale_transforms = (
            Affine(
                type="affine",
                affine=_affine_to_rows(affine),
                input=CoordinateSystemIdentifier(name=INTRINSIC_COORDINATE_SYSTEM),
                output=CoordinateSystemIdentifier(name=PHYSICAL_COORDINATE_SYSTEM),
            ),
        )

    # 0.6 restricts a dataset to a single scale/identity/sequence, and wants the scale to carry
    # the voxel size. Note this is the opposite placement from this library's 0.5 output, which
    # puts only the pyramid factors here and the voxel size on the multiscale.
    multiscale = Multiscale(
        name=name,
        coordinateSystems=tuple(coordinate_systems),
        datasets=tuple(_level_dataset(level, voxel_size) for level in levels),
        coordinateTransformations=multiscale_transforms or None,
    )

    attrs = ImageAttrs(version="0.6", multiscales=[multiscale])
    dumped: dict[str, Any] = attrs.model_dump(mode="json", exclude_none=True)
    return dumped


def _level_dataset(level: _OMELevel, voxel_size: tuple[float, ...]) -> OMEDataset:
    """A pyramid level's dataset, mapping its array indices into the intrinsic system."""
    scale = Scale(
        type="scale",
        scale=tuple(f * v for f, v in zip(level.scale, voxel_size, strict=True)),
    )
    source = CoordinateSystemIdentifier(path=level.path)
    target = CoordinateSystemIdentifier(name=INTRINSIC_COORDINATE_SYSTEM)
    if level.translation is None:
        transform: Scale | Sequence = scale.model_copy(
            update={"input": source, "output": target}
        )
    else:
        translation = tuple(
            t * v for t, v in zip(level.translation, voxel_size, strict=True)
        )
        transform = Sequence(
            type="sequence",
            transformations=(
                scale,
                Translation(type="translation", translation=translation),
            ),
            input=source,
            output=target,
        )
    return OMEDataset(path=level.path, coordinateTransformations=(transform,))


def parse_ome_attrs(ome: Any) -> ImageAttrs:
    """Validate a raw ``ome`` attribute as OME-Zarr 0.6."""
    return ImageAttrs.model_validate(ome)
