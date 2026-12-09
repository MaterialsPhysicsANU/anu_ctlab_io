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
    Identity,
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


def _rows_to_affine(rows: Any, ndim: int) -> np.ndarray:
    """Inverse of :func:`_affine_to_rows`: re-add the implied ``[0, ..., 0, 1]`` row."""
    matrix = np.eye(ndim + 1, dtype=np.float64)
    array = np.asarray(rows, dtype=np.float64)
    if array.shape != (ndim, ndim + 1):
        raise ValueError(
            f"Expected an affine of shape {(ndim, ndim + 1)} for {ndim} dimensions, "
            f"got {array.shape}."
        )
    matrix[:ndim, :] = array
    return matrix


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


def _endpoint_name(endpoint: Any) -> str | None:
    """The coordinate system an endpoint names, or ``None`` if it names an array or nothing."""
    if endpoint is None:
        return None
    name: str | None = getattr(endpoint, "name", None)
    return name


def is_scale_like(matrix: np.ndarray, ndim: int) -> bool:
    """Whether a homogeneous matrix is a diagonal scale, optionally with a translation."""
    linear = matrix[:ndim, :ndim]
    return bool(np.allclose(linear, np.diag(np.diagonal(linear))))


def intrinsic_coordinate_system(multiscale: Any, dataset: Any) -> Any:
    """The coordinate system a dataset's transform maps into.

    :raises ValueError: If the dataset transform names a system the multiscale does not declare.
    """
    coordinate_systems = multiscale.coordinateSystems
    transforms = dataset.coordinateTransformations
    name = _endpoint_name(transforms[-1].output) if transforms else None

    for coordinate_system in coordinate_systems:
        if coordinate_system.name == name:
            return coordinate_system

    declared = tuple(system.name for system in coordinate_systems)
    raise ValueError(
        f"The dataset coordinateTransformations of the provided zarr map into a coordinate "
        f"system {name!r}, which is not among the declared coordinateSystems {declared}."
    ) from None


def intrinsic_to_output(multiscale: Any, intrinsic_name: Any, ndim: int) -> np.ndarray:
    """The multiscale-level transform out of the intrinsic system, as a homogeneous matrix.

    ``multiscales.coordinateTransformations`` holds alternative mappings out of the intrinsic
    system rather than a pipeline, so one is selected by its endpoints rather than composing them.

    :raises NotImplementedError: If more than one maps out of the intrinsic system, as a
        :any:`Dataset` has a single affine and so a single output space.
    """
    # 0.6 requires an `input`, but the models leave it optional; a transform declaring none is
    # under-specified rather than pointing elsewhere, so keep it and let the check below decide.
    candidates = [
        transform
        for transform in multiscale.coordinateTransformations or ()
        if _endpoint_name(transform.input) in (intrinsic_name, None)
    ]

    if not candidates:
        return np.eye(ndim + 1, dtype=np.float64)
    if len(candidates) > 1:
        outputs = tuple(_endpoint_name(transform.output) for transform in candidates)
        raise NotImplementedError(
            f"Provided zarr maps its {intrinsic_name!r} coordinate system into more than one "
            f"output system {outputs}; only a single output system is currently supported."
        ) from None
    return transform_to_matrix(candidates[0], ndim)


def transform_to_matrix(transform: Any, ndim: int) -> np.ndarray:
    """Convert a single 0.6 transform to a homogeneous matrix.

    A ``sequence`` is composed in list order, so ``[A, B]`` means ``B @ A`` — transforms are
    applied first-to-last, which is the matrix product in the opposite order.

    :param transform: One of the transform models from :py:mod:`ome_zarr_models.v06`.
    :param ndim: Number of spatial dimensions.
    :return: An ``(ndim + 1, ndim + 1)`` homogeneous matrix.
    :raises NotImplementedError: For 0.6 transform types this library cannot represent.
    """
    matrix = np.eye(ndim + 1, dtype=np.float64)
    if isinstance(transform, Identity):
        return matrix
    if isinstance(transform, Scale):
        matrix[:ndim, :ndim] = np.diag(np.asarray(transform.scale, dtype=np.float64))
        return matrix
    if isinstance(transform, Translation):
        matrix[:ndim, ndim] = np.asarray(transform.translation, dtype=np.float64)
        return matrix
    if isinstance(transform, Affine):
        if transform.affine is None:
            raise NotImplementedError(
                "Affine transforms stored by path are not supported, only inline matrices."
            )
        return _rows_to_affine(transform.affine, ndim)
    if isinstance(transform, Sequence):
        composed = np.eye(ndim + 1, dtype=np.float64)
        for inner in transform.transformations:
            composed = transform_to_matrix(inner, ndim) @ composed
        return composed
    raise NotImplementedError(
        f"OME-Zarr coordinate transform type {getattr(transform, 'type', type(transform))!r} "
        f"is not supported."
    )


def compose_transforms(transforms: Any, ndim: int) -> np.ndarray:
    """Compose transforms applied in list order into one matrix; identity if there are none."""
    composed = np.eye(ndim + 1, dtype=np.float64)
    for transform in transforms or ():
        composed = transform_to_matrix(transform, ndim) @ composed
    return composed
