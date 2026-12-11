"""OME-Zarr 0.6 metadata, built on :py:mod:`ome_zarr_models.v06`."""

from __future__ import annotations

from collections.abc import Iterable
from copy import deepcopy
from typing import TYPE_CHECKING, Any

import numpy as np
from ome_zarr_models.v06.coordinate_transforms import (
    Affine,
    Axis,
    CoordinateSystem,
    CoordinateSystemIdentifier,
    Identity,
    NoAffineError,
)
from ome_zarr_models.v06.image import ImageAttrs
from ome_zarr_models.v06.multiscales import Dataset as OMEDataset
from ome_zarr_models.v06.multiscales import Multiscale

from anu_ctlab_io.zarr._multiscale import CHANNEL_AXIS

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


def _drop_identities_from_sequences(transform: Any) -> None:
    """Remove identity entries from every sequence in ``transform``, in place.

    shortcut: ome-zarr-models 1.9.1 fails to validate a multiscale that holds a sequence with an
    identity ("does not have a dimensionality"), because its validators call ``hasattr`` on a
    property that raises RuntimeError. An identity changes nothing, so removing it keeps the
    transform the same. Delete this when ome-zarr-models validates such sequences.
    """
    if not isinstance(transform, dict) or transform.get("type") != "sequence":
        return
    # Leave anything that is not a transform object for validation to reject.
    inner = [
        t
        for t in transform.get("transformations") or ()
        if not isinstance(t, dict) or t.get("type") != "identity"
    ]
    for t in inner:
        _drop_identities_from_sequences(t)
    if inner:
        transform["transformations"] = inner
    else:
        del transform["transformations"]
        transform["type"] = "identity"


def _walk_transforms(ome: Any, visit: Any) -> Any:
    """Apply ``visit(transform)`` to every transform in an ``ome`` attribute."""
    for multiscale in ome.get("multiscales") or ():
        for dataset in multiscale.get("datasets") or ():
            for transform in dataset.get("coordinateTransformations") or ():
                visit(transform)
        for transform in multiscale.get("coordinateTransformations") or ():
            visit(transform)
    return ome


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
    multiscale_type: str | None = None,
    name: str = "",
) -> dict[str, Any]:
    """Build the ``ome`` attribute for an OME-Zarr 0.6 image group.

    :param dimension_names: Axis names, in array order.
    :param voxel_unit: Full unit name for every axis, or ``None`` for unitless.
    :param voxel_size: Physical size of one voxel along each axis.
    :param affine: Optional transform applied after the voxel scaling, as a homogeneous matrix.
    :param levels: The pyramid levels, full resolution first.
    :param multiscale_type: The downsampling method that made the levels, if there are any.
    :param name: The multiscale's name.
    :return: A JSON-ready dict.
    """
    axes = tuple(
        Axis(name=axis_name, type="channel")
        if axis_name == CHANNEL_AXIS
        else Axis(name=axis_name, type="space", unit=voxel_unit)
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
        type=multiscale_type,
        coordinateSystems=tuple(coordinate_systems),
        datasets=tuple(
            OMEDataset.build(
                path=level.path,
                scale=[f * v for f, v in zip(level.scale, voxel_size, strict=True)],
                translation=None
                if level.translation is None
                else [
                    t * v for t, v in zip(level.translation, voxel_size, strict=True)
                ],
                coord_sys_output_name=INTRINSIC_COORDINATE_SYSTEM,
            )
            for level in levels
        ),
        coordinateTransformations=multiscale_transforms or None,
    )

    attrs = ImageAttrs(version="0.6", multiscales=[multiscale])
    dumped: dict[str, Any] = attrs.model_dump(mode="json", exclude_none=True)
    return dumped


def parse_ome_attrs(ome: Any) -> ImageAttrs:
    """Validate a raw ``ome`` attribute as OME-Zarr 0.6."""
    return ImageAttrs.model_validate(
        _walk_transforms(deepcopy(ome), _drop_identities_from_sequences)
    )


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


def intrinsic_to_output(multiscale: Any, intrinsic_name: Any, ndim: int) -> np.ndarray:
    """The multiscale-level transform out of the intrinsic system, as a homogeneous matrix.

    ``multiscales.coordinateTransformations`` holds alternative mappings between the intrinsic
    system and other systems rather than a pipeline, so one is selected by its endpoints rather
    than composing them. A mapping into the intrinsic system is inverted, but only when nothing
    maps out of it.

    :raises NotImplementedError: If more than one other system is mapped, as a :any:`Dataset` has
        a single affine and so a single output space, or if a mapping into the intrinsic system
        has no inverse.
    """
    outward: list[tuple[str | None, Any]] = []
    inward: list[tuple[str | None, Any]] = []
    for transform in multiscale.coordinateTransformations or ():
        # An endpoint with a path is a coordinate system in a child labels group, not this image's.
        if any(getattr(e, "path", None) for e in (transform.input, transform.output)):
            continue
        source, target = (
            _endpoint_name(transform.input),
            _endpoint_name(transform.output),
        )
        if source == intrinsic_name:
            outward.append((target, transform))
        elif target == intrinsic_name:
            inward.append((source, transform))

    candidates = outward or inward
    if not candidates:
        return np.eye(ndim + 1, dtype=np.float64)
    if len(candidates) > 1:
        outputs = tuple(system for system, _ in candidates)
        raise NotImplementedError(
            f"Provided zarr maps its {intrinsic_name!r} coordinate system into more than one "
            f"output system {outputs}; only a single output system is currently supported."
        ) from None
    system, transform = candidates[0]
    matrix = transform_to_matrix(transform, ndim)
    if outward:
        return matrix
    if np.isclose(np.linalg.det(matrix), 0.0):
        raise NotImplementedError(
            f"Provided zarr maps {system!r} into its {intrinsic_name!r} coordinate system with a "
            f"transform that has no inverse."
        ) from None
    return np.linalg.inv(matrix)


def transform_to_matrix(transform: Any, ndim: int) -> np.ndarray:
    """Convert a single OME-Zarr 0.6 transform to an ``(ndim + 1, ndim + 1)`` homogeneous matrix.

    :raises NotImplementedError: For transforms with no affine form, such as displacement fields.
    """
    matrix = np.eye(ndim + 1, dtype=np.float64)
    # ome-zarr-models raises for an identity because it has no dimensionality.
    if isinstance(transform, Identity):
        return matrix
    try:
        matrix[:ndim, :] = transform.as_affine().affine_matrix
    except NoAffineError:
        raise NotImplementedError(
            f"OME-Zarr coordinate transform type {transform.type!r} is not supported."
        ) from None
    return matrix
