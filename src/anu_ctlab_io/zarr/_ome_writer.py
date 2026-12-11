"""Create and write OME-Zarr groups."""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from math import prod
from pathlib import Path
from typing import Any

import dask.array as da
import zarr
from dask.array.core import normalize_chunks
from dask.delayed import Delayed
from ome_zarr_models.v05.axes import Axis
from ome_zarr_models.v05.coordinate_transformations import (
    VectorScale,
    VectorTranslation,
)
from ome_zarr_models.v05.multiscales import Dataset as OMEDataset
from ome_zarr_models.v05.multiscales import Multiscale

from anu_ctlab_io._dataset import Dataset
from anu_ctlab_io._voxel_properties import VoxelUnit
from anu_ctlab_io.zarr._array_writer import _create_array
from anu_ctlab_io.zarr._layout import (
    ChunkShape,
    ChunkSpec,
    _resolve_zarr_layout,
)
from anu_ctlab_io.zarr._multiscale import (
    CHANNEL_AXIS,
    DownsampleFactors,
    DownsampleMethod,
    _build_direct_ome_zarr_write,
    _chunk_grid_preserves_downsample_alignment,
    _downsampled_chunks,
    _downsampled_shape,
    _safe_downsample_rechunk_shape,
    downsample_factors,
)

logger = logging.getLogger(__name__)


class OMEZarrVersion(Enum):
    """OME-Zarr specification version to use when writing."""

    v05 = "0.5"
    v06 = "0.6"
    """`OME-Zarr 0.6 <https://ngff.openmicroscopy.org/specifications/0.6/>`_.

    Unlike :any:`OMEZarrVersion.v05`, this can store a :any:`Dataset.affine`.
    """


@dataclass(frozen=True)
class _OMELevelSpec:
    shape: ChunkShape
    chunks: ChunkShape
    subchunks: ChunkShape | None

    @property
    def layout(self) -> tuple[ChunkShape, ChunkShape | None]:
        return self.chunks, self.subchunks


@dataclass(frozen=True)
class _OMELevel:
    """A pyramid level in level-0 voxel units, independent of the OME-Zarr version."""

    path: str
    scale: tuple[float, ...]
    # None when the level's voxels start at level-0 voxel centres.
    translation: tuple[float, ...] | None


def _ome_levels(
    level_shapes: Sequence[ChunkShape],
    downsample_method: DownsampleMethod,
    downsample_factors: DownsampleFactors,
) -> list[_OMELevel]:
    ndim = len(level_shapes[0])
    levels = [_OMELevel("0", (1.0,) * ndim, None)]
    factors = [1] * ndim
    for level, previous_shape in enumerate(level_shapes[:-1], start=1):
        # Downsampling leaves size-1 axes unchanged.
        factors = [
            f * min(d, s)
            for f, d, s in zip(factors, downsample_factors, previous_shape, strict=True)
        ]
        # Strided samples keep the first voxel of each block, so they stay aligned
        # with level 0. Mean and mode summarise the whole block, so they sit at
        # its centre.
        translation = (
            None
            if downsample_method == "strided"
            else tuple((f - 1) / 2 for f in factors)
        )
        levels.append(
            _OMELevel(str(level), tuple(float(f) for f in factors), translation)
        )
    return levels


def _build_ome_attrs(
    dataset: Dataset,
    dimension_names: tuple[str, ...],
    ome_zarr_version: OMEZarrVersion,
    levels: Sequence[_OMELevel],
    downsample_method: DownsampleMethod,
) -> dict[str, Any]:
    """Build the ``ome`` group attribute for the requested specification version."""
    ndim = len(dimension_names)
    has_channel = dimension_names[0] == CHANNEL_AXIS
    # TODO: 2.0.0 Drop this once voxel_size/voxel_unit are per-dimension
    voxel_size = (1.0,) * has_channel + tuple(float(v) for v in dataset.voxel_size)[
        : ndim - has_channel
    ]
    # "voxel" is not a UDUNITS-2 unit; an axis without a unit reads back as VOXEL.
    unit = (
        None
        if dataset.voxel_unit == VoxelUnit.VOXEL
        else dataset.voxel_unit.to_full_name()
    )

    if ome_zarr_version is OMEZarrVersion.v06:
        affine = dataset.affine
        if affine is not None and affine.shape != (ndim + 1, ndim + 1):
            raise ValueError(
                f"affine has shape {affine.shape}, but the data being written has {ndim} "
                f"dimensions {dimension_names} and so needs an affine of shape "
                f"{(ndim + 1, ndim + 1)}. An affine cannot be truncated to fewer dimensions."
            ) from None
        # Lazy so an ome-zarr-models without 0.6 support costs only 0.6, not all Zarr support.
        from anu_ctlab_io.zarr import _ome_0_6

        return _ome_0_6.build_ome_attrs(
            dimension_names=dimension_names,
            voxel_unit=unit,
            voxel_size=voxel_size,
            affine=affine,
            levels=levels,
            multiscale_type=downsample_method if len(levels) > 1 else None,
        )

    # 0.5: the voxel size goes on the multiscale and the datasets carry only the pyramid
    # factors. This is the opposite placement from 0.6, and is kept as-is for compatibility
    # with data already written.
    datasets = []
    for level in levels:
        scale = VectorScale(type="scale", scale=list(level.scale))
        transforms: tuple[VectorScale] | tuple[VectorScale, VectorTranslation] = (
            (scale,)
            if level.translation is None
            else (
                scale,
                VectorTranslation(
                    type="translation", translation=list(level.translation)
                ),
            )
        )
        datasets.append(
            OMEDataset(path=level.path, coordinateTransformations=transforms)
        )
    multiscale = Multiscale(
        name="",
        axes=[
            Axis(name=name, type="channel")
            if name == CHANNEL_AXIS
            else Axis(name=name, type="space", unit=unit)
            for name in dimension_names
        ],
        datasets=tuple(datasets),
        coordinateTransformations=(VectorScale(type="scale", scale=list(voxel_size)),),
    )
    return {
        "version": ome_zarr_version.value,
        "multiscales": [multiscale.model_dump(mode="json", exclude_none=True)],
    }


def _resolve_ome_level_layout(
    *,
    level_shape: ChunkShape,
    chunk_grid: tuple[tuple[int, ...], ...],
    chunks: ChunkSpec,
    subchunks: ChunkSpec | None,
    rechunk_before_store: bool,
    preferred_chunks: ChunkShape | None = None,
) -> tuple[ChunkShape, ChunkShape | None]:
    if rechunk_before_store:
        return _resolve_zarr_layout(
            shape=level_shape,
            chunks=chunks,
            subchunks=subchunks,
            aligned_chunks=None,
        )

    if chunks == "auto" and subchunks is not None and preferred_chunks is not None:
        try:
            return _resolve_zarr_layout(
                shape=level_shape,
                chunks=preferred_chunks,
                subchunks=subchunks,
                aligned_chunks=chunk_grid,
            )
        except ValueError:
            logger.debug(
                "Ignoring preferred OME-Zarr level layout=%s for shape=%s "
                "because it is incompatible with the downsampled chunk grid.",
                preferred_chunks,
                level_shape,
            )

    try:
        return _resolve_zarr_layout(
            shape=level_shape,
            chunks=chunks,
            subchunks=subchunks,
            aligned_chunks=chunk_grid,
        )
    except ValueError:
        logger.debug(
            "Falling back to rechunked storage for OME-Zarr level shape=%s "
            "because the layout is incompatible with the downsampled chunk grid.",
            level_shape,
        )
        return _resolve_zarr_layout(
            shape=level_shape,
            chunks=chunks,
            subchunks=subchunks,
            aligned_chunks=None,
        )


def _write_ome_zarr_group(
    data_array: da.Array,
    path: Path,
    dataset: Dataset,
    *,
    chunks: ChunkSpec,
    subchunks: ChunkSpec | None,
    create_array_kwargs: dict[str, Any],
    mango_attrs: dict[str, Any] | None,
    ome_zarr_version: OMEZarrVersion,
    rechunk_before_store: bool,
    multiscale: bool,
    downsample_method: DownsampleMethod,
    dimension_separator_threshold: int | None,
) -> Delayed:
    """Write data as an OME-Zarr group, optionally using Zarr v3 sharding.

    In Zarr v3 sharding:
    - chunks = primary write chunks
    - subchunks = subdivisions within each sharded chunk

    If ``subchunks`` is ``None``, the array is written without the sharding codec.
    """

    ndim = data_array.ndim
    dimension_names = dataset.dimension_names[:ndim]
    factors = downsample_factors(dimension_names)
    if downsample_method == "mode" and CHANNEL_AXIS in dimension_names:
        # A mode per channel can combine channels of different voxels into a colour
        # that is not in the data.
        raise ValueError(
            "downsample_method='mode' is not supported for data with a channel axis."
        )

    level_chunks, level_subchunks = _resolve_zarr_layout(
        shape=data_array.shape,
        chunks=chunks,
        subchunks=subchunks,
        aligned_chunks=data_array.chunks if not rechunk_before_store else None,
    )
    logger.debug(
        "Resolved OME-Zarr level 0 layout: chunks=%s, subchunks=%s, rechunk_before_store=%s",
        level_chunks,
        level_subchunks,
        rechunk_before_store,
    )

    store_data_array = data_array
    if rechunk_before_store:
        logger.debug(
            "Rechunking input for OME-Zarr write: source_chunks=%s, write_shape=%s",
            data_array.chunks,
            level_chunks,
        )
        store_data_array = data_array.rechunk(level_chunks)  # type: ignore[no-untyped-call]
    else:
        logger.debug(
            "Skipping input rechunk for OME-Zarr write: source_chunks=%s",
            data_array.chunks,
        )

    level_specs: list[_OMELevelSpec] = [
        _OMELevelSpec(data_array.shape, level_chunks, level_subchunks)
    ]
    level_0_store_unit = level_subchunks or level_chunks
    level_0_store_unit_elements = prod(level_0_store_unit)
    if multiscale:
        # Only chunk grids are planned here; _build_direct_ome_zarr_write does the writes.
        current_shape, current_chunks = data_array.shape, data_array.chunks
        current_layout = (level_chunks, level_subchunks)
        while prod(current_shape) > level_0_store_unit_elements:
            if not _chunk_grid_preserves_downsample_alignment(current_chunks, factors):
                current_chunks = normalize_chunks(  # type: ignore[no-untyped-call]
                    _safe_downsample_rechunk_shape(
                        current_shape, current_layout[0], factors
                    ),
                    current_shape,
                )
            current_chunks = _downsampled_chunks(current_chunks, factors)
            next_shape = _downsampled_shape(current_shape, factors)
            current_layout = _resolve_ome_level_layout(
                level_shape=next_shape,
                chunk_grid=current_chunks,
                chunks=chunks,
                subchunks=subchunks,
                rechunk_before_store=rechunk_before_store,
                preferred_chunks=_downsampled_shape(current_layout[0], factors),
            )
            level_specs.append(_OMELevelSpec(next_shape, *current_layout))
            current_shape = next_shape
        logger.debug(
            "Stopping OME-Zarr pyramid at level %s because shape=%s fits "
            "within one level-0 storage unit=%s.",
            len(level_specs) - 1,
            current_shape,
            level_0_store_unit,
        )

    # Only touch the disk once the layout is validated, so a bad layout keeps an existing store.
    root = zarr.create_group(path, overwrite=True)
    root.attrs["ome"] = _build_ome_attrs(
        dataset,
        dimension_names,
        ome_zarr_version,
        _ome_levels([spec.shape for spec in level_specs], downsample_method, factors),
        downsample_method,
    )

    if mango_attrs:
        root.attrs["mango"] = mango_attrs

    zarr_arrays = [
        _create_array(
            path,
            name=str(level),
            shape=spec.shape,
            dtype=data_array.dtype,
            dimension_names=dimension_names,
            chunks=spec.chunks,
            # A shard holding a single subchunk only adds sharding overhead.
            subchunks=None if spec.subchunks == spec.chunks else spec.subchunks,
            create_array_kwargs=create_array_kwargs,
            dimension_separator_threshold=dimension_separator_threshold,
        )
        for level, spec in enumerate(level_specs)
    ]

    return _build_direct_ome_zarr_write(
        store_data_array,
        path,
        zarr_arrays,
        [spec.shape for spec in level_specs],
        [spec.layout for spec in level_specs],
        downsample_method,
        factors,
    )
