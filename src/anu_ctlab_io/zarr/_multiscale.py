"""Build and write OME-Zarr multiscale pyramids."""

import itertools
from collections.abc import Sequence
from math import prod
from pathlib import Path
from typing import Any, Literal, cast

import dask.array as da
import numpy as np
import zarr
from dask.array.core import normalize_chunks, slices_from_chunks
from dask.base import tokenize
from dask.delayed import Delayed, delayed

from anu_ctlab_io.zarr._layout import ChunkShape

type DownsampleMethod = Literal["strided", "mean", "mode"]
type DownsampleFactors = tuple[int, ...]

# Source elements downsampled at once, bounding temporary memory for large blocks.
_DOWNSAMPLE_SLAB_ELEMENTS = 2**24
# Maximum source elements read from an unsharded Zarr array at once when
# downsampling a stored level.
_DOWNSAMPLE_READ_ELEMENTS = 2**28


# The axis that OME-Zarr output declares as a "channel" axis. Every other axis is "space".
CHANNEL_AXIS = "c"


def downsample_factors(dimension_names: Sequence[str]) -> DownsampleFactors:
    """Per-axis downsampling factors: a channel axis keeps every channel."""
    return tuple(1 if name == CHANNEL_AXIS else 2 for name in dimension_names)


def _chunk_grid_preserves_downsample_alignment(
    chunks: tuple[tuple[int, ...], ...],
    factors: DownsampleFactors,
) -> bool:
    """Return whether each chunk starts on a global downsampling boundary."""
    for axis_chunks, factor in zip(chunks, factors, strict=True):
        if not axis_chunks:
            return False
        if any(int(chunk) <= 0 for chunk in axis_chunks):
            return False
        if any(int(chunk) % factor for chunk in axis_chunks[:-1]):
            return False
    return True


def _downsampled_chunks(
    chunks: tuple[tuple[int, ...], ...],
    factors: DownsampleFactors,
) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple(-(-int(chunk) // factor) for chunk in axis_chunks)
        for axis_chunks, factor in zip(chunks, factors, strict=True)
    )


def _downsampled_shape(shape: ChunkShape, factors: DownsampleFactors) -> ChunkShape:
    return tuple(
        -(-axis_size // factor)
        for axis_size, factor in zip(shape, factors, strict=True)
    )


def _safe_downsample_rechunk_shape(
    shape: ChunkShape,
    preferred_chunks: ChunkShape,
    factors: DownsampleFactors,
) -> ChunkShape:
    return tuple(
        axis_size
        if preferred_chunk >= axis_size
        else max(factor, preferred_chunk - preferred_chunk % factor)
        for axis_size, preferred_chunk, factor in zip(
            shape, preferred_chunks, factors, strict=True
        )
    )


def _cast_mean_downsampled_block(block: np.ndarray, dtype: np.dtype[Any]) -> np.ndarray:
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(block), info.min, info.max).astype(dtype)
    return block.astype(dtype)


def _downsample_block(
    block: np.ndarray,
    method: DownsampleMethod,
    factors: DownsampleFactors,
) -> np.ndarray:
    if method == "strided":
        return block[tuple(slice(None, None, factor) for factor in factors)]

    output = np.empty(_downsampled_shape(block.shape, factors), dtype=block.dtype)
    rows = _downsample_slab_rows(block.shape, _DOWNSAMPLE_SLAB_ELEMENTS, factors[0])
    for start in range(0, output.shape[0], rows):
        stop = min(start + rows, output.shape[0])
        output[start:stop] = _downsample_slab(
            block[factors[0] * start : factors[0] * stop], method, factors
        )
    return output


def _downsample_slab(
    block: np.ndarray,
    method: Literal["mean", "mode"],
    factors: DownsampleFactors,
) -> np.ndarray:
    if method == "mode":
        return _downsample_block_mode(block, factors)

    downsampled = _downsample_block_mean(block, factors)
    return _cast_mean_downsampled_block(downsampled, np.dtype(block.dtype))


def _downsample_slab_rows(
    source_shape: ChunkShape,
    slab_elements: int,
    row_factor: int,
    source_row_alignment: int = 1,
) -> int:
    """Return the number of output rows (axis 0) to downsample per slab.

    Slabs span about ``slab_elements`` source elements, rounded to a multiple of
    ``source_row_alignment`` source rows when possible.
    """
    source_rows = slab_elements // max(1, prod(source_shape[1:]))
    source_rows = max(
        source_row_alignment, source_rows - source_rows % source_row_alignment
    )
    return max(1, source_rows // row_factor)


def _downsample_offset_parts(
    block: np.ndarray,
    factors: DownsampleFactors,
) -> list[tuple[np.ndarray, tuple[slice, ...]]]:
    parts = []
    for offsets in np.ndindex(factors):
        part_index = tuple(
            slice(int(offset), None, factor)
            for offset, factor in zip(offsets, factors, strict=True)
        )
        part = block[part_index]
        parts.append((part, tuple(slice(0, axis_size) for axis_size in part.shape)))
    return parts


def _downsample_block_mean(block: np.ndarray, factors: DownsampleFactors) -> np.ndarray:
    output_shape = _downsampled_shape(block.shape, factors)
    total = np.zeros(output_shape, dtype=np.float64)
    count = np.zeros(output_shape, dtype=np.uint8)
    for part, part_slice in _downsample_offset_parts(block, factors):
        total[part_slice] += part
        count[part_slice] += 1
    return cast(np.ndarray, total / count)


def _downsample_block_mode(block: np.ndarray, factors: DownsampleFactors) -> np.ndarray:
    output_shape = _downsampled_shape(block.shape, factors)
    parts = _downsample_offset_parts(block, factors)
    values = np.empty((len(parts), *output_shape), dtype=block.dtype)
    valid = np.zeros((len(parts), *output_shape), dtype=bool)
    for index, (part, part_slice) in enumerate(parts):
        destination: tuple[int | slice, ...] = (index, *part_slice)
        values[destination] = part
        valid[destination] = True

    # Keep a running best (highest count, then smallest value) over the prod(factors)
    # candidates. The first candidate is always valid, so invalid candidates
    # (count 0) never win.
    best_values: np.ndarray = values[0].copy()
    best_counts = np.zeros(output_shape, dtype=np.uint8)
    counts = np.empty(output_shape, dtype=np.uint8)
    matches = np.empty(output_shape, dtype=bool)
    for index in range(len(values)):
        counts.fill(0)
        for other in range(len(values)):
            np.equal(values[other], values[index], out=matches)
            matches &= valid[other]
            counts += matches
        counts *= valid[index]
        better = (counts > best_counts) | (
            (counts == best_counts) & (values[index] < best_values)
        )
        np.copyto(best_values, values[index], where=better)
        np.copyto(best_counts, counts, where=better)
    return best_values


def _complete_delayed_writes(*_results: Any) -> None:
    """Barrier task used to make write dependencies explicit in Dask graphs."""
    return None


def _combine_delayed(tasks: Sequence[Delayed], *, dask_key_name: str) -> Delayed:
    return cast(
        Delayed,
        delayed(_complete_delayed_writes)(*tasks, dask_key_name=dask_key_name),
    )


def _chunk_grid_aligns_with_storage(
    shape: ChunkShape,
    chunks: tuple[tuple[int, ...], ...],
    storage_unit: ChunkShape,
) -> bool:
    """Return whether chunk boundaries cannot split a storage chunk or shard."""
    for axis_size, axis_chunks, storage_size in zip(
        shape, chunks, storage_unit, strict=True
    ):
        offset = 0
        for chunk in axis_chunks[:-1]:
            offset += int(chunk)
            if offset != axis_size and offset % storage_size != 0:
                return False
    return True


def _downsample_region(
    region: tuple[slice, ...], factors: DownsampleFactors
) -> tuple[slice, ...]:
    return tuple(
        slice(cast(int, item.start) // factor, -(-cast(int, item.stop) // factor))
        for item, factor in zip(region, factors, strict=True)
    )


def _upsampled_source_region(
    region: tuple[slice, ...],
    source_shape: ChunkShape,
    factors: DownsampleFactors,
) -> tuple[slice, ...]:
    return tuple(
        slice(
            cast(int, item.start) * factor,
            min(cast(int, item.stop) * factor, axis_size),
        )
        for item, axis_size, factor in zip(region, source_shape, factors, strict=True)
    )


def _write_multiscale_prefix_block(
    block: np.ndarray,
    arrays: Sequence[zarr.Array[Any]],
    region: tuple[slice, ...],
    method: DownsampleMethod,
    factors: DownsampleFactors,
) -> None:
    """Write one source block to level 0 and aligned in-memory pyramid levels."""
    current_block = block
    current_region = region
    for level, array in enumerate(arrays):
        array[current_region] = current_block
        if level < len(arrays) - 1:
            current_block = _downsample_block(current_block, method, factors)
            current_region = _downsample_region(current_region, factors)


def _write_downsampled_zarr_region(
    source_path: Path,
    destination_path: Path,
    source_shape: ChunkShape,
    destination_region: tuple[slice, ...],
    method: DownsampleMethod,
    factors: DownsampleFactors,
    _dependency: Any,
) -> None:
    """Read a source Zarr region, downsample it, and write one destination region."""
    source = zarr.open_array(source_path, mode="r")
    destination = zarr.open_array(destination_path, mode="r+")
    source_region = _upsampled_source_region(destination_region, source_shape, factors)
    source_region_shape = tuple(
        cast(int, item.stop) - cast(int, item.start) for item in source_region
    )
    output = np.empty(
        _downsampled_shape(source_region_shape, factors), dtype=destination.dtype
    )
    # Read the prod(factors) times larger source region in pieces to bound memory.
    for tile in _source_read_tiles(source, source_region, factors):
        tile_origin = tuple(
            slice(
                cast(int, item.start) - cast(int, region_item.start),
                cast(int, item.stop) - cast(int, region_item.start),
            )
            for item, region_item in zip(tile, source_region, strict=True)
        )
        output[_downsample_region(tile_origin, factors)] = _downsample_block(
            np.asarray(source[tile]), method, factors
        )
    destination[destination_region] = output


def _source_read_tiles(
    source: zarr.Array[Any],
    region: tuple[slice, ...],
    factors: DownsampleFactors,
) -> list[tuple[slice, ...]]:
    """Split a source region into pieces to read and downsample separately.

    Sharded sources are read one shard at a time: Zarr reads a whole shard in one
    request, but fetches a partial shard chunk by chunk, which is much slower.
    Memory is bounded by the shard size, which the destination region needs
    anyway. Other sources are read in slabs of whole chunk rows along axis 0.
    Every piece starts at a multiple of its axis factor, so each downsamples
    independently.
    """
    shards = source.shards
    if shards is not None and all(
        size % factor == 0 for size, factor in zip(shards, factors, strict=True)
    ):
        return list(
            itertools.product(
                *(
                    _axis_tiles(item, size)
                    for item, size in zip(region, shards, strict=True)
                )
            )
        )

    region_shape = tuple(
        cast(int, item.stop) - cast(int, item.start) for item in region
    )
    chunks = source.chunks
    alignment = chunks[0] if prod(chunks) <= _DOWNSAMPLE_READ_ELEMENTS else 1
    rows = factors[0] * _downsample_slab_rows(
        region_shape, _DOWNSAMPLE_READ_ELEMENTS, factors[0], alignment
    )
    first_row, last_row = cast(int, region[0].start), cast(int, region[0].stop)
    return [
        (slice(row, min(row + rows, last_row)), *region[1:])
        for row in range(first_row, last_row, rows)
    ]


def _axis_tiles(axis_region: slice, size: int) -> list[slice]:
    """Split one axis of a region at multiples of ``size``."""
    start, stop = cast(int, axis_region.start), cast(int, axis_region.stop)
    edges = [start, *range((start // size + 1) * size, stop, size), stop]
    return [slice(low, high) for low, high in zip(edges[:-1], edges[1:], strict=True)]


def _direct_multiscale_prefix_level_count(
    level_shapes: Sequence[ChunkShape],
    level_layouts: Sequence[tuple[ChunkShape, ChunkShape | None]],
    source_chunks: tuple[tuple[int, ...], ...],
    factors: DownsampleFactors,
) -> int:
    count = 1
    current_chunks = source_chunks
    while count < len(level_shapes):
        if not _chunk_grid_preserves_downsample_alignment(current_chunks, factors):
            break

        next_chunks = _downsampled_chunks(current_chunks, factors)
        storage_unit = level_layouts[count][0]
        if not _chunk_grid_aligns_with_storage(
            level_shapes[count],
            next_chunks,
            storage_unit,
        ):
            break

        count += 1
        current_chunks = next_chunks
    return count


def _build_direct_ome_zarr_write(
    data_array: da.Array,
    zarr_path: Path,
    zarr_arrays: Sequence[zarr.Array[Any]],
    level_shapes: Sequence[ChunkShape],
    level_layouts: Sequence[tuple[ChunkShape, ChunkShape | None]],
    downsample_method: DownsampleMethod,
    factors: DownsampleFactors,
) -> Delayed:
    """Build explicit delayed tasks for OME-Zarr level writes."""
    write_token = tokenize(str(zarr_path))
    prefix_level_count = _direct_multiscale_prefix_level_count(
        level_shapes,
        level_layouts,
        data_array.chunks,
        factors,
    )

    delayed_blocks = data_array.to_delayed().ravel()  # type: ignore[no-untyped-call]
    block_regions = slices_from_chunks(data_array.chunks)  # type: ignore[no-untyped-call]
    prefix_arrays = zarr_arrays[:prefix_level_count]
    prefix_tasks = [
        cast(
            Delayed,
            delayed(_write_multiscale_prefix_block)(
                block, prefix_arrays, region, downsample_method, factors
            ),
        )
        for block, region in zip(delayed_blocks, block_regions, strict=True)
    ]
    barrier = _combine_delayed(
        prefix_tasks,
        dask_key_name=f"complete-ome-zarr-prefix-writes-{write_token}",
    )
    for level in range(prefix_level_count, len(level_shapes)):
        destination_chunks = normalize_chunks(  # type: ignore[no-untyped-call]
            level_layouts[level][0], level_shapes[level]
        )
        destination_regions = slices_from_chunks(destination_chunks)  # type: ignore[no-untyped-call]
        level_tasks = [
            cast(
                Delayed,
                delayed(_write_downsampled_zarr_region)(
                    zarr_path / str(level - 1),
                    zarr_path / str(level),
                    level_shapes[level - 1],
                    destination_region,
                    downsample_method,
                    factors,
                    barrier,
                ),
            )
            for destination_region in destination_regions
        ]
        barrier = _combine_delayed(
            level_tasks,
            dask_key_name=f"complete-ome-zarr-level-{level}-writes-{write_token}",
        )

    return barrier
