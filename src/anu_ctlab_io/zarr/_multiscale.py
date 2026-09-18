"""Build and write OME-Zarr multiscale pyramids."""

import itertools
from collections.abc import Sequence
from math import prod
from pathlib import Path
from typing import Any, Literal, cast

import dask.array as da
import numpy as np
import zarr
from dask.base import tokenize
from dask.delayed import Delayed, delayed

from anu_ctlab_io.zarr._layout import ChunkShape

type DownsampleMethod = Literal["strided", "mean", "mode"]

# Source elements downsampled at once, bounding temporary memory for large blocks.
_DOWNSAMPLE_SLAB_ELEMENTS = 2**24
# Maximum source elements read from an unsharded Zarr array at once when
# downsampling a stored level.
_DOWNSAMPLE_READ_ELEMENTS = 2**28


def _can_downsample_shape_by_two(shape: ChunkShape) -> bool:
    return all(axis_size >= 2 for axis_size in shape)


def _chunk_grid_preserves_downsample_alignment(
    chunks: tuple[tuple[int, ...], ...],
) -> bool:
    """Return whether each chunk starts on a global 2x downsampling boundary."""
    for axis_chunks in chunks:
        if not axis_chunks:
            return False
        if any(int(chunk) <= 0 for chunk in axis_chunks):
            return False
        if any(int(chunk) % 2 for chunk in axis_chunks[:-1]):
            return False
    return True


def _downsampled_chunks(
    chunks: tuple[tuple[int, ...], ...],
) -> tuple[tuple[int, ...], ...]:
    return tuple(
        tuple((int(chunk) + 1) // 2 for chunk in axis_chunks) for axis_chunks in chunks
    )


def _downsampled_shape(shape: ChunkShape) -> ChunkShape:
    return tuple((axis_size + 1) // 2 for axis_size in shape)


def _safe_downsample_rechunk_shape(
    shape: ChunkShape,
    preferred_chunks: ChunkShape,
) -> ChunkShape:
    return tuple(
        axis_size
        if preferred_chunk >= axis_size
        else max(2, preferred_chunk - preferred_chunk % 2)
        for axis_size, preferred_chunk in zip(shape, preferred_chunks, strict=True)
    )


def _array_fits_in_store_unit(
    shape: ChunkShape,
    store_unit_elements: int,
) -> bool:
    return prod(shape) <= store_unit_elements


def _disable_single_subchunk_sharding(
    chunks: ChunkShape,
    subchunks: ChunkShape | None,
) -> tuple[ChunkShape, ChunkShape | None]:
    if subchunks == chunks:
        return chunks, None
    return chunks, subchunks


def _cast_mean_downsampled_block(block: np.ndarray, dtype: np.dtype[Any]) -> np.ndarray:
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return cast(
            np.ndarray, np.clip(np.rint(block), info.min, info.max).astype(dtype)
        )
    return block.astype(dtype)


def _downsample_block_by_two(
    block: np.ndarray,
    method: DownsampleMethod,
) -> np.ndarray:
    if method == "strided":
        return block[(slice(None, None, 2),) * block.ndim]

    output = np.empty(_downsampled_block_shape(block), dtype=block.dtype)
    rows = _downsample_slab_rows(block.shape, _DOWNSAMPLE_SLAB_ELEMENTS)
    for start in range(0, output.shape[0], rows):
        stop = min(start + rows, output.shape[0])
        output[start:stop] = _downsample_slab_by_two(
            block[2 * start : 2 * stop], method
        )
    return output


def _downsample_slab_by_two(
    block: np.ndarray,
    method: Literal["mean", "mode"],
) -> np.ndarray:
    if method == "mode":
        return _downsample_block_mode(block)

    downsampled = _downsample_block_mean(block)
    return _cast_mean_downsampled_block(downsampled, np.dtype(block.dtype))


def _downsample_slab_rows(
    source_shape: ChunkShape,
    slab_elements: int,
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
    return max(1, source_rows // 2)


def _downsample_array_by_two(
    data_array: da.Array,
    method: DownsampleMethod,
) -> da.Array:
    return cast(
        da.Array,
        da.map_blocks(  # type: ignore[no-untyped-call]
            _downsample_block_by_two,
            data_array,
            method,
            dtype=data_array.dtype,
            chunks=_downsampled_chunks(data_array.chunks),
        ),
    )


def _downsampled_block_shape(block: np.ndarray) -> ChunkShape:
    return tuple((axis_size + 1) // 2 for axis_size in block.shape)


def _downsample_offset_parts(
    block: np.ndarray,
) -> list[tuple[np.ndarray, tuple[slice, ...]]]:
    parts = []
    for offsets in np.ndindex((2,) * block.ndim):
        part_index = tuple(slice(int(offset), None, 2) for offset in offsets)
        part = block[part_index]
        parts.append((part, tuple(slice(0, axis_size) for axis_size in part.shape)))
    return parts


def _downsample_block_mean(block: np.ndarray) -> np.ndarray:
    output_shape = _downsampled_block_shape(block)
    total = np.zeros(output_shape, dtype=np.float64)
    count = np.zeros(output_shape, dtype=np.uint8)
    for part, part_slice in _downsample_offset_parts(block):
        total[part_slice] += part
        count[part_slice] += 1
    return cast(np.ndarray, total / count)


def _downsample_block_mode(block: np.ndarray) -> np.ndarray:
    output_shape = _downsampled_block_shape(block)
    parts = _downsample_offset_parts(block)
    values = np.empty((len(parts), *output_shape), dtype=block.dtype)
    valid = np.zeros((len(parts), *output_shape), dtype=bool)
    for index, (part, part_slice) in enumerate(parts):
        destination: tuple[int | slice, ...] = (index, *part_slice)
        values[destination] = part
        valid[destination] = True

    # Keep a running best (highest count, then smallest value) over the 2**ndim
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


def _chunk_offsets(chunks: tuple[tuple[int, ...], ...]) -> tuple[tuple[int, ...], ...]:
    offsets: list[tuple[int, ...]] = []
    for axis_chunks in chunks:
        axis_offsets = [0]
        for chunk in axis_chunks[:-1]:
            axis_offsets.append(axis_offsets[-1] + int(chunk))
        offsets.append(tuple(axis_offsets))
    return tuple(offsets)


def _chunk_region(
    chunks: tuple[tuple[int, ...], ...],
    offsets: tuple[tuple[int, ...], ...],
    index: tuple[int, ...],
) -> tuple[slice, ...]:
    return tuple(
        slice(
            axis_offsets[axis_index],
            axis_offsets[axis_index] + axis_chunks[axis_index],
        )
        for axis_chunks, axis_offsets, axis_index in zip(
            chunks, offsets, index, strict=True
        )
    )


def _regular_chunks_for_shape(
    shape: ChunkShape,
    chunk_shape: ChunkShape,
) -> tuple[tuple[int, ...], ...]:
    axis_chunks: list[tuple[int, ...]] = []
    for axis_size, chunk_size in zip(shape, chunk_shape, strict=True):
        chunks = [chunk_size] * (axis_size // chunk_size)
        remainder = axis_size % chunk_size
        if remainder:
            chunks.append(remainder)
        axis_chunks.append(tuple(chunks) or (0,))
    return tuple(axis_chunks)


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


def _downsample_region_by_two(region: tuple[slice, ...]) -> tuple[slice, ...]:
    return tuple(
        slice(cast(int, item.start) // 2, (cast(int, item.stop) + 1) // 2)
        for item in region
    )


def _upsampled_source_region(
    region: tuple[slice, ...],
    source_shape: ChunkShape,
) -> tuple[slice, ...]:
    return tuple(
        slice(cast(int, item.start) * 2, min(cast(int, item.stop) * 2, axis_size))
        for item, axis_size in zip(region, source_shape, strict=True)
    )


def _write_multiscale_prefix_block(
    block: np.ndarray,
    arrays: Sequence[zarr.Array[Any]],
    region: tuple[slice, ...],
    method: DownsampleMethod,
) -> None:
    """Write one source block to level 0 and aligned in-memory pyramid levels."""
    current_block = block
    current_region = region
    for level, array in enumerate(arrays):
        array[current_region] = current_block
        if level < len(arrays) - 1:
            current_block = _downsample_block_by_two(current_block, method)
            current_region = _downsample_region_by_two(current_region)


def _write_downsampled_zarr_region(
    source_path: Path,
    destination_path: Path,
    source_shape: ChunkShape,
    destination_region: tuple[slice, ...],
    method: DownsampleMethod,
    _dependency: Any,
) -> None:
    """Read a source Zarr region, downsample it, and write one destination region."""
    source = zarr.open_array(source_path, mode="r")
    destination = zarr.open_array(destination_path, mode="r+")
    source_region = _upsampled_source_region(destination_region, source_shape)
    source_region_shape = tuple(
        cast(int, item.stop) - cast(int, item.start) for item in source_region
    )
    output = np.empty(_downsampled_shape(source_region_shape), dtype=destination.dtype)
    # Read the 2**ndim times larger source region in pieces to bound memory.
    for tile in _source_read_tiles(source, source_region):
        output_tile = tuple(
            slice(
                (cast(int, item.start) - cast(int, region_item.start)) // 2,
                (cast(int, item.stop) - cast(int, region_item.start) + 1) // 2,
            )
            for item, region_item in zip(tile, source_region, strict=True)
        )
        output[output_tile] = _downsample_block_by_two(np.asarray(source[tile]), method)
    destination[destination_region] = output


def _source_read_tiles(
    source: zarr.Array[Any],
    region: tuple[slice, ...],
) -> list[tuple[slice, ...]]:
    """Split a source region into pieces to read and downsample separately.

    Sharded sources are read one shard at a time: Zarr reads a whole shard in one
    request, but fetches a partial shard chunk by chunk, which is much slower.
    Memory is bounded by the shard size, which the destination region needs
    anyway. Other sources are read in slabs of whole chunk rows along axis 0.
    Every piece starts at an even offset, so each downsamples independently.
    """
    shards = source.shards
    if shards is not None and all(size % 2 == 0 for size in shards):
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
    rows = 2 * _downsample_slab_rows(region_shape, _DOWNSAMPLE_READ_ELEMENTS, alignment)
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
) -> int:
    count = 1
    current_chunks = source_chunks
    while count < len(level_shapes):
        if not _chunk_grid_preserves_downsample_alignment(current_chunks):
            break

        next_chunks = _downsampled_chunks(current_chunks)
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
) -> Delayed:
    """Build explicit delayed tasks for OME-Zarr level writes."""
    write_token = tokenize(str(zarr_path))
    prefix_level_count = _direct_multiscale_prefix_level_count(
        level_shapes,
        level_layouts,
        data_array.chunks,
    )

    block_offsets = _chunk_offsets(data_array.chunks)
    delayed_blocks = data_array.to_delayed()  # type: ignore[no-untyped-call]
    prefix_arrays = zarr_arrays[:prefix_level_count]
    prefix_tasks: list[Delayed] = []
    for index in np.ndindex(delayed_blocks.shape):
        region = _chunk_region(data_array.chunks, block_offsets, index)
        prefix_tasks.append(
            cast(
                Delayed,
                delayed(_write_multiscale_prefix_block)(
                    delayed_blocks[index],
                    prefix_arrays,
                    region,
                    downsample_method,
                ),
            )
        )

    barrier = _combine_delayed(
        prefix_tasks,
        dask_key_name=f"complete-ome-zarr-prefix-writes-{write_token}",
    )
    for level in range(prefix_level_count, len(level_shapes)):
        destination_path = zarr_path / str(level)
        source_path = zarr_path / str(level - 1)
        source_shape = level_shapes[level - 1]
        storage_unit = level_layouts[level][0]
        destination_chunks = _regular_chunks_for_shape(
            level_shapes[level],
            storage_unit,
        )
        destination_offsets = _chunk_offsets(destination_chunks)
        level_tasks: list[Delayed] = []
        for index in np.ndindex(tuple(len(axis) for axis in destination_chunks)):
            destination_region = _chunk_region(
                destination_chunks,
                destination_offsets,
                index,
            )
            level_tasks.append(
                cast(
                    Delayed,
                    delayed(_write_downsampled_zarr_region)(
                        source_path,
                        destination_path,
                        source_shape,
                        destination_region,
                        downsample_method,
                        barrier,
                    ),
                )
            )
        barrier = _combine_delayed(
            level_tasks,
            dask_key_name=f"complete-ome-zarr-level-{level}-writes-{write_token}",
        )

    return barrier
