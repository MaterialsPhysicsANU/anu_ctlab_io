"""Write plain Zarr arrays."""

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import dask.array as da
import numpy as np
import zarr
from dask.delayed import Delayed

from anu_ctlab_io.zarr._layout import ChunkShape, _chunk_key_encoding

logger = logging.getLogger(__name__)


def _create_array(
    path: Path,
    *,
    name: str | None = None,
    shape: ChunkShape,
    dtype: np.dtype[Any],
    dimension_names: Sequence[str],
    chunks: ChunkShape,
    subchunks: ChunkShape | None,
    create_array_kwargs: dict[str, Any],
    dimension_separator_threshold: int | None,
) -> zarr.Array[Any]:
    """Create a Zarr array; with ``subchunks``, ``chunks`` are shards of subchunks."""
    if dimension_separator_threshold is not None:
        create_array_kwargs = {
            **create_array_kwargs,
            "chunk_key_encoding": _chunk_key_encoding(
                shape, chunks, dimension_separator_threshold
            ),
        }
    array = zarr.create_array(
        path,
        name=name,
        shape=shape,
        chunks=subchunks or chunks,
        shards=chunks if subchunks is not None else None,
        dtype=dtype,
        dimension_names=list(dimension_names),
        overwrite=True,
        **create_array_kwargs,
    )
    logger.debug(
        "Created Zarr array: path=%s, name=%s, shape=%s, dtype=%s, chunks=%s, "
        "shards=%s, dimension_names=%s, create_array_kwargs=%s",
        path,
        name,
        array.shape,
        array.dtype,
        array.chunks,
        array.shards,
        dimension_names,
        create_array_kwargs,
    )
    return array


def _write_zarr_array(
    data_array: da.Array,
    path: Path,
    *,
    dimension_names: Sequence[str],
    chunks: ChunkShape,
    subchunks: ChunkShape | None,
    create_array_kwargs: dict[str, Any],
    dimension_separator_threshold: int | None,
    mango_attrs: dict[str, Any] | None,
    rechunk_before_store: bool,
    compute: bool = True,
) -> Delayed | None:
    """Write data as a simple Zarr V3 array with mango metadata."""
    array = _create_array(
        path,
        shape=data_array.shape,
        dtype=data_array.dtype,
        dimension_names=dimension_names,
        chunks=chunks,
        subchunks=subchunks,
        create_array_kwargs=create_array_kwargs,
        dimension_separator_threshold=dimension_separator_threshold,
    )
    if mango_attrs:
        array.attrs["mango"] = mango_attrs

    if rechunk_before_store:
        write_shape = array.shards or array.chunks
        logger.debug(
            "Rechunking input for Zarr write: source_chunks=%s, write_shape=%s",
            data_array.chunks,
            write_shape,
        )
        data_array = data_array.rechunk(write_shape)  # type: ignore[no-untyped-call]

    result: Delayed | None = da.store(data_array, array, lock=False, compute=compute)  # type: ignore[arg-type]
    return result
