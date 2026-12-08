"""Write middle-plane JPEG thumbnails under the Zarr thumbnails convention."""

from io import BytesIO
from typing import Any

import dask.array as da
import numpy as np
import zarr
from dask.delayed import Delayed, delayed
from PIL import Image
from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync

from anu_ctlab_io._dataset import Dataset

# Thumbnails are registered under both v1 and v2 of the convention. Entries carry
# both v1's ``path`` and v2's ``uri``, so readers of either version can use them.
_THUMBNAILS_CONVENTIONS = [
    {
        "schema_url": f"https://raw.githubusercontent.com/zarr-conventions/thumbnails/refs/tags/{version}/schema.json",
        "spec_url": f"https://github.com/zarr-conventions/thumbnails/blob/{version}/README.md",
        "uuid": uuid,
        "name": "thumbnails",
        "description": "Metadata for thumbnails representing Zarr data",
    }
    for version, uuid in (
        ("v1", "49326c01-1180-4743-b15f-f7157038a6ab"),
        ("v2", "38a1d2ca-5f40-4ee2-b4d5-5e87bfeb7549"),
    )
]

_PLANES = (("xy", "z", ("y", "x")), ("xz", "y", ("z", "x")), ("yz", "x", ("z", "y")))

type _PlaneMetadata = tuple[str, str, int, tuple[str, str]]


def _has_xyz_planes(data_array: da.Array, dataset: Dataset) -> bool:
    names = dataset.dimension_names[: data_array.ndim]
    return data_array.ndim == 3 and sorted(names) == ["x", "y", "z"]


def _write_thumbnails_task(
    node: zarr.Array[Any] | zarr.Group,
    data_array: da.Array,
    dataset: Dataset,
    *,
    include_full: bool,
) -> Delayed:
    dimension_names = dataset.dimension_names[: data_array.ndim]
    plane_arrays: list[da.Array] = []
    plane_metadata: list[_PlaneMetadata] = []
    for plane_name, slice_axis, plane_axes in _PLANES:
        slice_axis_index = dimension_names.index(slice_axis)
        slice_index = data_array.shape[slice_axis_index] // 2
        remaining_axes = [n for n in dimension_names if n != slice_axis]
        plane = da.take(data_array, slice_index, axis=slice_axis_index)
        plane_arrays.append(
            plane.transpose([remaining_axes.index(a) for a in plane_axes])
        )
        plane_metadata.append((plane_name, slice_axis, slice_index, plane_axes))

    task: Delayed = delayed(_write_thumbnail_planes)(
        node, dataset.mask_value, include_full, plane_metadata, *plane_arrays
    )
    return task


def _write_thumbnail_planes(
    node: zarr.Array[Any] | zarr.Group,
    mask_value: Any,
    include_full: bool,
    plane_metadata: list[_PlaneMetadata],
    *planes: np.ndarray[Any, Any],
) -> None:
    valid_masks = []
    for plane in planes:
        valid = np.isfinite(plane)
        if mask_value is not None:
            valid &= plane != mask_value
        valid_masks.append(valid)

    # One intensity window across all planes, so the three thumbnails compare.
    valid_values = np.concatenate(
        [p[v] for p, v in zip(planes, valid_masks, strict=True)]
    )
    lower, upper = (
        np.percentile(valid_values, (1.0, 99.0)) if valid_values.size else (0.0, 0.0)
    )

    entries: list[dict[str, Any]] = []
    for plane, valid, (plane_name, slice_axis, slice_index, plane_axes) in zip(
        planes, valid_masks, plane_metadata, strict=True
    ):
        full_image = Image.fromarray(_to_grayscale(plane, valid, lower, upper))
        thumbnail = full_image.copy()
        thumbnail.thumbnail((512, 512))
        images = [(thumbnail, thumbnail.size == full_image.size)]
        if include_full and not images[0][1]:
            images.append((full_image, True))

        for image, full_resolution in images:
            image_path = (
                f"thumbnails/middle_{plane_name}_{image.width}x{image.height}.jpg"
            )
            _write_image(node, image_path, image)
            entries.append(
                {
                    "width": image.width,
                    "height": image.height,
                    "media_type": "image/jpeg",
                    "path": image_path,
                    "uri": image_path,
                    "description": f"Middle {plane_name.upper()} slice"
                    + ("" if full_resolution else " (downsampled)"),
                    "attributes": {
                        "plane": plane_name.upper(),
                        "slice_axis": slice_axis,
                        "slice_index": slice_index,
                        "plane_axes": list(plane_axes),
                        "lower_percentile": 1.0,
                        "upper_percentile": 99.0,
                        "lower_value": float(lower),
                        "upper_value": float(upper),
                        "full_resolution": full_resolution,
                    },
                }
            )

    conventions = list(node.attrs.get("zarr_conventions", []))  # type: ignore[arg-type]
    registered = {convention.get("uuid") for convention in conventions}  # type: ignore[union-attr]
    conventions.extend(
        c for c in _THUMBNAILS_CONVENTIONS if c["uuid"] not in registered
    )
    node.attrs.update({"zarr_conventions": conventions, "thumbnails": entries})


def _to_grayscale(
    plane: np.ndarray[Any, Any],
    valid: np.ndarray[Any, np.dtype[np.bool_]],
    lower: float,
    upper: float,
) -> np.ndarray[Any, np.dtype[np.uint8]]:
    grayscale = np.zeros(plane.shape, dtype=np.uint8)
    if upper > lower:
        scaled = np.clip(
            (plane[valid].astype(np.float64) - lower) / (upper - lower), 0, 1
        )
        grayscale[valid] = np.rint(scaled * 255).astype(np.uint8)
    return grayscale


def _write_image(
    node: zarr.Array[Any] | zarr.Group, path: str, image: Image.Image
) -> None:
    output = BytesIO()
    image.save(output, format="JPEG", quality=85)
    # shortcut: zarr 3.1 has no public API to write a non-Zarr key, so this uses
    # zarr.core internals; switch when zarr exposes one.
    buffer = default_buffer_prototype().buffer.from_bytes(output.getvalue())
    key = f"{node.store_path.path}/{path}" if node.store_path.path else path
    sync(node.store.set(key, buffer))
