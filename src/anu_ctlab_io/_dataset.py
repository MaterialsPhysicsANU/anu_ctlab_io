import shutil
import tempfile
import warnings
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any, cast

import dask.array as da
import numpy as np
from dask.delayed import Delayed, delayed

from anu_ctlab_io._datatype import DataType, StorageDType
from anu_ctlab_io._format import read, write
from anu_ctlab_io._parse_history import History, HistoryValue
from anu_ctlab_io._voxel_properties import VoxelUnit

_HISTORY_MUTATION_DEPRECATED = (
    "Changing a Dataset's history in place is deprecated; use Dataset.from_modified with "
    "history_entry and history_key instead."
)
_OVERWRITE_ORIGINAL_DEPRECATED = (
    "Writing a Dataset to the path it was read from without overwrite_original=True is "
    "deprecated, and will raise an error in 2.0.0."
)


# Mango attributes that a Dataset holds elsewhere, or that the writers compute from the data.
_NOT_ATTRIBUTES = frozenset(
    {
        "basename",
        "metadata_version_major",
        "metadata_version_minor",
        "dataset_id",
        "voxel_size_xyz",
        "voxel_unit",
        "data_description",
        "zdim_total",
        "zdim_range",
        "number_of_files",
        "total_grid_size_xyz",
    }
)


def _mango_attributes(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """Select the mango attributes that belong in :any:`Dataset.attributes`."""
    return {
        k: v
        for k, v in attrs.items()
        if k not in _NOT_ATTRIBUTES and not k.startswith("history")
    }


class Dataset:
    """A :any:`Dataset`, containing the data and metadata read from one of the ANU CTLab file formats.

    :any:`Dataset`\\ s are the primary interface to the :py:mod:`anu_ctlab_io` package, and should generally be
    constructed by users via the :any:`Dataset.from_path` classmethod. Note that the relevant extra (:any:`netcdf` or :any:`zarr`)
    must be installed.

    The initializer of this class should only be used when manually constructing a :any:`Dataset`, which is not
    the primary usage of this library.
    """

    _data: da.Array
    _datatype: DataType | None
    _voxel_unit: VoxelUnit
    _voxel_size: tuple[np.float32, np.float32, np.float32]
    _history: History
    _affine: np.ndarray | None
    _attributes: dict[str, Any]
    _source_path: Path | None = None

    def __init__(
        self,
        data: da.Array,
        *,
        dimension_names: tuple[str, ...],
        voxel_unit: VoxelUnit,
        voxel_size: tuple[np.float32, np.float32, np.float32],
        datatype: DataType | None = None,
        history: History | None = None,
        dataset_id: str | None = None,
        affine: np.ndarray | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> None:
        """
        Manually constructs a :any:`Dataset`.

        :param data: The data contained in the :any:`Dataset`.
        :param dimension_names: The names of the dimensions of the :any:`Dataset`.
        :param voxel_unit: The unit the `voxel_size` is in terms of.
        :param voxel_size: The size of each voxel in the :any:`Dataset`.
        :param datatype: The Mango datatype of the data, see :any:`Dataset.datatype`.
        :param history: The history of the :any:`Dataset`.
        :param dataset_id: The dataset identifier from the source file.
        :param affine: An optional coordinate transform, see :any:`Dataset.affine`.
        :param attributes: Other mango metadata, see :any:`Dataset.attributes`.
        :raises ValueError: If ``affine`` is not a square homogeneous matrix matching the number of dimensions.
        """
        if history is None:
            history = {}

        if affine is not None:
            affine = np.array(affine, dtype=np.float64)
            # Datasets derived with from_modified share this array.
            affine.setflags(write=False)
            expected = (len(dimension_names) + 1, len(dimension_names) + 1)
            if affine.shape != expected:
                raise ValueError(
                    f"affine must be a homogeneous matrix of shape {expected} for "
                    f"{len(dimension_names)} dimensions, got {affine.shape}"
                )

        self._data = data
        self._dimension_names = dimension_names
        self._datatype = datatype
        self._voxel_unit = voxel_unit
        self._voxel_size = voxel_size
        self._history = history
        self._dataset_id = dataset_id
        self._affine = affine
        self._attributes = dict(attributes or {})

    @classmethod
    def from_path(
        cls,
        path: Path | str,
        *,
        filetype: str = "auto",
        parse_history: bool = True,
        **kwargs: Any,
    ) -> "Dataset":
        """Creates a :any:`Dataset` from the data at the given ``path``.

        The data at ``path`` must be in one of the ANU mass data storage formats, and the optional extras required for the specific
        file format must be installed.

        :param path: The ``path`` to read data from.
        :rtype: :any:`Dataset`
        """
        dataset = read(Path(path), filetype, parse_history=parse_history, **kwargs)
        dataset._source_path = Path(path).resolve()
        return dataset

    def to_path(
        self,
        path: Path | str,
        *,
        filetype: str = "auto",
        dataset_id: str | None = "auto",
        compute: bool = True,
        overwrite_original: bool = False,
        **kwargs: Any,
    ) -> Delayed | None:
        """Writes the :any:`Dataset` to the given ``path``.

        The data will be written in one of the ANU mass data storage formats, and the optional extras required for the specific
        file format must be installed.

        :param path: The ``path`` to write data to.
        :param filetype: The format to write ("NetCDF", "zarr", or "auto"). If "auto", format is inferred from path extension.
            When inferring, NetCDF is assumed for paths ending in ``.nc`` or ``_nc``, and Zarr for paths ending in ``.zarr``.
            If datatype is present in filename (e.g., "tomo_output"), NetCDF is assumed.
        :param dataset_id: Dataset identifier to write to file metadata. Options:
            - "auto" (default): Use self.dataset_id if available, otherwise generate new
            - str: Use this exact value
            - None: Generate new (legacy behavior)
        :param compute: If ``True`` (default), compute immediately. If ``False``, return
            a :any:`dask.delayed.Delayed` for deferred execution.
        :param overwrite_original: Allow ``path`` to be the path this :any:`Dataset` was read from.
            Without it, such a write is deprecated, and will be an error in 2.0.0.
            Other :any:`Dataset`\\ s in this process that were read from ``path`` keep the old data.
            With xarray 2026.12 or later, a new read of a NetCDF ``path`` while one of them is alive
            also returns the old data, as xarray shares one open file handle per filename.
        :param kwargs: Additional keyword arguments passed to the format-specific writer.
        """
        path = Path(path)
        kwargs.update(
            dataset_id=self._dataset_id if dataset_id == "auto" else dataset_id,
            compute=compute,
        )
        # shortcut: this misses an output that has another name but still overlaps the source
        # (e.g. a split write to x.nc lands in a source x_nc); compare the writer's outputs if that bites.
        if path.resolve() != self._source_path:
            return write(self, path, filetype, **kwargs)
        if not overwrite_original:
            warnings.warn(
                _OVERWRITE_ORIGINAL_DEPRECATED, DeprecationWarning, stacklevel=2
            )

        # The writers clear their output before the lazy data reads it, so write beside the source first.
        staging = Path(tempfile.mkdtemp(prefix=f".{path.name}.", dir=path.parent))
        try:
            written = write(self, staging / path.name, filetype, **kwargs)
        except BaseException:
            shutil.rmtree(staging)
            raise
        if written is None:
            _move_into_place(staging, path.parent)
            return None
        return cast(Delayed, delayed(_move_into_place)(staging, path.parent, written))

    @property
    def voxel_size(self) -> tuple[np.float32, np.float32, np.float32]:
        """The voxel size of the data in the dataset's native unit."""
        return self._voxel_size

    def voxel_size_with_unit(
        self, voxel_unit: VoxelUnit
    ) -> tuple[np.float32, np.float32, np.float32]:
        """Get the voxel size of the data converted to a target unit.

        :param voxel_unit: The unit to convert the voxel size to.
        :return: The voxel size as a tuple of three float32 values.
        :raises ValueError: If unit conversion is requested but the source or target unit is VOXEL.
        """
        if voxel_unit == self._voxel_unit:
            return self._voxel_size

        conversion_factor = self._voxel_unit._conversion_factor(voxel_unit)
        return (
            np.float32(self._voxel_size[0] * conversion_factor),
            np.float32(self._voxel_size[1] * conversion_factor),
            np.float32(self._voxel_size[2] * conversion_factor),
        )

    @property
    def voxel_unit(self) -> VoxelUnit:
        """The unit the data's voxel size is in."""
        return self._voxel_unit

    @property
    def dimension_names(self) -> tuple[str, ...]:
        """The names of the data's dimensions. Usually ``("z", "y", "x")``."""
        return self._dimension_names

    @property
    def affine(self) -> np.ndarray | None:
        """An additional coordinate transform applied after the voxel scaling, or ``None``.

        This is everything in the array-index to physical-coordinate mapping *other than*
        :any:`Dataset.voxel_size`, so that the full mapping is::

            physical = affine @ (voxel_size * index)

        It is a homogeneous ``(ndim + 1, ndim + 1)`` matrix of ``float64``, with axes in the same
        order as :any:`Dataset.dimension_names` (usually ``z, y, x``).

        Defining it this way keeps a single field lossless. A registration transform is the usual
        occupant, but an OME-Zarr 0.6 dataset may also place a translation alongside the scale,
        and since this library has no separate coordinate-origin concept that translation is
        folded in here rather than being dropped.

        Only the OME-Zarr 0.6 format can store this. Writing a :any:`Dataset` that has one to any
        other format discards it, with a :any:`TransformNotRepresentableWarning`.
        """
        return self._affine

    @property
    def attributes(self) -> dict[str, Any]:
        """The mango metadata that has no dedicated property, keyed by its NetCDF attribute name.

        For example, ``intensity_f2i_offset_scale`` is the offset and scale that convert the
        reconstructed float attenuation to the stored integer grey values. Writers copy these
        attributes to the output, so they survive a conversion between formats. Writers compute
        the metadata that describes the data layout, so it is not here.
        """
        return self._attributes

    @property
    def history(self) -> History:
        """The history metadata associated with the :any:`Dataset`."""
        return self._history

    @property
    def datatype(self) -> DataType | None:
        """The Mango datatype of the data (e.g. ``tomo``), or ``None`` if the source did not record one."""
        return self._datatype

    @property
    def mask_value(self) -> StorageDType | None:
        """The mask value being used by the data."""
        return None if self._datatype is None else self._datatype.mask_value

    @property
    def data(self) -> da.Array:
        """The data contained within the :any:`Dataset`.

        This is a `Dask Array <https://docs.dask.org/en/stable/array.html>`_."""
        return self._data

    @property
    def dataset_id(self) -> str | None:
        """The dataset identifier from the source file, if available."""
        return self._dataset_id

    @property
    def mask(self) -> da.Array:
        """The masked areas of the :any:`Dataset`, as a boolean array.

        This has the same dimensions as the data, and will be all-zero if no mask value exists."""
        return cast(
            da.Array,
            da.zeros_like(self._data, dtype=bool)  # type: ignore [no-untyped-call]
            if self._datatype is None
            else self._data == self._datatype.mask_value,
        )

    @property
    def masked_data(self) -> da.Array:
        """The data contained within the :any:`Dataset`, as a masked array.

        This has better performance than manually creating a masked_array using `mask` in the case
        that the loaded datatype has no mask (i.e., OME-Zarr data), as it creates a masked array
        with `nomask` in these situations."""
        return cast(
            da.Array,
            da.ma.masked_array(self._data, mask=self.mask)
            if self._datatype is not None
            else da.ma.masked_array(self._data),
        )

    def add_to_history(self, key: str, value: HistoryValue) -> None:
        """Add an entry to the dataset's history metadata, in place.

        .. deprecated:: 1.3.0
            Use :any:`Dataset.from_modified` with ``history_entry`` and ``history_key``, which
            leaves this dataset unchanged.
        """
        warnings.warn(_HISTORY_MUTATION_DEPRECATED, DeprecationWarning, stacklevel=2)
        self._history[key] = value

    def update_history(self, entries: dict[str, HistoryValue]) -> None:
        """Add several entries to the dataset's history metadata, in place.

        .. deprecated:: 1.3.0
            Use :any:`Dataset.from_modified` with ``history_entry`` and ``history_key``, which
            leaves this dataset unchanged.
        """
        warnings.warn(_HISTORY_MUTATION_DEPRECATED, DeprecationWarning, stacklevel=2)
        self._history.update(entries)

    @classmethod
    def from_modified(
        cls,
        source: "Dataset",
        *,
        data: da.Array | None = None,
        voxel_size: tuple[np.float32, np.float32, np.float32] | None = None,
        voxel_unit: VoxelUnit | None = None,
        dimension_names: tuple[str, ...] | None = None,
        datatype: DataType | None = None,
        affine: np.ndarray | None = None,
        history_entry: HistoryValue | None = None,
        history_key: str | None = None,
        dataset_id_suffix: str | None = None,
    ) -> "Dataset":
        """Create a new Dataset from a modified version of an existing one.

        This factory method creates a new Dataset instance with selected attributes
        modified, while preserving the rest from the source. Optionally adds a history
        entry documenting the modification. This follows an immutable pattern where
        the source dataset is not modified.

        :param source: The source Dataset to create a modified copy from.
        :param data: New data array. If None, uses source's data.
        :param voxel_size: New voxel size. If None, uses source's voxel_size.
        :param voxel_unit: New voxel unit. If None, uses source's voxel_unit.
        :param dimension_names: New dimension names. If None, uses source's dimension_names.
        :param datatype: New datatype. If None, uses source's datatype.
        :param affine: New coordinate transform, see :any:`Dataset.affine`. If None, uses
            source's affine, unless ``dimension_names`` changes the number of dimensions, as
            that affine would no longer fit. Note this means an affine cannot otherwise be
            cleared with this method; construct a :any:`Dataset` directly to do that.
        :param history_entry: History entry to add documenting the modification.
            If provided, a new history entry is added with the given key.
        :param history_key: Key for the history entry. If None and history_entry is provided,
            auto-generates a timestamp-based key like "20260128_150530_modification".
        :param dataset_id_suffix: Suffix to append to the dataset_id. If provided,
            the new dataset's dataset_id will be "{source.dataset_id}_{suffix}".
            If source has no dataset_id, this parameter is ignored.
        :return: New Dataset instance with modifications applied.

        Example::

            ds = Dataset.from_path("data.nc")

            # Create cropped version with automatic history and modified dataset_id
            cropped = Dataset.from_modified(
                ds,
                data=ds.data[10:50, :, :],
                history_entry={"operation": "crop", "z_range": [10, 50]},
                history_key="20260128_crop",
                dataset_id_suffix="cropped"
            )
            # Result: dataset_id becomes "20250314_012913_tomoLoRes_SS_cropped"

            # Chain modifications
            scaled = Dataset.from_modified(
                cropped,
                voxel_size=(0.1, 0.1, 0.1),
                history_entry={"operation": "rescale", "new_voxel_size": [0.1, 0.1, 0.1]},
                dataset_id_suffix="scaled"
            )
            # Result: dataset_id becomes "20250314_012913_tomoLoRes_SS_cropped_scaled"
        """
        from datetime import datetime

        # Copy history from source
        new_history = deepcopy(source._history)

        # Add new history entry if provided
        if history_entry is not None:
            if history_key is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                history_key = f"{timestamp}_modification"
            new_history[history_key] = history_entry

        # Modify dataset_id if suffix provided
        new_dataset_id = source._dataset_id
        if dataset_id_suffix is not None and source._dataset_id is not None:
            new_dataset_id = f"{source._dataset_id}_{dataset_id_suffix}"

        if dimension_names is None:
            dimension_names = source._dimension_names
        if affine is None and len(dimension_names) == len(source._dimension_names):
            affine = source._affine

        derived = cls(
            data=data if data is not None else source._data,
            dimension_names=dimension_names,
            voxel_unit=voxel_unit if voxel_unit is not None else source._voxel_unit,
            voxel_size=voxel_size if voxel_size is not None else source._voxel_size,
            datatype=datatype if datatype is not None else source._datatype,
            history=new_history,
            dataset_id=new_dataset_id,
            affine=affine,
            attributes=deepcopy(source._attributes),
        )
        # Its data can still read from the source's files.
        derived._source_path = source._source_path
        return derived


def _move_into_place(staging: Path, destination: Path, _after: object = None) -> None:
    """Replace each entry of ``destination`` with the entry of the same name in ``staging``.

    ``_after`` is the delayed write, so that dask runs it first.
    """
    for entry in staging.iterdir():
        target = destination / entry.name
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        else:
            target.unlink(missing_ok=True)
        entry.rename(target)
    staging.rmdir()
