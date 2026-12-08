from abc import ABC, abstractmethod
from copy import deepcopy
from pathlib import Path
from typing import Any, NoReturn, Self, cast

import dask.array as da
import numpy as np
from dask.delayed import Delayed

from anu_ctlab_io._datatype import DataType, StorageDType
from anu_ctlab_io._parse_history import History, HistoryValue
from anu_ctlab_io._voxel_properties import VoxelUnit

# dataset_to_netcdf would write these dataset_to_zarr options as attributes.
_ZARR_ONLY_KWARGS = frozenset(
    {
        "ome_zarr_version",
        "max_shard_size_mb",
        "chunk_size_mb",
        "chunks",
        "shards",
        "create_array_kwargs",
        "dimension_separator_threshold",
        "input_aligned_chunks",
        "multiscale",
        "downsample_method",
        "slice_thumbnails",
    }
)


class AbstractDataset(ABC):
    @classmethod
    @abstractmethod
    def from_path(
        cls, path: Path, *, parse_history: bool = True, **kwargs: Any
    ) -> Self:
        pass

    @abstractmethod
    def to_path(
        self, path: Path, *, filetype: str = "auto", compute: bool = True, **kwargs: Any
    ) -> Delayed | None:
        pass

    @property
    @abstractmethod
    def voxel_size(self) -> tuple[np.float32, np.float32, np.float32]: ...

    @property
    @abstractmethod
    def voxel_unit(self) -> VoxelUnit: ...

    @property
    @abstractmethod
    def dimension_names(self) -> tuple[str, ...]: ...

    @property
    @abstractmethod
    def history(self) -> History: ...

    @property
    @abstractmethod
    def mask_value(self) -> StorageDType | None: ...

    @property
    @abstractmethod
    def data(self) -> da.Array: ...

    @property
    @abstractmethod
    def mask(self) -> da.Array: ...

    @property
    @abstractmethod
    def masked_data(self) -> da.Array: ...


class Dataset(AbstractDataset):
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

    @staticmethod
    def _raise_missing_extra(module: str, extra: str, cause: ImportError) -> NoReturn:
        raise ImportError(
            f"{module} is missing. Please install with the '{extra}' extra: "
            f"pip install anu-ctlab-io[{extra}]"
        ) from cause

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
    ) -> None:
        """
        Manually constructs a :any:`Dataset`.

        :param data: The data contained in the :any:`Dataset`.
        :param dimension_names: The names of the dimensions of the :any:`Dataset`.
        :param voxel_unit: The unit the `voxel_size` is in terms of.
        :param voxel_size: The size of each voxel in the :any:`Dataset`.
        :param datatype: The mango datatype of the data. This is an implementation detail only required for parsing NetCDF files.
        :param history: The history of the :any:`Dataset`.
        :param dataset_id: The dataset identifier from the source file.
        :param affine: An optional coordinate transform, see :any:`Dataset.affine`.
        :raises ValueError: If ``affine`` is not a square homogeneous matrix matching the number of dimensions.
        """
        if history is None:
            history = {}

        if affine is not None:
            affine = np.asarray(affine, dtype=np.float64)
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
        if isinstance(path, str):
            path = Path(path)

        def _from_netcdf() -> Dataset:
            try:
                from anu_ctlab_io.netcdf import dataset_from_netcdf
            except ImportError as e:
                cls._raise_missing_extra("anu_ctlab_io.netcdf", "netcdf", e)
            return dataset_from_netcdf(path, parse_history=parse_history, **kwargs)

        def _from_zarr() -> Dataset:
            try:
                from anu_ctlab_io.zarr import dataset_from_zarr
            except ImportError as e:
                cls._raise_missing_extra("anu_ctlab_io.zarr", "zarr", e)
            return dataset_from_zarr(path, parse_history=parse_history, **kwargs)

        match filetype:
            case "NetCDF":
                return _from_netcdf()
            case "zarr":
                return _from_zarr()
            case "auto":
                if path.name[-2:] == "nc":
                    return _from_netcdf()

                if path.name[-4:] == "zarr":
                    return _from_zarr()

        raise (
            ValueError(
                "Unable to construct Dataset from given `path`, perhaps specify `filetype`?",
                path,
            )
        )

    def to_path(
        self,
        path: Path | str,
        *,
        filetype: str = "auto",
        dataset_id: str | None = "auto",
        compute: bool = True,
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
        :param kwargs: Additional keyword arguments passed to the format-specific writer.
        """
        if isinstance(path, str):
            path = Path(path)

        # Handle dataset_id parameter
        if dataset_id == "auto":
            resolved_dataset_id = self._dataset_id
        else:
            resolved_dataset_id = dataset_id

        # Add resolved dataset_id to kwargs if not already present
        if "dataset_id" not in kwargs:
            kwargs["dataset_id"] = resolved_dataset_id

        def _to_netcdf() -> Delayed | None:
            try:
                from anu_ctlab_io.netcdf import dataset_to_netcdf
            except ImportError as e:
                self._raise_missing_extra("anu_ctlab_io.netcdf", "netcdf", e)
            netcdf_kwargs = {
                k: v for k, v in kwargs.items() if k not in _ZARR_ONLY_KWARGS
            }
            return dataset_to_netcdf(self, path, compute=compute, **netcdf_kwargs)

        def _to_zarr() -> Delayed | None:
            try:
                from anu_ctlab_io.zarr import dataset_to_zarr
            except ImportError as e:
                self._raise_missing_extra("anu_ctlab_io.zarr", "zarr", e)
            return dataset_to_zarr(self, path, compute=compute, **kwargs)

        def _to_raw() -> Delayed | None:
            from anu_ctlab_io.raw import dataset_to_raw

            return dataset_to_raw(self, path, compute=compute, **kwargs)

        match filetype:
            case "NetCDF":
                return _to_netcdf()
            case "zarr":
                return _to_zarr()
            case "raw":
                return _to_raw()
            case "auto":
                # Check for explicit extensions
                if path.name.endswith(".nc") or path.name.endswith("_nc"):
                    return _to_netcdf()

                if path.name.endswith(".zarr"):
                    return _to_zarr()

                if path.name.endswith(".raw"):
                    return _to_raw()

                # Check if datatype is in filename (Mango convention)
                if self._datatype is not None:
                    datatype_str = str(self._datatype)
                    if datatype_str in path.name:
                        return _to_netcdf()

        raise ValueError(
            "Unable to determine output format from given `path`, perhaps specify `filetype`?",
            path,
        )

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
    def history(self) -> History:
        """The history metadata associated with the :any:`Dataset`."""
        return self._history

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
        """Add an entry to the dataset's history metadata.

        This method mutates the dataset in-place by adding a new history entry.
        The history will be automatically serialized when writing to NetCDF or Zarr formats.

        :param key: The history key/identifier. Convention is to use timestamps
            (e.g., "20260128_150530_crop") but any string is valid.
        :param value: The history entry value. Can be a dict with operation details
            (recommended) or a string. Dicts will be serialized to structured format.

        Example::

            ds = Dataset.from_path("data.nc")
            ds.add_to_history("20260128_crop", {
                "operation": "crop",
                "z_range": [10, 50],
                "reason": "Focus on region of interest"
            })
            ds.to_path("cropped.nc")  # History is preserved
        """
        self._history[key] = value

    def update_history(self, entries: dict[str, HistoryValue]) -> None:
        """Update the dataset's history with multiple entries at once.

        This method mutates the dataset in-place by adding multiple history entries.
        Equivalent to calling :any:`add_to_history` multiple times.

        :param entries: Dictionary of history entries to add. Keys are history identifiers,
            values are the entry data (dicts or strings).

        Example::

            ds.update_history({
                "20260128_150530_crop": {"operation": "crop", "z_range": [10, 50]},
                "20260128_150545_filter": {"operation": "gaussian_filter", "sigma": 2.0}
            })
        """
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

        return cls(
            data=data if data is not None else source._data,
            dimension_names=dimension_names,
            voxel_unit=voxel_unit if voxel_unit is not None else source._voxel_unit,
            voxel_size=voxel_size if voxel_size is not None else source._voxel_size,
            datatype=datatype if datatype is not None else source._datatype,
            history=new_history,
            dataset_id=new_dataset_id,
            affine=affine,
        )


AbstractDataset.register(Dataset)
