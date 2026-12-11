# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Add support for reading and writing [OME-Zarr 0.6](https://ngff.openmicroscopy.org/specifications/0.6/), via `OMEZarrVersion.v06`
  - Uses named `coordinateSystems`, with the voxel size on the dataset's own `scale` transform rather than on the multiscale as in 0.5
  - Reading selects the `multiscales` transform by its declared endpoints, as the 0.6 specification makes these alternative mappings out of the intrinsic system rather than a pipeline; a file offering more than one is rejected
  - Reading takes the voxel size from whichever level carries it, and rejects a dataset transform that is not a scale (optionally with a translation) rather than reading a rotated matrix's diagonal as a voxel size
  - The `zarr` extra now requires `ome-zarr-models>=1.8.0`, the first release carrying 0.6 models
- Add `Dataset.datatype`, the Mango datatype of the data
- Add `Dataset.attributes`, the mango metadata that has no dedicated property, such as `intensity_f2i_offset_scale`
  - Writers copy it to the output, so it survives a conversion; it previously was replaced with defaults (e.g. an identity `intensity_f2i_offset_scale`)
  - Zarr stores it in the `mango` attribute; NetCDF writes a value it cannot store, such as a dict, as a JSON string with a warning
- Add a `level` parameter to `dataset_from_zarr` to read a lower-resolution OME-Zarr multiscale level
- Raise a clear `NotImplementedError` for mango's tiled NetCDF layout (`tiled_block_format`), which previously failed with an unrelated error
- Read and write `rgba8` data as a `(c, z, y, x)` array
  - NetCDF stores it as mango does, with the channels of each voxel interleaved along x
  - OME-Zarr declares `c` as a `channel` axis and keeps every channel at each pyramid level; `downsample_method="mode"` is refused, as a mode per channel can make colours that are not in the data
- Add `Dataset.affine`, an optional coordinate transform applied after the voxel scaling, so a registration transform written by `mango` survives a round trip
  - Only OME-Zarr 0.6 can store it; writing a `Dataset` that has one to any other format discards it with a `TransformNotRepresentableWarning`
  - A translation in a dataset's `coordinateTransformations` was previously dropped silently; it is now folded into the affine
- Add explicit and automatic Zarr chunk/shard layout selection through `chunks` and `shards`, including integer element targets, `"auto"` defaults, `None` to disable sharding, and `0` tuple entries to span an axis
- Add `dimension_separator_threshold` parameter to `dataset_to_zarr()` to automatically use `"/"` as the chunk key encoding separator when the number of chunks exceeds the threshold (default 64), and `"."` otherwise
- Add `input_aligned_chunks` parameter to `dataset_to_zarr()` to choose Zarr chunks/shards that align with the input dask chunk grid and avoid rechunking before writing
- Generate middle-plane JPEG slice thumbnails when writing 3D Zarr datasets (`slice_thumbnails`)
  - Registered using v1 and v2 of the Zarr thumbnails convention
- Allow opening of plain Zarr arrays with no `"mango"` attributes
  - The voxel size of such datasets is (1, 1, 1) with `VOXEL` units
- Add `elements_per_file` and `mango_compatible_slices_per_file_rounding` parameter to `dataset_to_netcdf` matching the `mango` default

### Changed

- `Dataset.from_path` detects the format by the same rules as `Dataset.to_path`: NetCDF for names ending in `.nc` or `_nc`, Zarr for names ending in `.zarr`. Names such as `data_zarr` now need an explicit `filetype`
- OME-Zarr axes in `VoxelUnit.VOXEL` no longer have a `"voxel"` unit, which is not a UDUNITS-2 name; they read back as `VOXEL`
- Change automatic Zarr layouts to use power-of-two square or cubic shapes targeting $32^3$ / $256^2$ subchunks and $512^3$ / $8192$ chunks, trimmed to the dataset shape with subchunks aligned to chunk multiples

### Fixed

- Fix netCDF writing with boolean dataset attributes
- Fix `Dataset.to_path` writing Zarr-only options (e.g. `shards`, `chunks`) as netCDF attributes
- Make `Dataset.affine` a read-only copy, so that changing it cannot also change the array the caller passed in, or the source of a `Dataset.from_modified`
- Fix `Dataset.to_path` to the path that the `Dataset` was read from: the writer cleared the source before it read the data, so Zarr wrote wrong data and NetCDF failed. The writer now writes to a temporary directory beside the source, then moves the result into place

### Deprecated

- Deprecate `Dataset.add_to_history` and `Dataset.update_history`, which change a `Dataset` in place; use `Dataset.from_modified` with `history_entry` instead
- Deprecate passing unknown keyword arguments to `dataset_to_netcdf`, `dataset_to_zarr` or `Dataset.to_path`, which were written as attributes. Pass attributes in the new `extra_attrs` mapping instead; in 2.0.0 an unknown option will be an error
- Deprecate `Dataset.to_path` to the path that the `Dataset` was read from; pass `overwrite_original=True` to do this deliberately. In 2.0.0 it will be an error without it
- Deprecate `chunk_size_mb` and `max_shard_size_mb` for Zarr writing; these parameters are now ignored with a warning
- Deprecate `max_file_size_mb` for NetCDF writing; ignored with a warning

## [1.2.2] - 2026-04-07

### Added

- Add `compute` parameter to `dataset_to_raw()`

### Changed

- Binary writer: add concurrent writing and remove internal rechunking

### Fixed

- Fix data loss (empty subchunks) in Zarr outputs by using `dask.Array.store()` instead of `to_zarr()`

## [1.2.1] - 2026-03-18

### Fixed

- Fixed an issue in Xarray imports causing an error reading netcdfs when the `netCDF4` library is present

## [1.2.0] - 2026-03-16

### Added

- Add netcdf writing via the `anu_ctlab_io.netcdf.dataset_to_netcdf()` function
- Add zarr writing via the `anu_ctlab_io.zarr.dataset_to_zarr()` function (defaults to OME-Zarr format)
- Add raw writing via the `anu_ctlab_io.raw.dataset_to_raw()` function
- Add `Dataset.to_path()` to write to both zarr and netcdf formats
- Add badges to docs/introduction.rst
- Add `py312-dask-dev` test environment to test against fixed Dask warning logic
- Added warning suppression for false-positive Dask PerformanceWarning when writing Zarr arrays
- Add `Dataset.add_to_history()` method for adding history entries to datasets
- Add `Dataset.update_history()` method for bulk updating history entries
- Add `Dataset.from_modified()` classmethod for creating modified datasets with automatic history tracking
- Add `dataset_id` property to `Dataset` for tracking source file identifiers
- Add `create_large_netcdf` examples for parallel NetCDF writing with Dask

### Changed

- NetCDF writer now automatically serializes parsed history dicts when writing
- NetCDF writing is now performant with per-block task scheduling, scaling with the `distributed` scheduler
- Switch to `h5netcdf` for NetCDF writing and reading; fall back to `netcdf4` for legacy NetCDF 3 data

### Fixed

- Fixed history parser to handle both structured (BeginSection/EndSection) and log-style formats
- History parser now always returns `dict`, never `str`
- History parser converts Token objects to native Python types (str, bool, int, float, list)
- Angle brackets in history values are now stripped: `<value>` → `value`
- Multiple angle brackets in history values are now parsed as lists: `<v1><v2><v3>` → `[v1, v2, v3]`
- Repeated keys in log-style histories are now parsed as lists
- Unstructured text in log histories is now stored in the `_log_text` key

## [1.1.0] - 2025-12-15

### Added

- Support OME-Zarr datasets without `mango` metadata
- Add `all` extra
- Add `mask` method to `Dataset`
- Add `masked_data` method to `Dataset`

### Changed

- Bump `ome-zarr-models` to 1.3
- Permit `Dataset` creation with a missing `DataType`

### Fixed

- Voxel size calculation for OME-Zarr datasets

## [1.0.1] - 2025-09-18

### Added

- Github CI caching
- Readthedocs configuration
- References to extras in documentation

### Changed

- Improved typing of DataType dtype
- Improved validation of zarr ome inputs
- Moved from sphinx autogen and autosummary to autoapi
- Fixed link to changelog in pyproject.toml

## [1.0.0] - 2025-09-12

### Added

- Github CI for build and release to PyPI
- Documentation using Sphinx
- justfile to build docs and run tests
- Support for units to `VoxelUnit` to match MANGO support: `angstrom`, `centimeters`, `voxels`
- Tests for `DataType.from_basename`

### Changed

- Replace README.md with README.rst
- Improve typehinting
- Privatise unintentionally public modules: `dataset`, `datatype`, `parse_history`, `version`, `voxel_properties`
- Privatise objects not intended to be public:
  - `_datatype.DataTypeProperties`
  - `_datatype.DATATYPE_PROPERTIES`
  - `netcdf._read_netcdf`
- Rename `_datatype.storage_dtypes` to `_datatype.StorageDType` (PEP8)
- Capitalise `DataType` members (PEP8)
- Capitalise `VoxelUnit` members (PEP8)
- Move zarr and netcdf dependencies to extras
- Improve `tox` testing configuration, including testing with and without extras
- Update changelog formatting to better match the Keep a Changelog format.

### Removed

- Remove features which were deprecated in 0.2.0:
  - NetCDFDataset
  - Xarray dataset support
- Remove `UnknownVoxelUnitException`
- Remove `DatasetFormatException`

## [0.2.0] - 2025-09-07

### Added

- Support for reading ANU CTLab Zarr files
- Direct access to the data loaded as Dask arrays

### Changed

- Interface changed to use the Dataset class for both Zarr and NetCDF files
- Xarray output deprecated (to be removed in 1.0.0)

## [0.0.1]

### Added

- Support for reading ANU CTLab NetCDF files
- Support for outputting Xarray data

[unreleased]: https://github.com/MaterialsPhysicsANU/anu_ctlab_io/compare/v1.2.2...HEAD
[1.2.2]: https://github.com/MaterialsPhysicsANU/anu_ctlab_io/compare/v1.2.1...v1.2.2
[1.2.1]: https://github.com/MaterialsPhysicsANU/anu_ctlab_io/compare/v1.2.0...v1.2.1
[1.2.0]: https://github.com/MaterialsPhysicsANU/anu_ctlab_io/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/MaterialsPhysicsANU/anu_ctlab_io/releases/tag/v1.1.0
[1.0.1]: https://github.com/MaterialsPhysicsANU/anu_ctlab_io/releases/tag/v1.0.1
[1.0.0]: https://github.com/MaterialsPhysicsANU/anu_ctlab_io/releases/tag/v1.0.0
[0.2.0]: https://github.com/MaterialsPhysicsANU/anu_ctlab_io/releases/tag/v0.2.0
