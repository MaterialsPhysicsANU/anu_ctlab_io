# Generate Zarr data

This generates Zarr V3 data with `"mango"` attributes that are recognised by the `mango` tool used internally at the ANU CTLab.

```bash
./generate_test_data_zarr.py
```

# Convert Zarr to ANU NetCDF4

`mango` can convert to and from Zarr V3 arrays with `"mango"` attributes.

For `tomo{Lo,Hi}Res.zarr`:

- Open input file
- Set `internal_compression` to `on`
- Set `num_mbytes_per_file` to 2
- Apply `Subset` filter with default parameters

# `tomoFixture_0_6.ome.zarr`

An OME-Zarr 0.6 group written by `mango`, carrying a registration transform. Used by
`tests/test_zarr_0_6.py` to check we read what mango actually produces rather than only what we
ourselves write.

Produced from a 6x8x10 uint16 volume with voxel size `(x, y, z) = (0.5, 0.25, 0.125)` mm, by
running two filters in one `mango` run:

- `Registration_Transform` with `transform_specification AFFINE_3D_MATRIX`, a rotation of 0.4 rad
  about x (`matrix_row*`), `translation` `(1.5, -2.0, 3.0)` and `centre` `(0, 0, 0)`. This records
  the transform in the metadata without resampling the voxels.
- Output written with `Output_Data_File.format zarr3` and
  `Output_Data_File.zarr3.ome_zarr_version 0.6`.

Note that `mango` writes coordinate transforms in `z, y, x` order, so the affine in the metadata
is the `x, y, z` matrix above with its rows and columns reversed.

This `mango` build wrote each transform `input` and `output` as a bare string, which 0.6 does
not allow. The fixture holds them as the objects that 0.6 requires, edited by hand.
