"""Tests for OME-Zarr 0.6 reading and writing.

The interesting behaviour is concentrated in two places: the shape of the metadata that lands on
disk, which other tools have to agree with, and :any:`Dataset.affine`, which is the only geometry
0.6 can carry that the other formats cannot.
"""

import json
import tempfile
import warnings
from pathlib import Path

import dask.array as da
import numpy as np
import pytest

try:
    # Probe the contents of the 'zarr' extra rather than our own module, so that "the extra is
    # not installed" and "our module is broken" stay distinguishable.
    import ome_zarr_models  # noqa: F401
    import zarr  # noqa: F401
except ImportError:
    pytest.skip("Requires 'zarr' extra", allow_module_level=True)

# Deliberately outside the guard. With the extra installed, failing to import our own module is a
# bug rather than a reason to skip: an ome-zarr-models version too old for OME-Zarr 0.6 silently
# disabled every zarr test in the suite, because the usual idiom cannot tell the two cases apart.
import anu_ctlab_io
import anu_ctlab_io.zarr  # noqa: E402
from anu_ctlab_io.zarr import OMEZarrVersion  # noqa: E402

SHAPE = (4, 6, 8)


def _write(dataset, tmpdir, name="out.zarr", **kwargs):
    path = Path(tmpdir) / name
    anu_ctlab_io.zarr.dataset_to_zarr(
        dataset, path, ome_zarr_version=OMEZarrVersion.v06, **kwargs
    )
    return path


def _multiscale(path):
    metadata = json.loads((Path(path) / "zarr.json").read_text())
    return metadata["attributes"]["ome"]


# ---------------------------------------------------------------------------------------------
# Metadata shape - what other tools have to agree with
# ---------------------------------------------------------------------------------------------


def test_writes_version_0_6(_make_dataset):
    dataset, _ = _make_dataset(SHAPE)
    with tempfile.TemporaryDirectory() as tmpdir:
        ome = _multiscale(_write(dataset, tmpdir))
    assert ome["version"] == "0.6"


def test_dataset_transform_is_a_single_scale(_make_dataset):
    """0.6 restricts a dataset to one scale, identity or scale-then-translation sequence.

    Note this is the opposite placement from the 0.5 output, which puts an identity here and the
    real voxel size on the multiscale.
    """
    dataset, _ = _make_dataset(SHAPE, voxel_size=(2.0, 3.0, 4.0))
    with tempfile.TemporaryDirectory() as tmpdir:
        ome = _multiscale(_write(dataset, tmpdir))

    transforms = ome["multiscales"][0]["datasets"][0]["coordinateTransformations"]
    assert len(transforms) == 1
    assert transforms[0]["type"] == "scale"
    assert transforms[0]["scale"] == [2.0, 3.0, 4.0]


def test_pyramid_levels_carry_the_voxel_size(_make_dataset):
    """Each level maps into the intrinsic system; a mean level sits at its block's centre."""
    dataset, _ = _make_dataset((64, 64, 64), voxel_size=(2.0, 3.0, 4.0))
    with tempfile.TemporaryDirectory() as tmpdir:
        ome = _multiscale(_write(dataset, tmpdir, downsample_method="mean"))

    level_1 = ome["multiscales"][0]["datasets"][1]["coordinateTransformations"]
    assert level_1 == [
        {
            "type": "sequence",
            "input": {"path": "1"},
            "output": {"name": "intrinsic"},
            "transformations": [
                {"type": "scale", "scale": [4.0, 6.0, 8.0]},
                {"type": "translation", "translation": [1.0, 1.5, 2.0]},
            ],
        }
    ]


def test_transform_endpoints_are_objects(_make_dataset, rigid_affine):
    """The 0.6 specification requires objects: a path into a dataset, a name everywhere else."""
    dataset, _ = _make_dataset(SHAPE, affine=rigid_affine)
    with tempfile.TemporaryDirectory() as tmpdir:
        multiscale = _multiscale(_write(dataset, tmpdir))["multiscales"][0]

    dataset_transform = multiscale["datasets"][0]["coordinateTransformations"][0]
    assert dataset_transform["input"] == {"path": "0"}
    assert dataset_transform["output"] == {"name": "intrinsic"}

    affine_transform = multiscale["coordinateTransformations"][0]
    assert affine_transform["input"] == {"name": "intrinsic"}
    assert affine_transform["output"] == {"name": "physical"}


def test_affine_is_written_on_the_multiscale(_make_dataset, rigid_affine):
    dataset, _ = _make_dataset(SHAPE, affine=rigid_affine)
    with tempfile.TemporaryDirectory() as tmpdir:
        multiscale = _multiscale(_write(dataset, tmpdir))["multiscales"][0]

    transforms = multiscale["coordinateTransformations"]
    assert len(transforms) == 1
    assert transforms[0]["type"] == "affine"
    # The homogeneous row is implied, so only the top ndim rows are stored.
    assert np.allclose(transforms[0]["affine"], rigid_affine[:3, :])


def test_no_affine_means_no_physical_coordinate_system(_make_dataset):
    """0.6 requires every declared coordinate system to be reachable."""
    dataset, _ = _make_dataset(SHAPE)
    with tempfile.TemporaryDirectory() as tmpdir:
        multiscale = _multiscale(_write(dataset, tmpdir))["multiscales"][0]

    assert [cs["name"] for cs in multiscale["coordinateSystems"]] == ["intrinsic"]
    assert "coordinateTransformations" not in multiscale


# ---------------------------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------------------------


def test_writing_an_affine_to_0_6_does_not_warn(_make_dataset, rigid_affine):
    """0.6 is the one format that can carry an affine, so it must stay silent."""
    dataset, _ = _make_dataset(SHAPE, affine=rigid_affine)
    with tempfile.TemporaryDirectory() as tmpdir:
        with warnings.catch_warnings():
            warnings.simplefilter(
                "error", anu_ctlab_io.TransformNotRepresentableWarning
            )
            _write(dataset, tmpdir)


def test_writing_an_affine_that_outranks_the_data_is_rejected(rigid_affine):
    """The writer trims `dimension_names` to the data's rank; an affine cannot be trimmed."""
    data = da.from_array(np.zeros((4, 6), dtype=np.uint16))
    dataset = anu_ctlab_io.Dataset(
        data=data,
        dimension_names=("z", "y", "x"),
        voxel_unit=anu_ctlab_io.VoxelUnit.MM,
        voxel_size=(1.0, 1.0, 1.0),
        datatype=anu_ctlab_io.DataType.TOMO,
        affine=rigid_affine,
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(ValueError, match="cannot be truncated"):
            _write(dataset, tmpdir)
