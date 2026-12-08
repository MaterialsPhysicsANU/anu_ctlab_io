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
        path = _write(dataset, tmpdir, downsample_method="mean")
        ome = _multiscale(path)
        read_back = anu_ctlab_io.Dataset.from_path(path)
        assert read_back.data.shape == (64, 64, 64)
        assert read_back.voxel_size == pytest.approx((2.0, 3.0, 4.0))

    assert ome["multiscales"][0]["type"] == "mean"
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
# Round trips
# ---------------------------------------------------------------------------------------------


def test_roundtrip_without_an_affine(_make_dataset):
    dataset, data = _make_dataset(SHAPE, voxel_size=(2.0, 3.0, 4.0))
    with tempfile.TemporaryDirectory() as tmpdir:
        read = anu_ctlab_io.Dataset.from_path(_write(dataset, tmpdir))

        assert read.affine is None
        assert np.allclose(read.voxel_size, (2.0, 3.0, 4.0))
        assert read.voxel_unit == anu_ctlab_io.VoxelUnit.MM
        assert read.dimension_names == ("z", "y", "x")
        assert np.array_equal(read.data.compute(), data.compute())


def test_roundtrip_with_an_affine(_make_dataset, rigid_affine):
    dataset, data = _make_dataset(
        SHAPE, voxel_size=(2.0, 3.0, 4.0), affine=rigid_affine
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        read = anu_ctlab_io.Dataset.from_path(_write(dataset, tmpdir))

        assert read.affine is not None
        assert np.allclose(read.affine, rigid_affine)
        # The affine must not leak into the voxel size, even though it scales coordinates.
        assert np.allclose(read.voxel_size, (2.0, 3.0, 4.0))
        assert np.array_equal(read.data.compute(), data.compute())


def test_a_dataset_translation_is_folded_into_the_affine(_make_dataset):
    """Mango writes a scale-then-translation sequence when the coordinate origin is non-zero.

    This library has no coordinate-origin concept, so that translation has to end up in the
    affine. Dropping it - the pre-0.6 behaviour - would move the data.
    """
    dataset, _ = _make_dataset(SHAPE, voxel_size=(2.0, 2.0, 2.0))
    with tempfile.TemporaryDirectory() as tmpdir:
        path = _write(dataset, tmpdir)

        metadata = json.loads((path / "zarr.json").read_text())
        multiscale = metadata["attributes"]["ome"]["multiscales"][0]
        scale = multiscale["datasets"][0]["coordinateTransformations"][0]
        multiscale["datasets"][0]["coordinateTransformations"] = [
            {
                "type": "sequence",
                "input": scale["input"],
                "output": scale["output"],
                "transformations": [
                    {"type": "scale", "scale": scale["scale"]},
                    {"type": "translation", "translation": [10.0, 20.0, 30.0]},
                ],
            }
        ]
        (path / "zarr.json").write_text(json.dumps(metadata))

        read = anu_ctlab_io.Dataset.from_path(path)

    assert np.allclose(read.voxel_size, (2.0, 2.0, 2.0))
    assert read.affine is not None
    expected = np.eye(4)
    expected[:3, 3] = [10.0, 20.0, 30.0]
    assert np.allclose(read.affine, expected)


def _read_with_output_transform(path, transform):
    """Read ``path`` after replacing its multiscale transform with ``transform``."""

    def mutate(multiscale):
        multiscale["coordinateSystems"].insert(
            0, dict(multiscale["coordinateSystems"][0], name="physical")
        )
        multiscale["coordinateTransformations"] = [
            dict(transform, input={"name": "intrinsic"}, output={"name": "physical"})
        ]

    _patch_multiscale(path, mutate)
    return anu_ctlab_io.Dataset.from_path(path)


def test_a_rotation_is_read_as_the_affine(_make_dataset):
    rotation = [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    dataset, _ = _make_dataset(SHAPE)
    with tempfile.TemporaryDirectory() as tmpdir:
        read = _read_with_output_transform(
            _write(dataset, tmpdir), {"type": "rotation", "rotation": rotation}
        )

    expected = np.eye(4)
    expected[:3, :3] = rotation
    assert np.allclose(read.affine, expected)


def test_a_sequence_with_an_identity_is_read(_make_dataset):
    """Readers MUST parse sequences of identity, scale and translation transforms."""
    dataset, _ = _make_dataset(SHAPE)
    with tempfile.TemporaryDirectory() as tmpdir:
        read = _read_with_output_transform(
            _write(dataset, tmpdir),
            {
                "type": "sequence",
                "transformations": [
                    {"type": "identity"},
                    {"type": "translation", "translation": [1.0, 2.0, 3.0]},
                ],
            },
        )

    expected = np.eye(4)
    expected[:3, 3] = [1.0, 2.0, 3.0]
    assert np.allclose(read.affine, expected)


def test_a_malformed_sequence_fails_validation(_make_dataset):
    from pydantic import ValidationError

    dataset, _ = _make_dataset(SHAPE)
    with tempfile.TemporaryDirectory() as tmpdir:
        with pytest.raises(ValidationError):
            _read_with_output_transform(
                _write(dataset, tmpdir),
                {"type": "sequence", "transformations": ["scale"]},
            )


def test_a_link_to_a_label_image_is_not_an_output(_make_dataset):
    """A transform into a child labels group's coordinate system does not move this image."""
    dataset, _ = _make_dataset(SHAPE)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = _write(dataset, tmpdir)

        def mutate(multiscale):
            multiscale["coordinateSystems"].insert(
                0, dict(multiscale["coordinateSystems"][0], name="physical")
            )
            multiscale["coordinateTransformations"] = [
                {
                    "type": "translation",
                    "translation": [1.0, 2.0, 3.0],
                    "input": {"name": "intrinsic"},
                    "output": {"name": "physical"},
                },
                {
                    "type": "identity",
                    "input": {"name": "intrinsic"},
                    "output": {"name": "intrinsic", "path": "labels/segmentation"},
                },
            ]

        _patch_multiscale(path, mutate)
        read = anu_ctlab_io.Dataset.from_path(path)

    expected = np.eye(4)
    expected[:3, 3] = [1.0, 2.0, 3.0]
    assert np.allclose(read.affine, expected)


def test_a_transform_into_intrinsic_is_inverted(_make_dataset):
    """The spec lets the intrinsic system be either end; the affine always maps out of it.

    Only used when nothing maps out of the intrinsic system, see
    ``test_a_reverse_transform_is_not_composed``.
    """
    dataset, _ = _make_dataset(SHAPE)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = _write(dataset, tmpdir)

        def mutate(multiscale):
            multiscale["coordinateSystems"].insert(
                0, dict(multiscale["coordinateSystems"][0], name="physical")
            )
            multiscale["coordinateTransformations"] = [
                {
                    "type": "translation",
                    "translation": [1.0, 2.0, 3.0],
                    "input": {"name": "physical"},
                    "output": {"name": "intrinsic"},
                }
            ]

        _patch_multiscale(path, mutate)
        read = anu_ctlab_io.Dataset.from_path(path)

    expected = np.eye(4)
    expected[:3, 3] = [-1.0, -2.0, -3.0]
    assert np.allclose(read.affine, expected)


def test_transforms_without_an_affine_form_are_rejected(_make_dataset):
    dataset, _ = _make_dataset(SHAPE)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = _write(dataset, tmpdir)
        with pytest.raises(NotImplementedError, match="displacements"):
            _read_with_output_transform(
                path, {"type": "displacements", "path": "field"}
            )


def _patch_multiscale(path, mutate):
    """Rewrite a written group's multiscale metadata, to build cases we would not write."""
    metadata = json.loads((Path(path) / "zarr.json").read_text())
    mutate(metadata["attributes"]["ome"]["multiscales"][0])
    (Path(path) / "zarr.json").write_text(json.dumps(metadata))
    return path


def test_two_transforms_out_of_intrinsic_are_rejected(_make_dataset, rigid_affine):
    """Composing them would silently give the product of two unrelated geometries."""
    dataset, _ = _make_dataset(SHAPE, affine=rigid_affine)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = _write(dataset, tmpdir)

        def mutate(multiscale):
            physical = multiscale["coordinateTransformations"][0]
            multiscale["coordinateSystems"].insert(
                0, dict(multiscale["coordinateSystems"][0], name="anatomical")
            )
            multiscale["coordinateTransformations"].append(
                dict(physical, output={"name": "anatomical"})
            )

        _patch_multiscale(path, mutate)

        with pytest.raises(NotImplementedError, match="more than one output system"):
            anu_ctlab_io.Dataset.from_path(path)


def test_a_reverse_transform_is_not_composed(_make_dataset, rigid_affine):
    """A transform *into* the intrinsic system is not ours to apply on the way out."""
    dataset, _ = _make_dataset(SHAPE, affine=rigid_affine)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = _write(dataset, tmpdir)

        def mutate(multiscale):
            multiscale["coordinateSystems"].insert(
                0, dict(multiscale["coordinateSystems"][0], name="anatomical")
            )
            multiscale["coordinateTransformations"].append(
                {
                    "type": "scale",
                    "scale": [5.0, 5.0, 5.0],
                    "input": {"name": "anatomical"},
                    "output": {"name": "intrinsic"},
                }
            )

        _patch_multiscale(path, mutate)

        read = anu_ctlab_io.Dataset.from_path(path)

    assert read.affine is not None
    assert np.allclose(read.affine, rigid_affine)


def test_a_scale_on_the_multiscale_is_read_as_the_voxel_size(_make_dataset):
    """0.6 does not fix which level carries the voxel size, and both placements occur.

    An identity on the dataset with the scale on the multiscale is exactly the placement this
    library uses for 0.5; reading it as a voxel size of 1 with the real size hidden in the affine
    would be wrong in a way nothing downstream could detect.
    """
    dataset, _ = _make_dataset(SHAPE)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = _write(dataset, tmpdir)

        def mutate(multiscale):
            scale = multiscale["datasets"][0]["coordinateTransformations"][0]
            multiscale["datasets"][0]["coordinateTransformations"] = [
                {
                    "type": "identity",
                    "input": scale["input"],
                    "output": scale["output"],
                }
            ]
            multiscale["coordinateSystems"].insert(
                0, dict(multiscale["coordinateSystems"][0], name="physical")
            )
            multiscale["coordinateTransformations"] = [
                {
                    "type": "scale",
                    "scale": [2.0, 3.0, 4.0],
                    "input": {"name": "intrinsic"},
                    "output": {"name": "physical"},
                }
            ]

        _patch_multiscale(path, mutate)

        read = anu_ctlab_io.Dataset.from_path(path)

    assert np.allclose(read.voxel_size, (2.0, 3.0, 4.0))
    assert read.affine is None


def test_a_scale_over_a_dataset_scale_is_the_affine(_make_dataset):
    """Only an identity on the dataset moves the voxel size to the multiscale."""
    dataset, _ = _make_dataset(SHAPE, voxel_size=(2.0, 2.0, 2.0))
    with tempfile.TemporaryDirectory() as tmpdir:
        path = _write(dataset, tmpdir)

        def mutate(multiscale):
            multiscale["coordinateSystems"].insert(
                0, dict(multiscale["coordinateSystems"][0], name="physical")
            )
            multiscale["coordinateTransformations"] = [
                {
                    "type": "scale",
                    "scale": [1.5, 3.0, 5.0],
                    "input": {"name": "intrinsic"},
                    "output": {"name": "physical"},
                }
            ]

        _patch_multiscale(path, mutate)

        read = anu_ctlab_io.Dataset.from_path(path)

    assert np.allclose(read.voxel_size, (2.0, 2.0, 2.0))
    assert np.allclose(read.affine, np.diag([1.5, 3.0, 5.0, 1.0]))


@pytest.mark.parametrize(
    "affine",
    [np.diag([2.0, 2.0, 2.0, 1.0]), np.diag([-1.0, 1.0, 1.0, 1.0])],
    ids=["scale", "flip"],
)
@pytest.mark.parametrize("voxel_size", [(1.0, 1.0, 1.0), (2.0, 3.0, 4.0)])
def test_a_diagonal_affine_round_trips(_make_dataset, affine, voxel_size):
    dataset, _ = _make_dataset(SHAPE, voxel_size=voxel_size, affine=affine)
    with tempfile.TemporaryDirectory() as tmpdir:
        read = anu_ctlab_io.Dataset.from_path(_write(dataset, tmpdir))

    assert np.allclose(read.voxel_size, voxel_size)
    assert np.allclose(read.affine, affine)


def test_a_negative_dataset_scale_is_a_flip_in_the_affine(_make_dataset):
    dataset, _ = _make_dataset(SHAPE)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = _write(dataset, tmpdir)

        def mutate(multiscale):
            multiscale["datasets"][0]["coordinateTransformations"][0]["scale"] = [
                -2,
                3,
                4,
            ]

        read = anu_ctlab_io.Dataset.from_path(_patch_multiscale(path, mutate))

    assert np.allclose(read.voxel_size, (2.0, 3.0, 4.0))
    assert np.allclose(read.affine, np.diag([-1.0, 1.0, 1.0, 1.0]))


def test_a_rotating_dataset_transform_is_rejected(_make_dataset, rigid_affine):
    """Reading the diagonal regardless would give cos(angle) * scale as the voxel size.

    0.6 restricts a dataset to scale/identity/sequence, so the rotation arrives in a sequence.
    """
    dataset, _ = _make_dataset(SHAPE)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = _write(dataset, tmpdir)

        def mutate(multiscale):
            transform = multiscale["datasets"][0]["coordinateTransformations"][0]
            multiscale["datasets"][0]["coordinateTransformations"] = [
                {
                    "type": "sequence",
                    "input": transform["input"],
                    "output": transform["output"],
                    "transformations": [
                        {"type": "scale", "scale": transform["scale"]},
                        {
                            "type": "affine",
                            "affine": [list(row) for row in rigid_affine[:3, :]],
                        },
                    ],
                }
            ]

        _patch_multiscale(path, mutate)

        with pytest.raises(NotImplementedError, match="not a scale"):
            anu_ctlab_io.Dataset.from_path(path)


def test_an_undeclared_intrinsic_system_is_rejected(_make_dataset):
    """Falling back to the last coordinate system here would read the wrong axes and units."""
    dataset, _ = _make_dataset(SHAPE)
    with tempfile.TemporaryDirectory() as tmpdir:
        path = _write(dataset, tmpdir)

        def mutate(multiscale):
            multiscale["datasets"][0]["coordinateTransformations"][0]["output"] = (
                "nonexistent"
            )

        _patch_multiscale(path, mutate)

        with pytest.raises(ValueError, match="nonexistent"):
            anu_ctlab_io.Dataset.from_path(path)


# ---------------------------------------------------------------------------------------------
# Interoperability with mango
# ---------------------------------------------------------------------------------------------

DATA_DIR = Path(__file__).parent / "data"


def test_read_mango_written_0_6():
    """Read a fixture written by mango itself, affine and all.

    See ``tests/data/README.md`` for how it was produced. The transform is a 0.4 rad rotation
    about x composed with a translation, recorded by mango's ``Registration_Transform`` filter
    without resampling the voxels.
    """
    dataset = anu_ctlab_io.Dataset.from_path(DATA_DIR / "tomoFixture_0_6.ome.zarr")

    assert dataset.data.shape == (6, 8, 10)
    assert dataset.dimension_names == ("z", "y", "x")
    assert dataset.voxel_unit == anu_ctlab_io.VoxelUnit.MM
    # z, y, x - the same order as dimension_names, taken from the OME scale.
    assert np.allclose(dataset.voxel_size, (0.125, 0.25, 0.5))
    assert dataset._datatype == anu_ctlab_io.DataType.TOMO

    cos, sin = np.cos(0.4), np.sin(0.4)
    expected = np.eye(4)
    expected[:3, :3] = [[1.0, 0.0, 0.0], [0.0, cos, sin], [0.0, -sin, cos]]
    expected[:3, 3] = [3.0, -2.0, 1.5]
    assert dataset.affine is not None
    assert np.allclose(dataset.affine, expected)


def test_mango_0_6_survives_a_rewrite():
    """mango -> this library -> disk must preserve the geometry exactly.

    The point of 0.6 support: a registered dataset can pass through here without losing its
    transform, which is what happens on every other format.
    """
    source = anu_ctlab_io.Dataset.from_path(DATA_DIR / "tomoFixture_0_6.ome.zarr")

    with tempfile.TemporaryDirectory() as tmpdir:
        rewritten = anu_ctlab_io.Dataset.from_path(_write(source, tmpdir))

        assert np.allclose(rewritten.affine, source.affine)
        assert np.allclose(rewritten.voxel_size, source.voxel_size)
        assert rewritten.voxel_unit == source.voxel_unit
        assert rewritten.dimension_names == source.dimension_names
        # Inside the block: Dataset.data is lazy, so computing it after the temporary
        # directory is removed silently yields zeros rather than failing.
        assert np.array_equal(rewritten.data.compute(), source.data.compute())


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

        # 0.5 discards the affine, so its shape does not matter there.
        with pytest.warns(anu_ctlab_io.TransformNotRepresentableWarning):
            anu_ctlab_io.zarr.dataset_to_zarr(
                dataset, Path(tmpdir) / "v05.zarr", ome_zarr_version=OMEZarrVersion.v05
            )
