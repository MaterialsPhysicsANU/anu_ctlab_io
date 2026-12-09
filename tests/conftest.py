import dask.array as da
import numpy as np
import pytest

import anu_ctlab_io


@pytest.fixture
def _make_dataset():
    def make_dataset(
        shape,
        *,
        chunks=None,
        dtype=np.uint16,
        voxel_unit=anu_ctlab_io.VoxelUnit.MM,
        voxel_size=(0.03374304, 0.03374304, 0.03374304),
        datatype=anu_ctlab_io.DataType.TOMO,
        history=None,
        data=None,
        affine=None,
        dimension_names=("z", "y", "x"),
    ):
        if data is None:
            data = np.arange(np.prod(shape), dtype=dtype).reshape(shape)
        dask_data = da.from_array(data, chunks=chunks or shape)
        return (
            anu_ctlab_io.Dataset(
                data=dask_data,
                dimension_names=dimension_names,
                voxel_unit=voxel_unit,
                voxel_size=voxel_size,
                datatype=datatype,
                history=history,
                affine=affine,
            ),
            dask_data,
        )

    return make_dataset


@pytest.fixture
def rigid_affine():
    """A rotation plus a translation, deliberately asymmetric so an axis-order slip shows up."""
    angle = 0.4
    cos, sin = np.cos(angle), np.sin(angle)
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = [[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]]
    affine[:3, 3] = [1.5, -2.0, 3.0]
    return affine
