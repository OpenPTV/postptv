from __future__ import annotations

import numpy as np
import pytest
import zarr

from flowtracks.io import read_zarr_arrays


def test_read_zarr_arrays_loads_only_requested_subgroup_arrays(tmp_path):
    root = zarr.open_group(str(tmp_path / "run.zarr"), mode="w")
    group = root.create_group("filtered_trajectories")
    trajid = np.array([1, 1, 2], dtype=np.int64)
    time = np.array([1, 2, 1], dtype=np.int64)
    pos = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.2, 0.0, 0.0]])
    group.create_array("trajid", data=trajid)
    group.create_array("time", data=time)
    group.create_array("pos", data=pos)
    group.create_array("vel", data=np.zeros_like(pos))

    arrays = read_zarr_arrays(
        tmp_path / "run.zarr",
        group="filtered_trajectories",
        arrays=("trajid", "time", "pos"),
    )

    assert set(arrays) == {"trajid", "time", "pos"}
    np.testing.assert_array_equal(arrays["trajid"], trajid)
    np.testing.assert_array_equal(arrays["time"], time)
    np.testing.assert_array_equal(arrays["pos"], pos)


def test_read_zarr_arrays_defaults_to_root_fallback(tmp_path):
    root = zarr.open_group(str(tmp_path / "standalone.zarr"), mode="w")
    root.create_array("trajid", data=np.array([1], dtype=np.int64))
    root.create_array("time", data=np.array([1], dtype=np.int64))
    root.create_array("pos", data=np.zeros((1, 3)))

    arrays = read_zarr_arrays(tmp_path / "standalone.zarr")

    assert arrays["trajid"].tolist() == [1]
    assert arrays["pos"].shape == (1, 3)


def test_read_zarr_arrays_rejects_missing_explicit_group(tmp_path):
    root = zarr.open_group(str(tmp_path / "run.zarr"), mode="w")
    root.create_array("trajid", data=np.array([1], dtype=np.int64))
    root.create_array("time", data=np.array([1], dtype=np.int64))
    root.create_array("pos", data=np.zeros((1, 3)))

    with pytest.raises(ValueError, match="filtered_trajectories"):
        read_zarr_arrays(tmp_path / "run.zarr", group="filtered_trajectories")


def test_read_zarr_arrays_rejects_missing_requested_array(tmp_path):
    root = zarr.open_group(str(tmp_path / "run.zarr"), mode="w")
    root.create_array("trajid", data=np.array([1], dtype=np.int64))

    with pytest.raises(ValueError, match="time"):
        read_zarr_arrays(tmp_path / "run.zarr")
