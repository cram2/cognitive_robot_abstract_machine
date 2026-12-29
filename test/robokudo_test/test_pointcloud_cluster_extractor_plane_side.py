"""
Tests that objects are searched on the side of the plane the camera looks at.
"""

from __future__ import annotations

# %% Imports
import numpy as np
import open3d
import pytest
from robokudo.annotators.pointcloud_cluster_extractor import PointCloudClusterExtractor
from robokudo.types.annotation import Plane
from scipy.spatial.transform import Rotation

# %% Table seen by a camera


def grid_points(
    *, x_range: tuple[float, float], z_range: tuple[float, float], height: float
) -> np.ndarray:
    """
    :param x_range: Extent of the grid to the side, in meters.
    :param z_range: Extent of the grid away from the camera, in meters.
    :param height: Height of the grid above the table, in meters.
    :return: Points of a horizontal grid, with the table 0.4 m below the camera.
    """
    x, z = np.meshgrid(np.arange(*x_range, 0.01), np.arange(*z_range, 0.01))
    return np.stack([x, np.full_like(x, 0.4 - height), z], axis=-1).reshape(-1, 3)


# %% Side of the plane


@pytest.mark.parametrize("camera_roll", [0, 20])
@pytest.mark.parametrize("camera_pitch", [0, 10, 30, 60, 90])
def test_points_above_the_table_are_found_from_every_camera_angle(
    camera_pitch: int, camera_roll: int
) -> None:
    """
    Only the object on the table is found, not what is below the table.
    """
    table = grid_points(x_range=(-0.7, 0.7), z_range=(0.4, 1.1), height=0.0)
    table[:, 1] += np.random.default_rng(0).normal(scale=0.002, size=len(table))
    on_table = grid_points(x_range=(-0.1, 0.1), z_range=(0.7, 0.9), height=0.2)
    below_table = grid_points(x_range=(-0.1, 0.1), z_range=(0.7, 0.9), height=-0.2)
    camera_rotation = Rotation.from_euler(
        "xz", [camera_pitch, camera_roll], degrees=True
    )
    points = camera_rotation.apply(np.vstack([table, on_table, below_table]))
    plane = Plane()
    plane.inliers = list(range(len(table)))

    _, _, on_plane_cloud, _, _ = (
        PointCloudClusterExtractor().points_and_indices_from_plane(
            plane_model=plane,
            cloud=open3d.geometry.PointCloud(open3d.utility.Vector3dVector(points)),
        )
    )

    np.testing.assert_allclose(
        np.asarray(on_plane_cloud.points), camera_rotation.apply(on_table)
    )
