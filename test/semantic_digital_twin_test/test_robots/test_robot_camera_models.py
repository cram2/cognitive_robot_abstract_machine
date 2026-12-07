"""
The camera models of robots whose description gives their cameras, and the default
camera of the HSR B.
"""

from __future__ import annotations

# %% Imports
import math

import pytest
from typing_extensions import TYPE_CHECKING

from semantic_digital_twin.robots.hsrb import (
    HSRB,
    HSRBHandCamera,
    HSRBHeadCenterCamera,
    HSRBHeadLeftCamera,
    HSRBHeadRightCamera,
    HSRBHeadRGBDCamera,
)
from semantic_digital_twin.robots.robot_parts import RobotCamera
from semantic_digital_twin.robots.tiago import TiagoCamera, TiagoMujocoCamera

if TYPE_CHECKING:
    from semantic_digital_twin.world import World


# %% Default camera
def test_rgbd_camera_is_the_only_default_camera_of_hsrb(hsr_world_copy: World) -> None:
    """
    Of all cameras of the HSR B, only the RGB-D sensor in its head is a default camera.
    """
    [hsr] = hsr_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=HSRB
    )
    default_camera_types = [
        type(sensor)
        for sensor in hsr.all_sensors
        if isinstance(sensor, RobotCamera) and sensor.default_camera
    ]

    assert default_camera_types == [HSRBHeadRGBDCamera]


# %% Camera models
@pytest.mark.parametrize(
    "camera_type",
    [
        HSRBHandCamera,
        HSRBHeadCenterCamera,
        HSRBHeadLeftCamera,
        HSRBHeadRightCamera,
        HSRBHeadRGBDCamera,
        TiagoCamera,
        TiagoMujocoCamera,
    ],
)
def test_viewing_angles_match_square_pixels_of_image(
    camera_type: type[RobotCamera],
    mini_world: World,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The vertical viewing angle of each camera follows from its horizontal one and the
    aspect ratio of its image, as for an ideal camera with square pixels.
    """
    monkeypatch.setattr(
        mini_world,
        "get_body_in_branch_by_name",
        lambda *, branch_root, name: mini_world.root,
    )
    with mini_world.modify_world():
        camera = camera_type.setup_default_configuration_in_world_below_robot_root(
            robot_root=mini_world.root
        )
    angular_extent = camera.camera_model.angular_extent
    image_resolution = camera.camera_model.image_resolution

    assert math.tan(angular_extent.vertical_angle / 2) / math.tan(
        angular_extent.horizontal_angle / 2
    ) == pytest.approx(image_resolution.height / image_resolution.width, rel=1e-4)
