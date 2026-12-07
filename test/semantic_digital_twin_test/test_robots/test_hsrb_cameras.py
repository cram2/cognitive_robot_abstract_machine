"""
The cameras of the HSR B: their models and which of them is the default camera.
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

if TYPE_CHECKING:
    from semantic_digital_twin.world import World


# %% Default camera
def test_rgbd_camera_is_the_only_default_camera(hsr_world_copy: World) -> None:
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
    ],
)
def test_viewing_angles_match_square_pixels_of_image(
    camera_type: type[RobotCamera], hsr_world_copy: World
) -> None:
    """
    The vertical viewing angle of each HSR B camera follows from its horizontal one and
    the aspect ratio of its image, as for an ideal camera with square pixels.
    """
    [hsr] = hsr_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=HSRB
    )
    [camera] = [sensor for sensor in hsr.all_sensors if type(sensor) is camera_type]
    angular_extent = camera.camera_model.angular_extent
    image_resolution = camera.camera_model.image_resolution

    assert math.tan(angular_extent.vertical_angle / 2) / math.tan(
        angular_extent.horizontal_angle / 2
    ) == pytest.approx(image_resolution.height / image_resolution.width, rel=1e-4)
