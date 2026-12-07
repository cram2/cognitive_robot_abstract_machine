"""
The camera models of robots whose description or datasheet gives their cameras, and the
default camera and camera heights of the HSR B.
"""

from __future__ import annotations

# %% Imports
import math

import pytest
from typing_extensions import TYPE_CHECKING

from semantic_digital_twin.datastructures.camera_resolution import CameraResolution
from semantic_digital_twin.robots.hsrb import (
    HSRB,
    HSRBJoint,
    HSRBHandCamera,
    HSRBHeadCenterCamera,
    HSRBHeadLeftCamera,
    HSRBHeadRightCamera,
    HSRBHeadRGBDCamera,
)
from semantic_digital_twin.robots.pr2 import PR2KinectV1
from semantic_digital_twin.robots.robot_parts import RobotCamera
from semantic_digital_twin.robots.tiago import TiagoCamera, TiagoMujocoCamera

if TYPE_CHECKING:
    from semantic_digital_twin.world import World


# %% Cameras without a robot
def mount_camera_on_root(
    *,
    camera_type: type[RobotCamera],
    world: World,
    monkeypatch: pytest.MonkeyPatch,
) -> RobotCamera:
    """
    :return: A camera of the given type in its default configuration, mounted on the
        root of the world in place of the body its robot would carry it on.
    """
    monkeypatch.setattr(
        world,
        "get_body_in_branch_by_name",
        lambda *, branch_root, name: world.root,
    )
    with world.modify_world():
        return camera_type.setup_default_configuration_in_world_below_robot_root(
            robot_root=world.root
        )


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
    camera = mount_camera_on_root(
        camera_type=camera_type, world=mini_world, monkeypatch=monkeypatch
    )
    angular_extent = camera.camera_model.angular_extent
    image_resolution = camera.camera_model.image_resolution

    assert math.tan(angular_extent.vertical_angle / 2) / math.tan(
        angular_extent.horizontal_angle / 2
    ) == pytest.approx(image_resolution.height / image_resolution.width, rel=1e-4)


def test_kinect_of_pr2_takes_color_images_of_its_datasheet(
    mini_world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The Kinect of the PR2 takes the 640 by 480 color images that its datasheet and
    iai_pr2_description give it.
    """
    camera = mount_camera_on_root(
        camera_type=PR2KinectV1, world=mini_world, monkeypatch=monkeypatch
    )

    assert camera.camera_model.image_resolution == CameraResolution(
        width=640, height=480
    )


# %% Camera heights
@pytest.mark.parametrize(
    "camera_type",
    [
        HSRBHeadCenterCamera,
        HSRBHeadLeftCamera,
        HSRBHeadRightCamera,
        HSRBHeadRGBDCamera,
    ],
)
def test_head_camera_heights_span_the_torso_lift_of_hsrb(
    camera_type: type[RobotCamera], hsr_world_copy: World
) -> None:
    """
    Each head camera of the HSR B is at its minimal height above the floor with the
    torso lowered and at its maximal height with the torso raised, looking straight
    ahead.
    """
    [hsr] = hsr_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=HSRB
    )
    [camera] = [sensor for sensor in hsr.all_sensors if type(sensor) is camera_type]
    arm_lift = hsr_world_copy.get_connection_by_name(name=HSRBJoint.ARM_LIFT)
    heights = []
    for lift_position in (
        arm_lift.dof.limits.lower.position,
        arm_lift.dof.limits.upper.position,
    ):
        arm_lift.position = lift_position
        heights.append(camera.root.global_pose.to_np()[2, 3])

    assert [camera.minimal_height, camera.maximal_height] == pytest.approx(
        heights, abs=1e-3
    )
