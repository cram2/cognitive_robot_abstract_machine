"""
The camera models of robots whose description or datasheet gives their cameras, and the
default camera and camera heights of the HSR B.
"""

from __future__ import annotations

# %% Imports
import math
from dataclasses import dataclass
from enum import Enum, StrEnum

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
from semantic_digital_twin.robots.robot_parts import AbstractRobot, RobotCamera
from semantic_digital_twin.robots.tiago import TiagoCamera, TiagoMujocoCamera

if TYPE_CHECKING:
    from semantic_digital_twin.world import World


# %% Described cameras
class RobotWorldFixture(StrEnum):
    """
    The fixtures that build a world holding one robot, named for that robot.
    """

    HSRB = "hsr_world_copy"
    """
    A world holding the HSR B.
    """

    PR2 = "pr2_world_copy"
    """
    A world holding the PR2.
    """

    TIAGO = "_tiago_world_setup"
    """
    A world holding the Tiago, shared by all tests, so a test only reads it.
    """


@dataclass(kw_only=True)
class CameraDescription:
    """
    A robot camera together with the field of view and image that its robot's
    description or its datasheet gives it.
    """

    camera_type: type[RobotCamera]
    """
    The class of the camera.
    """

    robot_world: RobotWorldFixture
    """
    The fixture building a world with the robot that carries the camera.
    """

    horizontal_angle: float
    """
    Horizontal viewing angle in radians that the description or datasheet gives.
    """

    image_resolution: CameraResolution
    """
    Pixel dimensions of the image that the description or datasheet gives.
    """

    has_square_pixels: bool
    """
    Whether the vertical viewing angle follows from the horizontal one and the image, as
    the description derives it, rather than being given by a datasheet on its own.
    """


class DescribedCamera(Enum):
    """
    The cameras whose field of view and image a robot description or datasheet gives.
    """

    HSRB_HAND = CameraDescription(
        camera_type=HSRBHandCamera,
        robot_world=RobotWorldFixture.HSRB,
        horizontal_angle=2.0,
        image_resolution=CameraResolution(width=640, height=480),
        has_square_pixels=True,
    )
    """
    The wide-angle camera of the HSR B hand, as hsr_description gives it.
    """

    HSRB_HEAD_CENTER = CameraDescription(
        camera_type=HSRBHeadCenterCamera,
        robot_world=RobotWorldFixture.HSRB,
        horizontal_angle=2.0,
        image_resolution=CameraResolution(width=640, height=480),
        has_square_pixels=True,
    )
    """
    The wide-angle camera in the middle of the HSR B head, as hsr_description gives it.
    """

    HSRB_HEAD_LEFT = CameraDescription(
        camera_type=HSRBHeadLeftCamera,
        robot_world=RobotWorldFixture.HSRB,
        horizontal_angle=1.16763,
        image_resolution=CameraResolution(width=1280, height=960),
        has_square_pixels=True,
    )
    """
    The left stereo camera of the HSR B head, as hsr_description gives it.
    """

    HSRB_HEAD_RIGHT = CameraDescription(
        camera_type=HSRBHeadRightCamera,
        robot_world=RobotWorldFixture.HSRB,
        horizontal_angle=1.16763,
        image_resolution=CameraResolution(width=1280, height=960),
        has_square_pixels=True,
    )
    """
    The right stereo camera of the HSR B head, as hsr_description gives it.
    """

    HSRB_HEAD_RGBD = CameraDescription(
        camera_type=HSRBHeadRGBDCamera,
        robot_world=RobotWorldFixture.HSRB,
        horizontal_angle=1.01229,
        image_resolution=CameraResolution(width=640, height=480),
        has_square_pixels=True,
    )
    """
    The Xtion of the HSR B head with the 58 degrees of hsr_description's
    ``XtionFieldOfView``, which its Gazebo sensor widens to 60 degrees.
    """

    TIAGO_HEAD = CameraDescription(
        camera_type=TiagoCamera,
        robot_world=RobotWorldFixture.TIAGO,
        horizontal_angle=1.09956,
        image_resolution=CameraResolution(width=640, height=480),
        has_square_pixels=True,
    )
    """
    The head camera of the Tiago, as iai_tiago_description gives it.
    """

    PR2_KINECT = CameraDescription(
        camera_type=PR2KinectV1,
        robot_world=RobotWorldFixture.PR2,
        horizontal_angle=0.99483,
        image_resolution=CameraResolution(width=640, height=480),
        has_square_pixels=False,
    )
    """
    The Kinect of the PR2 with the 57 by 43 degrees and the color image of its
    datasheet.
    """


def find_camera(
    *,
    camera_type: type[RobotCamera],
    request: pytest.FixtureRequest,
    world_fixture: RobotWorldFixture,
) -> RobotCamera:
    """
    :return: The one camera of the given type that a robot in the fixture's world
        carries.
    """
    world: World = request.getfixturevalue(world_fixture)
    [camera] = [
        sensor
        for robot in world.get_semantic_annotations_by_type(
            semantic_annotation_type=AbstractRobot
        )
        for sensor in robot.all_sensors
        if type(sensor) is camera_type
    ]
    return camera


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
@pytest.mark.parametrize("described_camera", list(DescribedCamera))
def test_camera_has_field_of_view_and_image_of_its_description(
    described_camera: DescribedCamera, request: pytest.FixtureRequest
) -> None:
    """
    Each camera has the horizontal viewing angle and the image that its robot's
    description or its datasheet gives it.
    """
    description = described_camera.value
    camera = find_camera(
        camera_type=description.camera_type,
        request=request,
        world_fixture=description.robot_world,
    )
    camera_model = camera.camera_model

    assert (
        camera_model.angular_extent.horizontal_angle,
        camera_model.image_resolution,
    ) == (
        pytest.approx(description.horizontal_angle, abs=1e-5),
        description.image_resolution,
    )


@pytest.mark.parametrize(
    "described_camera",
    [
        described_camera
        for described_camera in DescribedCamera
        if described_camera.value.has_square_pixels
    ],
)
def test_viewing_angles_match_square_pixels_of_image(
    described_camera: DescribedCamera, request: pytest.FixtureRequest
) -> None:
    """
    The vertical viewing angle of each camera with square pixels follows from its
    horizontal one and the aspect ratio of its image.
    """
    description = described_camera.value
    camera = find_camera(
        camera_type=description.camera_type,
        request=request,
        world_fixture=description.robot_world,
    )
    angular_extent = camera.camera_model.angular_extent
    image_resolution = camera.camera_model.image_resolution

    assert math.tan(angular_extent.vertical_angle / 2) / math.tan(
        angular_extent.horizontal_angle / 2
    ) == pytest.approx(image_resolution.height / image_resolution.width, rel=1e-4)


def test_mujoco_camera_of_tiago_has_model_of_its_head_camera(
    mini_world: World, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    """
    The camera of the MuJoCo Tiago has the field of view and image of the Tiago head
    camera, as it is the same camera.
    """
    head_camera = find_camera(
        camera_type=TiagoCamera,
        request=request,
        world_fixture=RobotWorldFixture.TIAGO,
    )
    monkeypatch.setattr(
        mini_world,
        "get_body_in_branch_by_name",
        lambda *, branch_root, name: mini_world.root,
    )
    with mini_world.modify_world():
        mujoco_camera = (
            TiagoMujocoCamera.setup_default_configuration_in_world_below_robot_root(
                robot_root=mini_world.root
            )
        )

    assert (
        mujoco_camera.camera_model.angular_extent,
        mujoco_camera.camera_model.image_resolution,
    ) == (
        head_camera.camera_model.angular_extent,
        head_camera.camera_model.image_resolution,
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
