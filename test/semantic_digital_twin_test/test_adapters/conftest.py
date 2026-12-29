"""
The cameras and the scenes the tests of the MuJoCo cameras look at.
"""

from __future__ import annotations

# %% imports

from dataclasses import dataclass

import numpy
import pytest

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Point2Dimensional
from semantic_digital_twin.datastructures.camera_model import (
    CameraModel,
    FieldOfViewCameraModel,
    PinholeCameraModel,
    PlumbBobCameraDistortion,
)
from semantic_digital_twin.datastructures.camera_resolution import CameraResolution
from semantic_digital_twin.datastructures.field_of_view import FieldOfView
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.robot_parts import Camera, RobotCamera
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Scale
from semantic_digital_twin.world_description.world_entity import Body

# %% camera models

FIELD_OF_VIEW = FieldOfView(horizontal_angle=0.99483, vertical_angle=0.75049)
"""
The field of view of the cameras without a calibration, about 57 by 43 degrees.
"""

SMALL_CAMERA = FieldOfViewCameraModel(
    angular_extent=FIELD_OF_VIEW,
    image_resolution=CameraResolution(width=160, height=120),
)
"""
A camera whose image fits MuJoCo's default offscreen framebuffer.
"""

LARGE_CAMERA = FieldOfViewCameraModel(
    angular_extent=FIELD_OF_VIEW,
    image_resolution=CameraResolution(width=1024, height=768),
)
"""
A camera whose image is larger than MuJoCo's default offscreen framebuffer.
"""

OFF_CENTER_CAMERA = PinholeCameraModel(
    image_resolution=CameraResolution(width=160, height=120),
    focal_length_x=140.0,
    focal_length_y=130.0,
    principal_point=Point2Dimensional(x=60.0, y=70.0),
)
"""
A calibrated camera whose principal point lies left of and below the image center.
"""

DISTORTED_CAMERA = PinholeCameraModel(
    image_resolution=CameraResolution(width=160, height=120),
    focal_length_x=140.0,
    focal_length_y=140.0,
    principal_point=Point2Dimensional(x=80.0, y=60.0),
    distortion=PlumbBobCameraDistortion(radial_coefficient_1=-0.2),
)
"""
A calibrated camera with lens distortion, which MuJoCo cannot render.
"""

# %% a camera looking at a box


@dataclass(kw_only=True)
class CameraFacingABox:
    """
    A camera one meter above the world origin, looking along world x at a cube that
    floats above and to the left of its optical axis.
    """

    camera: Camera
    """
    The camera, rooted at its optical frame.
    """

    box_center: numpy.ndarray
    """
    The center of the cube in the world.
    """

    box_edge_length: float
    """
    The edge length of the cube.
    """


def add_camera(
    *, world: World, mounting_body: Body, camera_model: CameraModel
) -> Camera:
    """
    :param world: The world to add the camera to.
    :param mounting_body: The body of ``world`` the camera is mounted one meter above,
        looking along its x axis.
    :param camera_model: The projection of the camera.
    :return: The camera, rooted at an optical frame of its own and known to ``world``.
    """
    optical_frame = RobotCamera.create_optical_body(
        mounting_body=mounting_body,
        parent_T_optical=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            z=1.0, roll=-numpy.pi / 2, yaw=-numpy.pi / 2
        ),
    )
    camera = Camera(
        name=PrefixedName(
            name="camera", prefix=optical_frame.name.prefix or "camera_test"
        ),
        root=optical_frame,
        camera_model=camera_model,
    )
    with world.modify_world():
        world.add_semantic_annotation(semantic_annotation=camera)
    return camera


@pytest.fixture
def camera_facing_a_box(camera_model: CameraModel) -> CameraFacingABox:
    """
    A camera facing a cube offset from its optical axis.
    """
    world = World.create_with_root_body()
    box_center = numpy.array([2.0, 0.5, 1.3])
    box_edge_length = 0.4
    BodySpecification.box(
        name="box",
        scale=Scale(x=box_edge_length, y=box_edge_length, z=box_edge_length),
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=box_center[0], y=box_center[1], z=box_center[2]
        ),
    ).spawn(world=world)
    camera = add_camera(
        world=world, mounting_body=world.root, camera_model=camera_model
    )
    return CameraFacingABox(
        camera=camera, box_center=box_center, box_edge_length=box_edge_length
    )


# %% the cameras of two robots


@pytest.fixture
def cameras_of_two_robots_of_one_model() -> list[Camera]:
    """
    The cameras of two robots of one model, whose optical frames share their name, half
    a meter to either side of the world origin.
    """
    world = World.create_with_root_body()
    heads = [
        Body(name=PrefixedName(name="head", prefix=robot)) for robot in ("one", "two")
    ]
    with world.modify_world():
        for head, sideways in zip(heads, (-0.5, 0.5)):
            world.add_connection(
                connection=FixedConnection(
                    parent=world.root,
                    child=head,
                    parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        y=sideways
                    ),
                )
            )
    return [
        add_camera(world=world, mounting_body=head, camera_model=SMALL_CAMERA)
        for head in heads
    ]
