"""
Tests for the MuJoCo cameras a simulation builds for the cameras of its world.
"""

from __future__ import annotations

# %% imports

import logging
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

import mujoco
import numpy
import pytest
from typing_extensions import Iterator

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Point2Dimensional
from semantic_digital_twin.adapters.exceptions import SimulatedCameraNameTakenError
from semantic_digital_twin.adapters.multi_sim import (
    MujocoBuilder,
    MujocoCamera,
    MujocoSim,
    logger as multi_sim_logger,
)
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

from ...pytest_environment import runs_in_continuous_integration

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


@pytest.fixture
def camera_simulation(camera_facing_a_box: CameraFacingABox) -> Iterator[MujocoSim]:
    """
    A running simulation of the camera facing the cube.
    """
    simulation = MujocoSim(world=camera_facing_a_box.camera._world, headless=True)
    simulation.start_stepped_simulation()
    simulation.step_simulation(duration=timedelta(milliseconds=10))
    yield simulation
    simulation.stop_simulation()


def build(*, world: World, tmp_path: Path) -> MujocoBuilder:
    """
    :param world: The world to build.
    :param tmp_path: A folder for the built model.
    :return: The builder, after building ``world``.
    """
    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))
    return builder


def cameras_on_optical_frame(
    *, builder: MujocoBuilder, camera: Camera
) -> list[mujoco.MjsCamera]:
    """
    :param builder: A builder that has built the world of ``camera``.
    :param camera: A camera of that world.
    :return: The MuJoCo cameras the built model holds on the optical frame of ``camera``.
    """
    optical_frame_name = builder.element_names.element_name(entity=camera.root)
    return list(builder.spec.body(optical_frame_name).cameras)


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


# %% which cameras are built


@pytest.mark.parametrize(
    "camera_model",
    [SMALL_CAMERA, DISTORTED_CAMERA],
    ids=["without a calibration", "with lens distortion"],
)
def test_a_camera_of_the_world_is_built_on_its_optical_frame(
    camera_facing_a_box: CameraFacingABox, tmp_path: Path
) -> None:
    """
    The simulation of a world holds a MuJoCo camera for each camera of the world, named
    as its optical frame, without anyone adding it by hand; one with lens distortion is
    built without it.
    """
    camera = camera_facing_a_box.camera

    builder = build(world=camera._world, tmp_path=tmp_path)

    assert [
        mujoco_camera.name
        for mujoco_camera in cameras_on_optical_frame(builder=builder, camera=camera)
    ] == [camera.root.name.name]


def test_cameras_of_two_robots_of_one_model_are_told_apart(
    cameras_of_two_robots_of_one_model: list[Camera], tmp_path: Path
) -> None:
    """
    Two robots of one model have optical frames of one name, which the simulation tells
    apart; each camera is named as its optical frame is built, so the simulation can
    still be built.
    """
    cameras = cameras_of_two_robots_of_one_model

    builder = build(world=cameras[0]._world, tmp_path=tmp_path)

    for camera in cameras:
        assert [
            mujoco_camera.name
            for mujoco_camera in cameras_on_optical_frame(
                builder=builder, camera=camera
            )
        ] == [builder.element_names.element_name(entity=camera.root)]


@pytest.mark.parametrize("camera_model", [SMALL_CAMERA])
def test_a_camera_the_optical_frame_holds_already_is_not_built_twice(
    camera_facing_a_box: CameraFacingABox, tmp_path: Path
) -> None:
    """
    A second camera of the same name would keep the whole simulation from being built,
    so the frame keeps the one it carries.
    """
    camera = camera_facing_a_box.camera
    carried_camera = MujocoCamera(
        name=camera.root.name.name, body=camera.root, fovy=30.0
    )
    camera.root.add_simulator_property(simulator_property=carried_camera)

    builder = build(world=camera._world, tmp_path=tmp_path)

    assert [
        mujoco_camera.fovy
        for mujoco_camera in cameras_on_optical_frame(builder=builder, camera=camera)
    ] == [carried_camera.fovy]


@pytest.mark.parametrize("camera_model", [SMALL_CAMERA])
def test_a_camera_of_the_frames_name_elsewhere_is_not_taken_for_its_camera(
    camera_facing_a_box: CameraFacingABox, tmp_path: Path
) -> None:
    """
    A camera another body carries under the name of the optical frame would render that
    body's view under the frame's name, so the simulation is not built.
    """
    camera = camera_facing_a_box.camera
    world = camera._world
    world.root.add_simulator_property(
        simulator_property=MujocoCamera(name=camera.root.name.name, body=world.root)
    )

    with pytest.raises(SimulatedCameraNameTakenError):
        build(world=world, tmp_path=tmp_path)


@pytest.mark.parametrize(
    "camera_model, warnings",
    [(SMALL_CAMERA, 0), (DISTORTED_CAMERA, 1)],
    ids=["without lens distortion", "with lens distortion"],
)
def test_the_simulation_warns_of_a_camera_it_renders_without_its_lens_distortion(
    camera_facing_a_box: CameraFacingABox,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    warnings: int,
) -> None:
    """
    MuJoCo renders through an ideal pinhole, so building a camera with lens distortion
    warns that its images are rendered without it.
    """
    camera = camera_facing_a_box.camera

    with caplog.at_level(logging.WARNING, logger=multi_sim_logger.name):
        build(world=camera._world, tmp_path=tmp_path)

    assert (
        len(
            [
                record
                for record in caplog.records
                if record.name == multi_sim_logger.name
                and record.levelno == logging.WARNING
            ]
        )
        == warnings
    )


@pytest.mark.parametrize("camera_model", [SMALL_CAMERA])
def test_a_world_can_be_copied_after_its_simulation_is_built(
    camera_facing_a_box: CameraFacingABox, tmp_path: Path
) -> None:
    """
    Building the cameras of the world into its simulation leaves the world as it was, so
    a copy of it can still be made.
    """
    world = camera_facing_a_box.camera._world
    build(world=world, tmp_path=tmp_path)

    copied_world = deepcopy(world)

    assert [body.name for body in copied_world.bodies] == [
        body.name for body in world.bodies
    ]


def test_the_simulation_names_the_camera_it_built_for_each_camera(
    cameras_of_two_robots_of_one_model: list[Camera],
) -> None:
    """
    The name the simulation gives for a camera is the MuJoCo camera at that camera's
    optical frame, also for the second of two robots of one model.
    """
    cameras = cameras_of_two_robots_of_one_model

    simulation = MujocoSim(world=cameras[0]._world, headless=True)

    model = simulation.simulator._mj_model
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    for camera in cameras:
        numpy.testing.assert_allclose(
            data.camera(simulation.simulated_camera_name(camera=camera)).xpos,
            camera.root.global_transform.to_np()[:3, 3],
            atol=1e-9,
        )


# %% what a built camera renders


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
@pytest.mark.parametrize(
    "camera_model",
    [SMALL_CAMERA, LARGE_CAMERA, OFF_CENTER_CAMERA],
    ids=[
        "within the default offscreen framebuffer",
        "beyond it",
        "with an off-center principal point",
    ],
)
def test_built_camera_renders_what_the_pinhole_camera_sees(
    camera_facing_a_box: CameraFacingABox, camera_simulation: MujocoSim
) -> None:
    """
    The face of the cube that points at the camera covers the pixels the camera's
    pinhole model projects it to, so the image is neither turned, scaled nor shifted.
    """
    camera = camera_facing_a_box.camera
    resolution = camera.resolution
    depth = camera_simulation.simulator.capture_depth(
        camera_name=camera_simulation.simulated_camera_name(camera=camera),
        height=resolution.height,
        width=resolution.width,
    ).result
    half_edge = camera_facing_a_box.box_edge_length / 2
    box_left, box_right = (
        camera_facing_a_box.box_center[1] + half_edge,
        camera_facing_a_box.box_center[1] - half_edge,
    )
    box_top, box_bottom = (
        camera_facing_a_box.box_center[2] + half_edge,
        camera_facing_a_box.box_center[2] - half_edge,
    )
    face_distance = camera_facing_a_box.box_center[0] - half_edge
    camera_height = camera.root.global_transform.to_np()[2, 3]
    pinhole = camera.camera_model.to_pinhole()
    expected_columns = [
        float(pinhole.principal_point.x)
        - pinhole.focal_length_x * world_y / face_distance
        for world_y in (box_left, box_right)
    ]
    expected_rows = [
        float(pinhole.principal_point.y)
        - pinhole.focal_length_y * (world_z - camera_height) / face_distance
        for world_z in (box_top, box_bottom)
    ]

    rows, columns = numpy.nonzero(numpy.isclose(depth, face_distance, atol=1e-3))
    numpy.testing.assert_allclose(
        [columns.min(), columns.max() + 1], expected_columns, atol=1.0
    )
    numpy.testing.assert_allclose([rows.min(), rows.max() + 1], expected_rows, atol=1.0)
