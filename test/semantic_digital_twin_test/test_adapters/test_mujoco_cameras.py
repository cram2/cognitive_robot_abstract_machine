"""
Tests for the MuJoCo cameras a simulation builds for the cameras of its world.
"""

from __future__ import annotations

# %% imports

import logging
from copy import deepcopy
from datetime import timedelta
from pathlib import Path

import mujoco
import numpy
import pytest
from typing_extensions import Iterator

from semantic_digital_twin.adapters.exceptions import SimulatedCameraNameTakenError
from semantic_digital_twin.adapters.multi_sim import (
    MujocoBuilder,
    MujocoCamera,
    MujocoSim,
    logger as multi_sim_logger,
)
from semantic_digital_twin.robots.robot_parts import Camera
from semantic_digital_twin.world import World

from ...pytest_environment import runs_in_continuous_integration
from .conftest import (
    DISTORTED_CAMERA,
    LARGE_CAMERA,
    OFF_CENTER_CAMERA,
    SMALL_CAMERA,
    CameraFacingABox,
)

# %% simulations and built models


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
