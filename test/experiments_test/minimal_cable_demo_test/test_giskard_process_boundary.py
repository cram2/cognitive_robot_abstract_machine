"""
The cable demonstrations against a standalone Giskard running in its own process, as
when ``daisy_standalone`` is launched next to them.
"""

from __future__ import annotations

import time
from datetime import timedelta
from importlib.resources import files
from pathlib import Path

import numpy
import pytest
from typing_extensions import Callable

from semantic_digital_twin.robots.daisy import DAiSy

pytest.importorskip("rclpy")
pytest.importorskip("superdex.physics")

from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from experiments.minimal_cable_demo.demo import MinimalCableDemonstration
from semantic_digital_twin.adapters.ros.tfwrapper import TFWrapper
from semantic_digital_twin.semantic_annotations.deformable_cable import DeformableCable

from ..real_stretch_demo_test.conftest import StandaloneControllerProcess

pytestmark = pytest.mark.skipif(
    not DAiSy.is_description_installed(), reason="DAiSy not installed"
)

# %% standalone Giskard process


@pytest.fixture()
def daisy_controller_process():
    """
    A standalone Giskard simulating DAiSy, running in its own process.
    """
    launcher = files("giskardpy").joinpath(
        "middleware/ros2/scripts/iai_robots/daisy/daisy_standalone.py"
    )
    with StandaloneControllerProcess(launcher_path=Path(str(launcher))) as controller:
        yield controller


def cables_in_giskard_once(
    *,
    controller: StandaloneControllerProcess,
    expected: Callable[[list[DeformableCable]], bool],
    timeout_seconds: float = 10.0,
) -> list[DeformableCable]:
    """
    Updates reach the Giskard process asynchronously, so wait for them to arrive.

    :param controller: The Giskard process.
    :param expected: Whether the cables of its world are as expected.
    :param timeout_seconds: How long to wait for them to be.
    :return: The cables of its world once they are as expected, or after the timeout.
    """
    deadline = time.monotonic() + timeout_seconds
    cables = controller.session.fetch_world().get_semantic_annotations_by_type(
        semantic_annotation_type=DeformableCable
    )
    while not expected(cables) and time.monotonic() < deadline:
        time.sleep(0.1)
        cables = controller.session.fetch_world().get_semantic_annotations_by_type(
            semantic_annotation_type=DeformableCable
        )
    return cables


def tf_positions_once(
    *,
    tf_wrapper: TFWrapper,
    root_frame: str,
    frames: list[str],
    expected: Callable[[numpy.ndarray], bool],
    timeout_seconds: float = 10.0,
) -> numpy.ndarray:
    """
    Tf arrives asynchronously, so wait for the expected positions to arrive.

    :param tf_wrapper: The listener to look the frames up with.
    :param root_frame: The frame to express the positions in.
    :param frames: The frames whose positions to look up.
    :param expected: Whether the positions, one row per frame, are as expected.
    :param timeout_seconds: How long to wait for them to be.
    :return: The positions once they are as expected, or after the timeout.
    """
    deadline = time.monotonic() + timeout_seconds
    while True:
        translations = [
            tf_wrapper.lookup_transform(
                target_frame=root_frame, source_frame=frame
            ).transform.translation
            for frame in frames
        ]
        positions = numpy.array(
            [
                [translation.x, translation.y, translation.z]
                for translation in translations
            ]
        )
        if expected(positions) or time.monotonic() >= deadline:
            return positions
        time.sleep(0.1)


# %% following a Giskard in another process


@pytest.fixture()
def demonstration_following_the_giskard_process(daisy_controller_process):
    """
    A demonstration following the Giskard process, with the arms homed through it, the
    cable laid and a started simulation in which the cable has settled for a moment.
    """
    demonstration = MinimalCableDemonstration(headless=True, uses_running_giskard=True)
    world, daisy = demonstration.create_world()
    demonstration.perform_kinematically(
        daisy=daisy, steps=[ParkArmsAction(arms=daisy.all_arms)]
    )
    cable = demonstration.lay_cable_on_the_table(world=world)
    simulation = demonstration.create_simulation(world=world)
    demonstration.let_the_cable_settle(
        simulation=simulation, duration=timedelta(seconds=0.2)
    )
    yield demonstration, cable, simulation
    demonstration.tear_down(simulation=simulation)


def test_the_cable_reaches_a_giskard_in_another_process_and_leaves_it_again(
    daisy_controller_process: StandaloneControllerProcess,
    demonstration_following_the_giskard_process,
):
    """
    After homing the arms through Giskard, the simulated robot's servos are commanded to
    where Giskard holds it; Giskard's own process holds the simulated cable where it
    lies, and no cable once the demonstration is torn down.
    """
    demonstration, cable, simulation = demonstration_following_the_giskard_process
    world = simulation.world
    [cable_in_giskard] = cables_in_giskard_once(
        controller=daisy_controller_process,
        expected=lambda cables: (
            len(cables) == 1
            and numpy.allclose(
                cables[0].centreline.corners, cable.centreline.corners, atol=1e-6
            )
        ),
    )
    set_points = simulation.synchronizer.servo_commands.position_set_points
    simulated_joint_set_points = {
        degree_of_freedom.name: set_points[degree_of_freedom.id]
        for connection in world.get_semantic_annotations_by_type(
            semantic_annotation_type=DAiSy
        )[0].connections
        for degree_of_freedom in connection.dofs
    }
    giskard_joint_positions = {
        name: demonstration.giskard_world.state.to_position_dict()[name]
        for name in simulated_joint_set_points
    }

    demonstration.tear_down(simulation=simulation)

    numpy.testing.assert_allclose(
        cable_in_giskard.centreline.corners, cable.centreline.corners, atol=1e-6
    )
    assert simulated_joint_set_points == pytest.approx(giskard_joint_positions)
    assert (
        cables_in_giskard_once(
            controller=daisy_controller_process, expected=lambda cables: cables == []
        )
        == []
    )


def test_tf_shows_the_simulated_robot_and_cable_where_the_simulation_has_them(
    daisy_controller_process: StandaloneControllerProcess,
    demonstration_following_the_giskard_process,
):
    """
    Under :attr:`MinimalCableDemonstration.simulated_frame_prefix`, tf holds the
    simulated cable's last node and DAiSy's left tool frame where the simulated world
    has them, relative to the root both trees share.
    """
    demonstration, cable, simulation = demonstration_following_the_giskard_process
    world = simulation.world
    [daisy] = world.get_semantic_annotations_by_type(semantic_annotation_type=DAiSy)
    frame_names = (
        demonstration.simulated_world_markers.tf_publisher.tf_model_callback.frame_names
    )
    tf_wrapper = TFWrapper(node=daisy_controller_process.session.node)
    bodies = [cable.node_bodies[-1], daisy.left_arm.end_effector.tool_frame]
    # tf is published on state changes, so step once while the listener is subscribed.
    demonstration.let_the_cable_settle(
        simulation=simulation, duration=demonstration.control_period
    )

    simulated_positions = numpy.array(
        [
            world.compute_forward_kinematics_np(root=world.root, tip=body)[:3, 3]
            for body in bodies
        ]
    )

    published_positions = tf_positions_once(
        tf_wrapper=tf_wrapper,
        root_frame=str(world.root.name),
        frames=[frame_names.assign(entity=body) for body in bodies],
        expected=lambda positions: numpy.allclose(
            positions, simulated_positions, atol=1e-6
        ),
    )

    numpy.testing.assert_allclose(published_positions, simulated_positions, atol=1e-6)
