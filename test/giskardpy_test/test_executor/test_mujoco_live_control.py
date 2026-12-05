"""
Giskard's own control loop driving a physically simulated Tracy live: each control
cycle's command becomes the servos' set point through the world state, and the physics
steps in lockstep between cycles.

Skipped where Tracy's description is not installed.
"""

from __future__ import annotations

from datetime import timedelta

import numpy
import pytest

from ...pytest_environment import runs_in_continuous_integration

from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor, SteppedSimulationPacer
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPosition
from giskardpy.qp.qp_controller_config import QPControllerConfig
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.datastructures.definitions import StaticJointState
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.robots.tracy import Tracy
from krrood_spatial_math.spatial_types import Point3Dimensional
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain

pytestmark = [
    pytest.mark.skipif(
        not Tracy.is_description_installed(),
        reason="iai_tracy_description is not installed",
    ),
    pytest.mark.skipif(
        not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
    ),
]


@pytest.fixture
def parked_tracy() -> Tracy:
    world = World()
    with world.modify_world():
        world.add_kinematic_structure_entity(
            kinematic_structure_entity=Body(name=PrefixedName(name="floor"))
        )
    robot = RobotSpecification(semantic_annotation_type=Tracy).spawn(world=world)
    for arm in robot.all_arms:
        arm.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
            world=world
        )
    world.notify_state_change()
    return robot


def test_the_simulated_arm_reaches_the_pose_giskard_commands_live(parked_tracy):
    """
    A goal ticked by Giskard against the world is reached by the arm in the physics, not
    merely in the world's own belief: every cycle's command is handed to the servos as
    their set point and the physics steps in between.
    """
    control_frequency = 50
    tick_limit = 500
    tracking_tolerance = 0.02
    world = parked_tracy._world
    tool_frame = parked_tracy.left_arm.end_effector.tool_frame
    start = world.compute_forward_kinematics_np(root=world.root, tip=tool_frame)[:3, 3]
    goal_point = Point3Dimensional(
        start[0], start[1], start[2] + 0.15, reference_frame=world.root
    )
    reach = CartesianPosition(
        name="reach",
        kinematic_chain=KinematicChain(root=world.root, tip=tool_frame),
        goal_point=goal_point,
    )
    controller_config = QPControllerConfig(target_frequency=control_frequency)

    simulation = MujocoSim(world=world, headless=True)
    simulation.start_stepped_simulation()
    try:
        executor = StatechartExecutor(
            context=StatechartContext(world=world),
            pacer=SteppedSimulationPacer(simulation=simulation),
            extensions=[MotionControl(qp_controller_config=controller_config)],
        )
        motion_statechart = Statechart(context=executor.context)
        motion_statechart.add_nodes(nodes=[reach, EndMotion.when_true(node=reach)])
        executor.compile(statechart=motion_statechart)
        executor.tick_until_end(timeout=tick_limit)
        simulation.step_simulation(duration=timedelta(seconds=1))
        simulated = numpy.array(
            simulation.simulator.get_body_position(
                body_name=tool_frame.name.name
            ).result
        )
    finally:
        simulation.stop_simulation()

    assert motion_statechart.is_ended()
    assert numpy.linalg.norm(simulated - goal_point.to_np()[:3]) <= tracking_tolerance
