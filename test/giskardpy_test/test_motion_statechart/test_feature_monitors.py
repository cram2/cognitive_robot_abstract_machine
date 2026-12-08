"""
Tests of the monitors that observe a geometric relation between a feature on the gripper
and one on the robot's base, each run while a task establishes it.
"""

from __future__ import annotations

from math import radians

from cramph.data_types import ObservationStateValue
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.monitors.feature_monitors import (
    HeightMonitor,
    PerpendicularMonitor,
    DistanceMonitor,
    AngleMonitor,
)
from cramph.statechart import Statechart
from giskardpy.motion_statechart.tasks.feature_functions import (
    HeightGoal,
    DistanceGoal,
    AngleGoal,
    AlignPerpendicular,
)
from krrood_spatial_math.spatial_types import (
    Point3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.world import World
from giskardpy.motion_control import MotionControl
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain


def _create_executor(world: World) -> StatechartExecutor:
    """
    :return: An executor with motion control acting in `world`.
    """
    return StatechartExecutor(
        context=StatechartContext(world=world), extensions=[MotionControl()]
    )


def _run(executor: StatechartExecutor, statechart: Statechart) -> None:
    """
    Compiles `statechart` with `executor` and ticks it until it ends.
    """
    executor.compile(statechart=statechart)
    executor.tick_until_end()


def test_height_monitor(pr2_world_state_reset: World):
    """
    A height monitor observes true once the gripper's point is between its limits above
    the reference point.
    """
    tip = pr2_world_state_reset.get_kinematic_structure_entity_by_name(
        name="r_gripper_tool_frame"
    )
    root = pr2_world_state_reset.get_kinematic_structure_entity_by_name(
        name="base_footprint"
    )
    tip_point = Point3Dimensional(0, 0, 0, reference_frame=tip)
    reference_point = Point3Dimensional(0, 0, 0, reference_frame=root)
    lower_limit, upper_limit = 0.3, 0.5

    executor = _create_executor(pr2_world_state_reset)
    statechart = Statechart(context=executor.context)
    drive = HeightGoal(
        kinematic_chain=KinematicChain(root=root, tip=tip),
        tip_point=tip_point,
        reference_point=reference_point,
        lower_limit=lower_limit,
        upper_limit=upper_limit,
    )
    monitor = HeightMonitor(
        kinematic_chain=KinematicChain(root=root, tip=tip),
        tip_point=tip_point,
        reference_point=reference_point,
        lower_limit=lower_limit,
        upper_limit=upper_limit,
    )
    statechart.add_nodes(nodes=[drive, monitor])
    statechart.add_node(node=EndMotion.when_true(node=monitor))

    _run(executor, statechart)

    assert monitor.observation_state == ObservationStateValue.TRUE


def test_distance_monitor(pr2_world_state_reset: World):
    """
    A distance monitor observes true once the gripper's point is between its limits away
    from the reference point.
    """
    tip = pr2_world_state_reset.get_kinematic_structure_entity_by_name(
        name="r_gripper_tool_frame"
    )
    root = pr2_world_state_reset.get_kinematic_structure_entity_by_name(
        name="base_footprint"
    )
    tip_point = Point3Dimensional(0, 0, 0, reference_frame=tip)
    reference_point = Point3Dimensional(0, 0, 0, reference_frame=root)
    lower_limit, upper_limit = 0.4, 0.6

    executor = _create_executor(pr2_world_state_reset)
    statechart = Statechart(context=executor.context)
    drive = DistanceGoal(
        kinematic_chain=KinematicChain(root=root, tip=tip),
        tip_point=tip_point,
        reference_point=reference_point,
        lower_limit=lower_limit,
        upper_limit=upper_limit,
    )
    monitor = DistanceMonitor(
        kinematic_chain=KinematicChain(root=root, tip=tip),
        tip_point=tip_point,
        reference_point=reference_point,
        lower_limit=lower_limit,
        upper_limit=upper_limit,
    )
    statechart.add_nodes(nodes=[drive, monitor])
    statechart.add_node(node=EndMotion.when_true(node=monitor))

    _run(executor, statechart)

    assert monitor.observation_state == ObservationStateValue.TRUE


def test_angle_monitor(pr2_world_state_reset: World):
    """
    An angle monitor observes true once the angle between the gripper's vector and the
    reference vector is between its limits.
    """
    tip = pr2_world_state_reset.get_kinematic_structure_entity_by_name(
        name="r_gripper_tool_frame"
    )
    root = pr2_world_state_reset.get_kinematic_structure_entity_by_name(
        name="odom_combined"
    )
    tip_vector = Vector3Dimensional.Y(reference_frame=tip)
    reference_vector = Vector3Dimensional.X(reference_frame=root)
    lower_angle, upper_angle = radians(30), radians(32)

    executor = _create_executor(pr2_world_state_reset)
    statechart = Statechart(context=executor.context)
    drive = AngleGoal(
        kinematic_chain=KinematicChain(root=root, tip=tip),
        tip_vector=tip_vector,
        reference_vector=reference_vector,
        lower_angle=lower_angle,
        upper_angle=upper_angle,
    )
    monitor = AngleMonitor(
        kinematic_chain=KinematicChain(root=root, tip=tip),
        tip_vector=tip_vector,
        reference_vector=reference_vector,
        lower_angle=lower_angle,
        upper_angle=upper_angle,
    )
    statechart.add_nodes(nodes=[drive, monitor])
    statechart.add_node(node=EndMotion.when_true(node=monitor))

    _run(executor, statechart)

    assert monitor.observation_state == ObservationStateValue.TRUE


def test_perpendicular_monitor(pr2_world_state_reset: World):
    """
    A perpendicular monitor observes true once the gripper's normal stands at a right
    angle to the reference normal.
    """
    tip = pr2_world_state_reset.get_kinematic_structure_entity_by_name(
        name="r_gripper_tool_frame"
    )
    root = pr2_world_state_reset.get_kinematic_structure_entity_by_name(
        name="odom_combined"
    )
    tip_normal = Vector3Dimensional.X(reference_frame=tip)
    reference_normal = Vector3Dimensional.X(reference_frame=root)

    executor = _create_executor(pr2_world_state_reset)
    statechart = Statechart(context=executor.context)
    drive = AlignPerpendicular(
        kinematic_chain=KinematicChain(root=root, tip=tip),
        tip_normal=tip_normal,
        reference_normal=reference_normal,
    )
    monitor = PerpendicularMonitor(
        kinematic_chain=KinematicChain(root=root, tip=tip),
        tip_normal=tip_normal,
        reference_normal=reference_normal,
    )
    statechart.add_nodes(nodes=[drive, monitor])
    statechart.add_node(node=EndMotion.when_true(node=monitor))

    _run(executor, statechart)

    assert monitor.observation_state == ObservationStateValue.TRUE
