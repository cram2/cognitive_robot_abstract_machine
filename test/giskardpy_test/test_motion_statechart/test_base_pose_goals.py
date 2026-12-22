"""
Tests for the goals putting the base of a robot at a pose, each built for a robot the
same way, and moving the base only along the floor and about the vertical.
"""

from __future__ import annotations

import numpy as np
import pytest

from cramph.composites import Parallel
from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.tasks.drive_tasks import (
    MobileBasePoseGoal,
    DifferentialDriveBaseGoal,
    HolonomicBaseGoal,
    BaseHeading,
    BaseOrientation,
    BasePosition,
    DrivenBaseGoal,
    DrivenBaseRotation,
)
from giskardpy.motion_statechart.exceptions import RobotWithoutMobileBaseError
from giskardpy.motion_statechart.tasks.align_planes import KeepHeldBodyUpright
from giskardpy.motion_statechart.graph_node import EndMotion
from giskardpy.motion_statechart.monitors.progress_monitors import StillProgressing
from giskardpy.motion_statechart.monitors.overwrite_state_monitors import SetOdometry
from semantic_digital_twin.robots.minimal_robot import MinimalRobot
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.robot_parts import MobileBase
from semantic_digital_twin.robots.stretch import Stretch
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.derivatives import Derivatives
from semantic_digital_twin.world_description.geometry import Cylinder
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body
from semantic_digital_twin.world import World

# %% building a goal for a robot


def _target(world: World) -> Pose3Dimensional:
    """
    :return: A pose for the base, away from the origin of `world` and turned.
    """
    return Pose3Dimensional.from_xyz_rpy(
        x=1, y=2, z=0, yaw=0.5, reference_frame=world.root
    )


def test_a_holonomic_base_goal_moves_the_root_of_the_robot(
    pr2_world_copy: World,
) -> None:
    robot = pr2_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=PR2
    )[0]
    target = _target(pr2_world_copy)

    goal = HolonomicBaseGoal.moving_base_of(
        robot=robot,
        goal_pose=target,
        position_threshold=0.05,
        orientation_threshold=0.1,
    )

    assert goal.mobile_base is robot.mobile_base
    assert goal.goal_pose is target
    assert goal.position_threshold == 0.05
    assert goal.orientation_threshold == 0.1


def test_a_differential_drive_goal_drives_the_drive_of_the_robot(
    stretch_world_copy: World,
) -> None:
    robot = stretch_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=Stretch
    )[0]
    target = _target(stretch_world_copy)

    goal = DifferentialDriveBaseGoal.moving_base_of(
        robot=robot,
        goal_pose=target,
        position_threshold=0.05,
        orientation_threshold=0.1,
    )

    assert goal.mobile_base is robot.mobile_base
    assert goal.goal_pose is target
    assert goal.position_threshold == 0.05
    assert goal.orientation_threshold == 0.1


@pytest.mark.parametrize("goal_type", [HolonomicBaseGoal, DifferentialDriveBaseGoal])
def test_a_drive_goal_cannot_move_a_robot_without_a_mobile_base(
    self_collision_bot_world: World, goal_type: type[MobileBasePoseGoal]
) -> None:
    robot = self_collision_bot_world.get_semantic_annotations_by_type(
        semantic_annotation_type=MinimalRobot
    )[0]

    with pytest.raises(RobotWithoutMobileBaseError) as raised:
        goal_type.moving_base_of(
            robot=robot,
            goal_pose=_target(self_collision_bot_world),
            position_threshold=0.05,
            orientation_threshold=0.05,
        )

    assert raised.value.robot is robot


def test_setting_the_odometry_writes_the_connection_above_the_robot(
    pr2_world_copy: World,
) -> None:
    robot = pr2_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=PR2
    )[0]
    target = _target(pr2_world_copy)

    goal = SetOdometry.moving_base_of(
        robot=robot,
        goal_pose=target,
        position_threshold=0.05,
        orientation_threshold=0.05,
    )

    assert goal.odom_connection is robot.root.parent_connection
    np.testing.assert_allclose(goal.base_pose.to_np(), target.to_np())
    assert goal.base_pose.reference_frame is target.reference_frame


# %% moving the base along the floor


def _compiled(world: World, goal: StatechartNode) -> StatechartExecutor:
    """
    :return: An executor with motion control, compiled with `goal` ending the motion.
    """
    executor = StatechartExecutor(
        context=StatechartContext(world=world), extensions=[MotionControl()]
    )
    statechart = Statechart(context=executor.context)
    statechart.add_node(node=goal)
    statechart.add_node(node=EndMotion.when_true(node=goal))
    executor.compile(statechart=statechart)
    return executor


def _equality_constraint_counts(goal: MobileBasePoseGoal) -> list[int]:
    """
    :return: How many equality constraints each task below `goal` writes, position
        tasks first.
    """
    tasks = [node for node in goal.descendants if isinstance(node, BasePosition)] + [
        node for node in goal.descendants if isinstance(node, DrivenBaseRotation)
    ]
    return [len(task.constraint_collection.equality_constraints) for task in tasks]


def test_a_holonomic_base_goal_constrains_only_x_y_and_yaw(
    cylinder_bot_world: World,
) -> None:
    robot = cylinder_bot_world.get_semantic_annotations_by_type(
        semantic_annotation_type=MinimalRobot
    )[0]
    goal = HolonomicBaseGoal.moving_base_of(
        robot=robot,
        goal_pose=_target(cylinder_bot_world),
        position_threshold=0.01,
        orientation_threshold=0.01,
    )

    _compiled(cylinder_bot_world, goal)

    assert _equality_constraint_counts(goal) == [2, 1]


def test_a_differential_drive_goal_constrains_only_x_y_and_yaw(
    cylinder_bot_diff_world: World,
) -> None:
    goal = DifferentialDriveBaseGoal(
        mobile_base=cylinder_bot_diff_world.get_semantic_annotations_by_type(
            semantic_annotation_type=MobileBase
        )[0],
        goal_pose=_target(cylinder_bot_diff_world),
    )

    _compiled(cylinder_bot_diff_world, goal)

    assert _equality_constraint_counts(goal) == [2, 1, 1, 1]


@pytest.mark.parametrize(
    "goal_type, world_fixture",
    [
        (HolonomicBaseGoal, "cylinder_bot_world"),
        (DifferentialDriveBaseGoal, "cylinder_bot_diff_world"),
    ],
)
@pytest.mark.parametrize("height", [0.3, -4.0])
def test_a_base_goal_reaches_the_pose_on_the_floor_below_or_above_its_target(
    request: pytest.FixtureRequest,
    goal_type: type[DrivenBaseGoal],
    world_fixture: str,
    height: float,
) -> None:
    """
    A target above or below the floor or tilted, such as one on another level of the
    building, is reached once the base stands below or above it facing its way, which
    the base can do without lifting or tilting.
    """
    world: World = request.getfixturevalue(world_fixture)
    robot = world.get_semantic_annotations_by_type(
        semantic_annotation_type=MinimalRobot
    )[0]
    target = Pose3Dimensional.from_xyz_rpy(
        x=1,
        y=-0.5,
        z=height,
        roll=0.2,
        pitch=-0.1,
        yaw=2.0,
        reference_frame=world.root,
    )
    goal = goal_type.moving_base_of(
        robot=robot,
        goal_pose=target,
        position_threshold=0.01,
        orientation_threshold=0.01,
    )
    executor = _compiled(world, goal)

    executor.tick_until_end()

    base_pose = robot.root.global_pose
    np.testing.assert_allclose(
        [float(base_pose.x), float(base_pose.y), float(base_pose.yaw)],
        [float(target.x), float(target.y), float(target.yaw)],
        atol=0.01,
    )


# %% turning the base


def _turned_angles_from_rest(
    world: World, *, yaws: list[float], cruise_velocity: float = 0.05
) -> list[np.ndarray]:
    """
    Turns the base of the robot in ``world`` on the spot towards each of ``yaws``, each
    time starting from the state ``world`` is in when called.

    :param yaws: How far each goal is turned away from the current orientation of the
        base.
    :param cruise_velocity: The cruise velocity of the turns in rad/s, far enough below
        the velocity limit of the drive that the limit does not set the speed.
    :return: For every turn, the angle the base has turned after every control cycle.
    """
    base = world.get_semantic_annotations_by_type(
        semantic_annotation_type=MinimalRobot
    )[0].root
    derivatives = Derivatives.range(start=Derivatives.position, stop=Derivatives.jerk)
    initial_state = {
        derivative: world.state.get_derivative(derivative=derivative).copy()
        for derivative in derivatives
    }
    turned_angles = []
    for yaw in yaws:
        for derivative in derivatives:
            world.state.set_derivative(
                derivative=derivative, new_state=initial_state[derivative]
            )
        world.notify_state_change()
        turn = BaseOrientation(
            driven_body=base,
            goal_pose=Pose3Dimensional.from_xyz_rpy(
                yaw=yaw, reference_frame=world.root
            ),
            parent_T_goal_reference_frame=HomogeneousTransformationMatrix3Dimensional(),
            cruise_angular_velocity=cruise_velocity,
        )
        executor = _compiled(world, turn)
        base_yaws = [float(base.global_pose.yaw)]
        while not executor.statechart.is_ended():
            executor.tick()
            base_yaws.append(float(base.global_pose.yaw))
        unwrapped_yaws = np.unwrap(base_yaws)
        turned_angles.append(np.abs(unwrapped_yaws - unwrapped_yaws[0]))
    return turned_angles


def test_a_base_turns_as_fast_towards_a_far_away_yaw_as_towards_a_close_one(
    cylinder_bot_world: World, orientation_speed_ratio_tolerance: float
) -> None:
    """
    The angular speed towards a yaw goal is set by its cruise velocity, not by how far
    away the goal is.
    """
    peak_speeds = [
        np.max(np.diff(turned_angles))
        for turned_angles in _turned_angles_from_rest(
            cylinder_bot_world, yaws=[np.radians(30), np.radians(150)]
        )
    ]

    assert peak_speeds[1] <= orientation_speed_ratio_tolerance * peak_speeds[0]


def test_a_base_starts_turning_half_a_turn_as_fast_as_a_quarter_turn(
    cylinder_bot_world: World,
) -> None:
    """
    A yaw goal half a turn away is approached at the cruise velocity from the start,
    although the shorter way round is about to change sides there.
    """
    cycles_turned = 20
    quarter_turn, half_turn = _turned_angles_from_rest(
        cylinder_bot_world, yaws=[np.pi / 2, np.pi]
    )

    assert half_turn[cycles_turned] == pytest.approx(
        quarter_turn[cycles_turned], rel=0.01
    )


# %% heading for a position


def _base_pose_after_heading_for(
    world: World, *, x: float, y: float
) -> Pose3Dimensional:
    """
    Turns the base the drive of the mobile base in ``world`` carries towards a position
    on the floor, from where it stands at rest, until the heading task ends.

    :param x: The x-coordinate of the position, relative to the root of ``world``.
    :param y: The y-coordinate of the position, relative to the root of ``world``.
    :return: The pose of the base once the task ended.
    """
    base = world.get_semantic_annotations_by_type(semantic_annotation_type=MobileBase)[
        0
    ].drive.child
    heading = BaseHeading(
        driven_body=base,
        goal_pose=Pose3Dimensional.from_xyz_rpy(x=x, y=y, reference_frame=world.root),
        parent_T_goal_reference_frame=HomogeneousTransformationMatrix3Dimensional(),
    )
    _compiled(world, heading).tick_until_end()
    return base.global_pose


def test_a_base_driven_a_little_past_the_position_it_heads_for_keeps_its_heading(
    cylinder_bot_diff_world: World,
) -> None:
    """
    A base within the orientation threshold of the position it heads for, as after driving
    a little past it, keeps facing the way it does instead of turning round.
    """
    base_pose = _base_pose_after_heading_for(
        cylinder_bot_diff_world, x=-BaseHeading.orientation_threshold / 2, y=0
    )

    assert float(base_pose.yaw) == pytest.approx(0, abs=BaseHeading.threshold)


def _hold_a_tilted_cup(world: World, *, robot: Stretch) -> None:
    """
    Fixes a cup to the tool frame of the arm of ``robot`` in ``world``, its z-axis
    tilted away from the vertical.
    """
    tool_frame = robot.all_arms[0].end_effector.tool_frame
    shapes = ShapeCollection(shapes=[Cylinder(width=0.08, height=0.07)])
    cup = Body(name=PrefixedName(name="held_cup"), collision=shapes, visual=shapes)
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=cup)
        world.add_connection(
            connection=FixedConnection(
                parent=tool_frame,
                child=cup,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    roll=0.4, pitch=0.3, reference_frame=tool_frame
                ),
            )
        )


def test_a_differential_drive_turning_a_held_cup_upright_keeps_approaching_its_goal(
    stretch_world_copy: World,
) -> None:
    """
    A differential drive whose base also turns to set a held cup upright steers back
    towards a goal ahead of it and arrives, instead of spiralling round it until it no
    longer counts as progressing.
    """
    robot = stretch_world_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=Stretch
    )[0]
    _hold_a_tilted_cup(stretch_world_copy, robot=robot)
    target = robot.mobile_base.pose_facing(
        heading=Pose3Dimensional.from_xyz_rpy(
            x=0.3, reference_frame=stretch_world_copy.root
        )
    )
    drive = DifferentialDriveBaseGoal.moving_base_of(
        robot=robot,
        goal_pose=target,
        position_threshold=DifferentialDriveBaseGoal.position_threshold,
        orientation_threshold=DifferentialDriveBaseGoal.orientation_threshold,
    )
    carry = Parallel(
        nodes=[
            drive,
            KeepHeldBodyUpright(
                root_link=stretch_world_copy.root,
                end_effector=robot.all_arms[0].end_effector,
            ),
        ]
    )
    executor = StatechartExecutor(
        context=StatechartContext(world=stretch_world_copy),
        extensions=[MotionControl()],
    )
    statechart = Statechart(context=executor.context)
    progressing = StillProgressing(monitored_node=drive)
    statechart.add_nodes(nodes=[carry, progressing])
    statechart.add_node(node=EndMotion.when_true(node=carry))
    statechart.add_node(node=progressing.cancel_motion())
    executor.compile(statechart=statechart)

    executor.tick_until_end()

    assert (
        float((target.position - robot.root.global_pose.position).norm())
        <= drive.position_threshold
    )
