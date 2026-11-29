"""
Tests of the Franka Mobile FR3 Duo annotation against Franka's own description: its
parts, its postures, its limits and collision rules, and plans moving it in a kinematic
simulation.
"""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.plan_transformations import LetOnlyTheObjectTouchTheGripper
from coraplex.robot_plans.actions.core.robot_body import (
    MoveManipulatorAction,
    ParkArmsAction,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix,
    Pose,
)
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.datastructures.definitions import (
    GripperState,
    StaticJointState,
    TorsoState,
)
from semantic_digital_twin.robots.franka_mobile_fr3_duo import (
    FrankaMobileFR3Duo,
    FrankaMobileFR3DuoArmBody,
    FrankaMobileFR3DuoBody,
    FrankaMobileFR3DuoGripper,
    FrankaMobileFR3DuoJoint,
    FrankaMobileFR3DuoLeftArm,
    FrankaMobileFR3DuoMobileBase,
    FrankaMobileFR3DuoPassiveJoint,
    FrankaMobileFR3DuoRightArm,
    FrankaMobileFR3DuoSide,
    FrankaMobileFR3DuoTorso,
)
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_parts import MobileBase, RobotCamera
from semantic_digital_twin.semantic_annotations.semantic_annotations import Statue
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.world_description.geometry import Scale
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    ActiveConnection,
    ActiveConnection1DOF,
    OmniDrive,
)
from krrood.utils import get_generic_type_parameters

from ...plan_running import robot_extensions, run_plan

ARM_JOINT_COUNT = 7
"""
How many joints one FR3 arm has.
"""

REACH_TOLERANCE = 0.01
"""
How close, in metres, a reached tool frame has to come to its goal.
"""

PARK_TOLERANCE = 0.02
"""
How close, in radians, a parked joint has to come to its park position.
"""

CUBE_EDGE = 0.05
"""
The edge of the cube a hand picks off the table, in metres.
"""

TABLE_HEIGHT = 0.75
"""
The height of the table the cube stands on, in metres.
"""

TABLE_FRONT_EDGE = 0.70
"""
How far in front of the robot the table's front edge stands, in metres: just clear of
the parked arms.
"""

# %% fixtures


@pytest.fixture(scope="module")
def description_world() -> World:
    """
    The world parsed once from the robot's description, without annotation.
    """
    if not FrankaMobileFR3Duo.is_description_installed():
        pytest.skip("franka_description is not installed")
    return URDFParser.from_file(FrankaMobileFR3Duo.get_ros_file_path()).create_world()


@pytest.fixture(scope="module")
def spawned_world() -> World:
    """
    A world holding the robot on its drive, parsed once for the module.
    """
    if not FrankaMobileFR3Duo.is_description_installed():
        pytest.skip("franka_description is not installed")
    world = World.create_with_root_body("map")
    RobotSpecification(semantic_annotation_type=FrankaMobileFR3Duo).spawn(world)
    return world


@pytest.fixture
def robot(spawned_world: World) -> FrankaMobileFR3Duo:
    """
    The robot in a copy of the spawned world of its own.
    """
    world = deepcopy(spawned_world)
    [robot] = world.get_semantic_annotations_by_type(FrankaMobileFR3Duo)
    return robot


def position_of(world: World, joint: FrankaMobileFR3DuoJoint) -> float:
    """
    :return: The current position of the connection named `joint`.
    """
    return float(world.get_connection_by_name(joint).position)


def tool_frame_position(robot: FrankaMobileFR3Duo, arm) -> np.ndarray:
    """
    :return: Where the tool frame of `arm`'s gripper stands, in the world's root frame.
    """
    world = robot._world
    return world.compute_forward_kinematics_np(world.root, arm.end_effector.tool_frame)[
        :3, 3
    ]


# %% the description


def test_joint_enum_names_exactly_the_commandable_connections(
    description_world: World,
):
    """
    The arms, the fingers and the spine are what a controller commands; the wheels,
    casters and the rocker arm of the base roll and swing passively.
    """
    actuated = {
        connection.name.name
        for connection in description_world.connections
        if isinstance(connection, ActiveConnection)
    }

    assert {joint.value for joint in FrankaMobileFR3DuoJoint} <= actuated
    assert actuated - {joint.value for joint in FrankaMobileFR3DuoJoint} == {
        joint.value for joint in FrankaMobileFR3DuoPassiveJoint
    }


def test_body_enum_names_bodies_of_the_description(description_world: World):
    body_names = {body.name.name for body in description_world.bodies}

    arm_body_names = {
        side.body_name(body=body)
        for side in FrankaMobileFR3DuoSide
        for body in FrankaMobileFR3DuoArmBody
    }

    assert {body.value for body in FrankaMobileFR3DuoBody} - body_names == set()
    assert arm_body_names - body_names == set()


def test_every_commandable_joint_has_a_hardware_interface(
    robot: FrankaMobileFR3Duo,
):
    with_interface = {
        connection.name.name
        for connection in robot.connections
        if isinstance(connection, ActiveConnection)
        and connection.has_hardware_interface
    }

    assert with_interface == {joint.value for joint in FrankaMobileFR3DuoJoint}


# %% the robot as a whole


def test_annotated_robot_validates(robot: FrankaMobileFR3Duo):
    assert robot.validate()


def test_the_base_drives_omnidirectionally_at_garmis_pace(
    robot: FrankaMobileFR3Duo,
):
    """
    The base steers both of its drive wheels, so it moves in any direction; it keeps to
    the pace GARMI, built on the same base, keeps to.
    """
    assert get_generic_type_parameters(FrankaMobileFR3DuoMobileBase, MobileBase) == [
        OmniDrive
    ]
    limits = FrankaMobileFR3DuoMobileBase.drive_velocity_limits
    assert robot.drive.x_velocity.limits.upper.velocity == limits.translation
    assert robot.drive.yaw.limits.upper.velocity == limits.rotation


def test_the_robot_carries_no_camera(robot: FrankaMobileFR3Duo):
    """
    The description has only mounting points for cameras, no camera.
    """
    assert robot._world.get_semantic_annotations_by_type(RobotCamera) == []


# %% arms and grippers


@pytest.mark.parametrize(
    "arm_type, side",
    [
        (FrankaMobileFR3DuoLeftArm, FrankaMobileFR3DuoSide.LEFT),
        (FrankaMobileFR3DuoRightArm, FrankaMobileFR3DuoSide.RIGHT),
    ],
)
def test_each_arm_spans_its_seven_joints_and_ends_in_a_franka_hand(
    robot: FrankaMobileFR3Duo, arm_type: type, side: FrankaMobileFR3DuoSide
):
    [arm] = robot._world.get_semantic_annotations_by_type(arm_type)
    arm_joints = [
        connection.name.name
        for connection in arm.connections
        if isinstance(connection, ActiveConnection1DOF)
    ]

    assert arm_joints == [
        joint.value for joint in FrankaMobileFR3DuoJoint.arm_joints(side=side)
    ]
    assert len(arm_joints) == ARM_JOINT_COUNT
    assert isinstance(arm.end_effector, FrankaMobileFR3DuoGripper)
    assert arm.end_effector.tool_frame.name.name == side.body_name(
        body=FrankaMobileFR3DuoArmBody.HAND_TCP
    )


def test_the_robot_has_two_arms(robot: FrankaMobileFR3Duo):
    assert len(robot.all_arms) == 2


def test_an_open_franka_hand_stands_eight_centimetres_wide(
    robot: FrankaMobileFR3Duo,
):
    """
    Each finger of the Franka Hand travels four centimetres.
    """
    for arm in robot.all_arms:
        gripper = arm.end_effector
        opened = gripper.get_joint_state_by_type(GripperState.OPEN)
        closed = gripper.get_joint_state_by_type(GripperState.CLOSE)
        assert list(opened.target_values) == [0.04, 0.04]
        assert list(closed.target_values) == [0.0, 0.0]
        assert gripper.separation_when_open == pytest.approx(0.08, abs=0.005)


# %% the torso


def test_the_spine_lifts_the_arms_within_its_travel(robot: FrankaMobileFR3Duo):
    [torso] = robot._world.get_semantic_annotations_by_type(FrankaMobileFR3DuoTorso)
    spine = robot._world.get_connection_by_name(FrankaMobileFR3DuoJoint.SPINE)
    limits = spine.dof.limits
    heights = {
        state_type: torso.get_joint_state_by_type(state_type).target_values[0]
        for state_type in (TorsoState.LOW, TorsoState.MID, TorsoState.HIGH)
    }

    assert heights[TorsoState.LOW] == limits.lower.position
    assert heights[TorsoState.HIGH] == limits.upper.position
    assert limits.lower.position < heights[TorsoState.MID] < limits.upper.position


# %% limits


def test_no_joint_moves_faster_than_its_description_allows(
    robot: FrankaMobileFR3Duo, description_world: World
):
    """
    The annotation only slows joints down, never speeds one up beyond Franka's limits.
    """
    for connection in robot._one_dof_connections:
        described = description_world.get_connection_by_name(connection.name.name)
        assert (
            connection.dof.limits.upper.velocity <= described.dof.limits.upper.velocity
        ), connection.name.name


def test_the_arms_keep_franka_s_position_limits(
    robot: FrankaMobileFR3Duo, description_world: World
):
    for side in FrankaMobileFR3DuoSide:
        for joint in FrankaMobileFR3DuoJoint.arm_joints(side=side):
            annotated = robot._world.get_connection_by_name(joint).dof.limits
            described = description_world.get_connection_by_name(joint).dof.limits
            assert annotated.lower.position == described.lower.position
            assert annotated.upper.position == described.upper.position


# %% postures


def test_the_park_postures_lie_within_the_joint_limits(robot: FrankaMobileFR3Duo):
    for arm in robot.all_arms:
        park = arm.get_joint_state_by_type(StaticJointState.PARK)
        for connection, position in zip(park.connections, park.target_values):
            limits = connection.dof.limits
            assert limits.lower.position < position < limits.upper.position


def test_the_parked_robot_does_not_collide_with_itself(robot: FrankaMobileFR3Duo):
    for arm in robot.all_arms:
        arm.get_joint_state_by_type(StaticJointState.PARK).apply_to(robot._world)
    robot._world.collision_manager.update_collision_matrix()

    assert not robot.is_in_collision


# %% plans in a kinematic simulation


def test_parking_moves_both_arms_into_their_park_posture(robot: FrankaMobileFR3Duo):
    run_plan(ParkArmsAction(arms=robot.all_arms), robot_extensions(robot))

    for arm in robot.all_arms:
        park = arm.get_joint_state_by_type(StaticJointState.PARK)
        for connection, position in zip(park.connections, park.target_values):
            assert float(connection.position) == pytest.approx(
                position, abs=PARK_TOLERANCE
            ), connection.name.name


@pytest.mark.parametrize(
    "arm_type, lateral_offset",
    [(FrankaMobileFR3DuoLeftArm, 0.2), (FrankaMobileFR3DuoRightArm, -0.2)],
)
def test_each_arm_reaches_a_point_in_front_of_the_robot(
    robot: FrankaMobileFR3Duo, arm_type: type, lateral_offset: float
):
    """
    Each hand reaches down to a point at table height in front of the robot, pointing
    down as it would to grasp from above.
    """
    world = robot._world
    [arm] = world.get_semantic_annotations_by_type(arm_type)
    goal = Pose.from_xyz_rpy(
        0.75, lateral_offset, 0.9, np.pi, 0.0, 0.0, reference_frame=world.root
    )

    run_plan(MoveManipulatorAction(arm=arm, goal_pose=goal), robot_extensions(robot))

    assert np.linalg.norm(
        tool_frame_position(robot, arm) - goal.to_np()[:3, 3]
    ) == pytest.approx(0.0, abs=REACH_TOLERANCE)


# %% picking a cube off a table


@pytest.fixture
def cube_on_a_table(robot: FrankaMobileFR3Duo) -> Statue:
    """
    A cube standing on a table in front of the robot, whose arms start parked.
    """
    world = robot._world
    BodySpecification.box(
        "table",
        Scale(0.6, 1.2, TABLE_HEIGHT),
        origin=HomogeneousTransformationMatrix.from_xyz_rpy(z=TABLE_HEIGHT / 2),
    ).spawn(
        world,
        parent_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(
            TABLE_FRONT_EDGE + 0.3, 0, 0
        ),
    )
    cube = BodySpecification.box(
        "cube",
        Scale(CUBE_EDGE, CUBE_EDGE, CUBE_EDGE),
        connection_specification=Connection6DoFSpecification(),
    ).spawn(
        world,
        parent_T_self=HomogeneousTransformationMatrix.from_xyz_rpy(
            0.82, 0.15, TABLE_HEIGHT + CUBE_EDGE / 2
        ),
    )
    with world.modify_world():
        graspable = Statue(root=cube)
        world.add_semantic_annotation(graspable)
    for arm in robot.all_arms:
        arm.get_joint_state_by_type(StaticJointState.PARK).apply_to(world)
    return graspable


@pytest.mark.parametrize(
    "arm_type", [FrankaMobileFR3DuoLeftArm, FrankaMobileFR3DuoRightArm]
)
def test_each_hand_picks_a_cube_off_a_table_avoiding_collisions(
    robot: FrankaMobileFR3Duo, cube_on_a_table: Statue, arm_type: type
):
    """
    The hand comes down onto the cube from above until its fingertips' middles meet at
    the cube's top, closes on it and lifts it, while the rest of the robot keeps its
    distance from the table.
    """
    world = robot._world
    [arm] = world.get_semantic_annotations_by_type(arm_type)
    from_above = GraspCandidate(
        cube_on_a_table,
        Pose.from_xyz_rpy(
            z=CUBE_EDGE / 2,
            pitch=np.pi / 2,
            reference_frame=cube_on_a_table.root,
        ),
    )

    run_plan(
        PickUpAction(grasp_candidate=from_above, arm=arm),
        robot_extensions(robot),
        collision_avoidance=True,
        plan_adaptations=[LetOnlyTheObjectTouchTheGripper()],
    )

    cube_height = world.compute_forward_kinematics_np(world.root, cube_on_a_table.root)[
        2, 3
    ]
    assert cube_height > TABLE_HEIGHT + CUBE_EDGE / 2 + 0.05
