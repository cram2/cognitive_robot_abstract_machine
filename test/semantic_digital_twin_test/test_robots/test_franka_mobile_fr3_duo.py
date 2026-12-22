"""
Tests of the Franka Mobile FR3 Duo annotation against Franka's own description: its
parts, its postures, its limits and collision rules, and plans moving it in a kinematic
simulation.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import timedelta

import mujoco
import numpy as np
import pytest

from coraplex.robot_plans.actions.core.navigation import NavigateAction
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveManipulatorAction,
    ParkArmsAction,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.adapters.multi_sim import MujocoSim
from semantic_digital_twin.adapters.package_resolver import CompositePathResolver
from semantic_digital_twin.adapters.urdf import URDFParser
from urdf_parser_py import urdf
from xacro import process_file
from semantic_digital_twin.datastructures.definitions import (
    GripperState,
    StaticJointState,
    TorsoState,
)
from coraplex.plans.failures import ObjectNotHeld
from giskardpy.motion_statechart.tasks.gripper import MoveGripper
from giskardpy.motion_statechart.tasks.joint_tasks import JointVelocityLimit
from semantic_digital_twin.exceptions import GraspForceBeyondGripper
from semantic_digital_twin.robots.franka_mobile_fr3_duo import (
    FrankaMobileFR3Duo,
    FrankaMobileFR3DuoArmBody,
    FrankaMobileFR3DuoBody,
    FrankaMobileFR3DuoGripper,
    FrankaMobileFR3DuoHeadCamera,
    FrankaMobileFR3DuoJoint,
    FrankaMobileFR3DuoLeftArm,
    FrankaMobileFR3DuoMobileBase,
    FrankaMobileFR3DuoPassiveJoint,
    FrankaMobileFR3DuoRightArm,
    FrankaMobileFR3DuoSide,
    FrankaMobileFR3DuoTorso,
)
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.reasoning.robot_predicates import VisibleTo
from semantic_digital_twin.robots.robot_parts import MobileBase
from semantic_digital_twin.semantic_annotations.semantic_annotations import Statue
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.world_description.geometry import Scale
from semantic_digital_twin.world_description.contact import ContactParameters
from semantic_digital_twin.world_description.inertial_properties import Inertial
from semantic_digital_twin.specifications.robots import RobotSpecification
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    ActiveConnection,
    ActiveConnection1DOF,
    OmniDrive,
)
from krrood.utils import get_generic_type_parameters

from semantic_digital_twin.world_description.world_entity import (
    GravityCompensation,
    PositionServo,
)

from ...plan_running import perform_in_physics, robot_extensions, run_plan
from ...pytest_environment import runs_in_continuous_integration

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

HOLDING_TOLERANCE = 0.01
"""
How far, in metres, a parked hand may drift in a physical simulation.
"""

# %% fixtures


@pytest.fixture(scope="module")
def description_efforts() -> dict[str, float]:
    """
    The effort limit of every joint, by its name, as Franka's description states it.
    """
    if not FrankaMobileFR3Duo.is_description_installed():
        pytest.skip("franka_description is not installed")
    description = process_file(
        CompositePathResolver().resolve(uri=FrankaMobileFR3Duo.get_ros_file_path())
    ).toxml()
    return {
        joint.name: joint.limit.effort
        for joint in urdf.URDF.from_xml_string(description).joints
        if joint.limit is not None
    }


@pytest.fixture(scope="module")
def description_world() -> World:
    """
    The world parsed once from the robot's description, without annotation.
    """
    if not FrankaMobileFR3Duo.is_description_installed():
        pytest.skip("franka_description is not installed")
    return URDFParser.from_file(
        file_path=FrankaMobileFR3Duo.get_ros_file_path()
    ).create_world()


@pytest.fixture(scope="module")
def spawned_world() -> World:
    """
    A world holding the robot on its drive, parsed once for the module.
    """
    if not FrankaMobileFR3Duo.is_description_installed():
        pytest.skip("franka_description is not installed")
    world = World.create_with_root_body(root_body_name="map")
    RobotSpecification(semantic_annotation_type=FrankaMobileFR3Duo).spawn(world=world)
    return world


@pytest.fixture
def robot(spawned_world: World) -> FrankaMobileFR3Duo:
    """
    The robot in a copy of the spawned world of its own.
    """
    world = deepcopy(spawned_world)
    [robot] = world.get_semantic_annotations_by_type(
        semantic_annotation_type=FrankaMobileFR3Duo
    )
    return robot


def position_of(world: World, joint: FrankaMobileFR3DuoJoint) -> float:
    """
    :return: The current position of the connection named `joint`.
    """
    return float(world.get_connection_by_name(name=joint).position)


def tool_frame_position(robot: FrankaMobileFR3Duo, arm) -> np.ndarray:
    """
    :return: Where the tool frame of `arm`'s gripper stands, in the world's root frame.
    """
    world = robot._world
    return world.compute_forward_kinematics_np(
        root=world.root, tip=arm.end_effector.tool_frame
    )[:3, 3]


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


def test_the_head_camera_is_the_robot_s_camera_with_the_zed_mini_s_view(
    robot: FrankaMobileFR3Duo,
):
    """
    The left eye of the ZED Mini on the head, 1280 by 720 pixels at a focal length of
    700 pixels, rises with the spine over its whole travel.
    """
    camera = robot.get_default_camera()
    spine = robot._world.get_connection_by_name(name=FrankaMobileFR3DuoJoint.SPINE)

    assert isinstance(camera, FrankaMobileFR3DuoHeadCamera)
    assert camera.root.parent_connection.parent.name.name == (
        FrankaMobileFR3DuoBody.HEAD_CAMERA_MOUNT.value
    )
    assert camera.field_of_view == FrankaMobileFR3DuoHeadCamera.image_field_of_view
    assert camera.field_of_view.horizontal_angle == pytest.approx(
        2 * np.arctan(640 / 700)
    )
    assert camera.maximal_height - camera.minimal_height == pytest.approx(
        spine.dof.limits.upper.position - spine.dof.limits.lower.position
    )


@pytest.mark.parametrize("x, seen", [(0.82, True), (-0.6, False)])
def test_the_head_camera_sees_a_cube_on_a_table_in_front_and_none_behind(
    robot: FrankaMobileFR3Duo, x: float, seen: bool
):
    """
    Parked, with the spine at its working height, the camera sees a cube on a table
    0.75 m high in front of the robot, and none behind it.
    """
    world = robot._world
    for part in [*robot.all_arms, robot.get_torso_if_specified()]:
        part.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
            world=world
        )
    cube = BodySpecification.box(
        name="cube", scale=Scale(x=CUBE_EDGE, y=CUBE_EDGE, z=CUBE_EDGE)
    ).spawn(
        world=world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=x, y=0.15, z=TABLE_HEIGHT + CUBE_EDGE / 2
        ),
    )

    assert VisibleTo(entity=cube, camera=robot.get_default_camera())() is seen


def test_the_parked_spine_lifts_the_camera_to_see_the_table_it_does_not_see_lowered(
    robot: FrankaMobileFR3Duo,
):
    """
    With the spine lowered, the camera, pitched down, looks below a cube above the
    middle of a table 0.75 m high; parked, it sees the cube.
    """
    world = robot._world
    camera = robot.get_default_camera()
    torso = robot.get_torso_if_specified()
    cube = BodySpecification.box(
        name="cube", scale=Scale(x=CUBE_EDGE, y=CUBE_EDGE, z=CUBE_EDGE)
    ).spawn(
        world=world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=TABLE_FRONT_EDGE + 0.3, y=0.0, z=TABLE_HEIGHT + 0.15
        ),
    )

    torso.get_joint_state_by_type(state_type=TorsoState.LOW).apply_to(world=world)
    seen_lowered = VisibleTo(entity=cube, camera=camera)()
    torso.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
        world=world
    )
    seen_parked = VisibleTo(entity=cube, camera=camera)()

    assert (seen_lowered, seen_parked) == (False, True)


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
    [arm] = robot._world.get_semantic_annotations_by_type(
        semantic_annotation_type=arm_type
    )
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
        opened = gripper.get_joint_state_by_type(state_type=GripperState.OPEN)
        closed = gripper.get_joint_state_by_type(state_type=GripperState.CLOSE)
        assert list(opened.target_values) == [0.04, 0.04]
        assert list(closed.target_values) == [0.0, 0.0]
        assert gripper.separation_when_open == pytest.approx(0.08, abs=0.005)


# %% the torso


def test_the_spine_lifts_the_arms_within_its_travel(robot: FrankaMobileFR3Duo):
    [torso] = robot._world.get_semantic_annotations_by_type(
        semantic_annotation_type=FrankaMobileFR3DuoTorso
    )
    spine = robot._world.get_connection_by_name(name=FrankaMobileFR3DuoJoint.SPINE)
    limits = spine.dof.limits
    heights = {
        state_type: torso.get_joint_state_by_type(state_type=state_type).target_values[
            0
        ]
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
        described = description_world.get_connection_by_name(name=connection.name.name)
        assert (
            connection.dof.limits.upper.velocity <= described.dof.limits.upper.velocity
        ), connection.name.name


def test_the_arms_keep_franka_s_position_limits(
    robot: FrankaMobileFR3Duo, description_world: World
):
    for side in FrankaMobileFR3DuoSide:
        for joint in FrankaMobileFR3DuoJoint.arm_joints(side=side):
            annotated = robot._world.get_connection_by_name(name=joint).dof.limits
            described = description_world.get_connection_by_name(name=joint).dof.limits
            assert annotated.lower.position == described.lower.position
            assert annotated.upper.position == described.upper.position


# %% postures


def test_the_park_postures_lie_within_the_joint_limits(robot: FrankaMobileFR3Duo):
    for arm in robot.all_arms:
        park = arm.get_joint_state_by_type(state_type=StaticJointState.PARK)
        for connection, position in zip(park.connections, park.target_values):
            limits = connection.dof.limits
            assert limits.lower.position < position < limits.upper.position


def test_the_parked_robot_does_not_collide_with_itself(robot: FrankaMobileFR3Duo):
    for arm in robot.all_arms:
        arm.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
            world=robot._world
        )
    robot._world.collision_manager.update_collision_matrix()

    assert not robot.is_in_collision


# %% plans in a kinematic simulation


def test_parking_moves_both_arms_into_their_park_posture(robot: FrankaMobileFR3Duo):
    run_plan(ParkArmsAction(arms=robot.all_arms), robot_extensions(robot))

    for arm in robot.all_arms:
        park = arm.get_joint_state_by_type(state_type=StaticJointState.PARK)
        for connection, position in zip(park.connections, park.target_values):
            assert float(connection.position) == pytest.approx(
                position, abs=PARK_TOLERANCE
            ), connection.name.name


@pytest.mark.parametrize(
    "arm_type, lateral_offset",
    [(FrankaMobileFR3DuoLeftArm, 0.15), (FrankaMobileFR3DuoRightArm, -0.15)],
)
def test_each_arm_reaches_a_point_in_front_of_the_robot(
    robot: FrankaMobileFR3Duo, arm_type: type, lateral_offset: float
):
    """
    Each hand reaches down to a point at the height of a cube on a table in front of the
    robot, pointing down as it would to grasp from above, without driving the base, from
    its parked posture, as a run starts.
    """
    world = robot._world
    for part in [*robot.all_arms, robot.get_torso_if_specified()]:
        part.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
            world=world
        )
    [arm] = world.get_semantic_annotations_by_type(semantic_annotation_type=arm_type)
    goal = Pose3Dimensional.from_xyz_rpy(
        x=0.82,
        y=lateral_offset,
        z=0.8,
        roll=np.pi,
        pitch=0.0,
        yaw=0.0,
        reference_frame=world.root,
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
        name="table",
        scale=Scale(x=0.6, y=1.2, z=TABLE_HEIGHT),
        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            z=TABLE_HEIGHT / 2
        ),
    ).spawn(
        world=world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=TABLE_FRONT_EDGE + 0.3, y=0, z=0
        ),
    )
    cube = BodySpecification.box(
        name="cube",
        scale=Scale(x=CUBE_EDGE, y=CUBE_EDGE, z=CUBE_EDGE),
        connection_specification=Connection6DoFSpecification(),
    ).spawn(
        world=world,
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.82, y=0.15, z=TABLE_HEIGHT + CUBE_EDGE / 2
        ),
    )
    with world.modify_world():
        graspable = Statue(root=cube)
        world.add_semantic_annotation(semantic_annotation=graspable)
    for arm in robot.all_arms:
        arm.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
            world=world
        )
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
    [arm] = world.get_semantic_annotations_by_type(semantic_annotation_type=arm_type)
    from_above = GraspCandidate(
        graspable=cube_on_a_table,
        grasp_pose=Pose3Dimensional.from_xyz_rpy(
            z=CUBE_EDGE / 2,
            pitch=np.pi / 2,
            reference_frame=cube_on_a_table.root,
        ),
    )

    run_plan(
        PickUpAction(grasp_candidate=from_above, arm=arm),
        robot_extensions(robot),
        collision_avoidance=True,
    )

    cube_height = world.compute_forward_kinematics_np(
        root=world.root, tip=cube_on_a_table.root
    )[2, 3]
    assert cube_height > TABLE_HEIGHT + CUBE_EDGE / 2 + 0.05


# %% physics


def test_every_arm_hand_and_spine_joint_is_servoed_within_franka_s_effort_limits(
    robot: FrankaMobileFR3Duo, description_efforts: dict[str, float]
):
    """
    A hand's servo drives both its fingers, the second mimicking the first, so it may
    exert what the two finger joints may together.
    """
    world = robot._world
    limits = {
        **{
            joint: description_efforts[joint.value]
            for side in FrankaMobileFR3DuoSide
            for joint in FrankaMobileFR3DuoJoint.arm_joints(side=side)
        },
        **{
            FrankaMobileFR3DuoJoint.finger_joints(side=side)[0]: sum(
                description_efforts[finger.value]
                for finger in FrankaMobileFR3DuoJoint.finger_joints(side=side)
            )
            for side in FrankaMobileFR3DuoSide
        },
        FrankaMobileFR3DuoJoint.SPINE: description_efforts[
            FrankaMobileFR3DuoJoint.SPINE.value
        ],
    }
    for joint, limit in limits.items():
        connection = world.get_connection_by_name(name=joint)
        [servo] = [
            actuator
            for actuator in world.actuators
            if connection.raw_dof in actuator.dofs
        ]
        assert isinstance(servo, PositionServo)
        assert servo.gains.torque_limit <= limit, joint


def test_the_physics_carries_every_body_standing_on_the_base(
    robot: FrankaMobileFR3Duo,
):
    for body in robot.mobile_base.bodies:
        assert body.get_simulator_property_of_type(
            property_type=GravityCompensation
        ) == (GravityCompensation(fraction=1.0)), body.name.name


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_the_servos_hold_the_parked_arms_and_the_spine_in_physics(
    robot: FrankaMobileFR3Duo,
):
    world = robot._world
    for arm in robot.all_arms:
        arm.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
            world=world
        )
    world.notify_state_change()
    tool_frames = [arm.end_effector.tool_frame for arm in robot.all_arms]
    parked = [
        world.compute_forward_kinematics_np(root=world.root, tip=frame)[:3, 3]
        for frame in tool_frames
    ]

    simulation = MujocoSim(world=world, headless=True)
    simulation.start_stepped_simulation()
    try:
        simulation.step_simulation(duration=timedelta(seconds=3))
        simulated = [
            simulation.simulator.get_body_position(body_name=frame.name.name).result
            for frame in tool_frames
        ]
    finally:
        simulation.stop_simulation()

    for held, expected in zip(simulated, parked):
        assert list(held) == pytest.approx(list(expected), abs=HOLDING_TOLERANCE)


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_the_base_drives_to_where_it_is_sent_in_physics(robot: FrankaMobileFR3Duo):
    world = robot._world
    goal = Pose3Dimensional.from_xyz_rpy(
        x=0.5, y=0.2, z=0.0, yaw=0.3, reference_frame=world.root
    )
    simulation = MujocoSim(world=world, headless=True)
    simulation.start_stepped_simulation()
    try:
        perform_in_physics(
            NavigateAction(planar_goal_pose=goal), robot_extensions(robot), simulation
        )
    finally:
        simulation.stop_simulation()

    world_T_base = world.compute_forward_kinematics_np(root=world.root, tip=robot.root)
    assert world_T_base[:2, 3].tolist() == pytest.approx([0.5, 0.2], abs=0.02)


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_the_physics_moves_the_base_with_the_drive(robot: FrankaMobileFR3Duo):
    """
    The base starts in MuJoCo where the world has it and the physics carries it along as
    the drive moves it, so the arms reach in physics where the plan reaches.
    """
    world = robot._world
    robot.drive.origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=-0.6, y=-0.2, z=0.0
    )
    goal = Pose3Dimensional.from_xyz_rpy(
        x=0.0, y=0.0, z=0.0, reference_frame=world.root
    )
    simulation = MujocoSim(world=world, headless=True)
    simulation.start_stepped_simulation()
    try:
        simulation.step_simulation(duration=timedelta(seconds=0.1))
        started = list(
            simulation.simulator.get_body_position(
                body_name=robot.root.name.name
            ).result
        )
        perform_in_physics(
            NavigateAction(planar_goal_pose=goal), robot_extensions(robot), simulation
        )
        simulated = simulation.simulator.get_body_position(
            body_name=robot.root.name.name
        ).result
    finally:
        simulation.stop_simulation()

    assert list(started[:2]) == pytest.approx([-0.6, -0.2], abs=HOLDING_TOLERANCE)
    world_T_base = world.compute_forward_kinematics_np(root=world.root, tip=robot.root)
    assert list(simulated[:2]) == pytest.approx(
        world_T_base[:2, 3].tolist(), abs=HOLDING_TOLERANCE
    )


def test_each_hand_closes_shut_and_its_servo_can_press_with_the_real_hand_s_force(
    robot: FrankaMobileFR3Duo,
):
    """
    The Franka Hand closes until it touches what it grasps and then presses each finger
    against it with the force it is asked for, up to its continuous 70 N.

    Its servo drives both fingers, so it is sent shut and may exert twice that force.
    """
    for arm in robot.all_arms:
        gripper = arm.end_effector
        [drive] = gripper.drive_of_each_joint.values()
        assert gripper.squeeze >= gripper.finger_travel
        assert gripper.maximum_grasp_force == 70.0
        assert drive.gains.torque_limit == 2 * gripper.maximum_grasp_force
        assert drive.gains.stiffness * 0.004 >= drive.gains.torque_limit


def test_each_hand_grips_with_a_modest_force_unless_asked_for_another(
    robot: FrankaMobileFR3Duo,
):
    for arm in robot.all_arms:
        assert arm.end_effector.default_grasp_force == 20.0


def test_each_hand_moves_its_fingers_at_a_modest_speed_unless_asked_for_another(
    robot: FrankaMobileFR3Duo,
):
    """
    The real hand moves its fingers at the speed its driver is given, never as fast as
    the servo could.
    """
    for arm in robot.all_arms:
        gripper = arm.end_effector
        assert gripper.default_finger_velocity == 0.05
        for asked, capped in ((None, 0.05), (0.02, 0.02)):
            goal = MoveGripper(
                two_finger_gripper=gripper, width=0.0, max_joint_velocity=asked
            )
            goal.expand()
            [speed_cap] = [
                node for node in goal.nodes if isinstance(node, JointVelocityLimit)
            ]
            assert speed_cap.max_joint_velocity == capped


def test_a_hand_asked_for_a_grasp_force_lets_its_servo_press_each_finger_with_it(
    robot: FrankaMobileFR3Duo,
):
    world = robot._world
    [arm] = world.get_semantic_annotations_by_type(
        semantic_annotation_type=FrankaMobileFR3DuoLeftArm
    )
    first_finger, _ = FrankaMobileFR3DuoJoint.finger_joints(
        side=FrankaMobileFR3DuoSide.LEFT
    )
    connection = world.get_connection_by_name(name=first_finger)
    [servo] = [
        actuator for actuator in world.actuators if connection.raw_dof in actuator.dofs
    ]

    arm.end_effector.press_with(grasp_force=30.0)

    assert servo.gains.torque_limit == 60.0


@pytest.mark.parametrize("grasp_force, servo_limit", [(None, 40.0), (30.0, 60.0)])
def test_a_pick_up_lets_the_hand_press_with_the_force_it_asks_for(
    robot: FrankaMobileFR3Duo,
    cube_on_a_table: Statue,
    grasp_force: float | None,
    servo_limit: float,
):
    """
    A pick up that asks for no force grips with the hand's modest default.
    """
    world = robot._world
    [arm] = world.get_semantic_annotations_by_type(
        semantic_annotation_type=FrankaMobileFR3DuoLeftArm
    )
    first_finger, _ = FrankaMobileFR3DuoJoint.finger_joints(
        side=FrankaMobileFR3DuoSide.LEFT
    )
    connection = world.get_connection_by_name(name=first_finger)
    [servo] = [
        actuator for actuator in world.actuators if connection.raw_dof in actuator.dofs
    ]
    from_above = GraspCandidate(
        graspable=cube_on_a_table,
        grasp_pose=Pose3Dimensional.from_xyz_rpy(
            z=CUBE_EDGE / 2, pitch=np.pi / 2, reference_frame=cube_on_a_table.root
        ),
    )

    run_plan(
        PickUpAction(grasp_candidate=from_above, arm=arm, grasp_force=grasp_force),
        robot_extensions(robot),
    )

    assert servo.gains.torque_limit == servo_limit


def test_a_hand_refuses_a_grasp_force_beyond_its_own(robot: FrankaMobileFR3Duo):
    [arm] = robot._world.get_semantic_annotations_by_type(
        semantic_annotation_type=FrankaMobileFR3DuoLeftArm
    )

    with pytest.raises(GraspForceBeyondGripper):
        arm.end_effector.press_with(grasp_force=80.0)


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_a_hand_holds_a_one_kilogram_cube_lifted_off_a_table_in_physics(
    robot: FrankaMobileFR3Duo, cube_on_a_table: Statue
):
    """
    Asked for a firm grip, the hand presses the cube hard enough that it stays lifted,
    rather than sliding out between the fingers once the arm has raised it.

    MuJoCo's default friction cone lets a held object slide out under its own weight, so
    the simulation resolves friction exactly, as a demo carrying objects does.
    """
    world = robot._world
    cube = cube_on_a_table.root
    cube.inertial = Inertial.from_uniform_density(
        density=1.0 / CUBE_EDGE**3, shapes=cube.collision
    )
    ContactParameters.create_for_grasped_object().apply_to(bodies=[cube])
    [arm] = world.get_semantic_annotations_by_type(
        semantic_annotation_type=FrankaMobileFR3DuoLeftArm
    )
    from_above = GraspCandidate(
        graspable=cube_on_a_table,
        grasp_pose=Pose3Dimensional.from_xyz_rpy(
            z=CUBE_EDGE / 2, pitch=np.pi / 2, reference_frame=cube
        ),
    )
    simulation = MujocoSim(
        world=world,
        headless=True,
        cone=mujoco.mjtCone.mjCONE_ELLIPTIC,
        impratio=10.0,
        noslip_iterations=10,
    )
    simulator = simulation.simulator
    simulation.start_stepped_simulation()
    try:
        simulation.step_simulation(duration=timedelta(seconds=1))
        resting_height = float(
            simulator.get_body_position(body_name=cube.name.name).result[2]
        )
        perform_in_physics(
            PickUpAction(grasp_candidate=from_above, arm=arm, grasp_force=50.0),
            robot_extensions(robot),
            simulation,
        )
        simulation.step_simulation(duration=timedelta(seconds=3))
        held_height = float(
            simulator.get_body_position(body_name=cube.name.name).result[2]
        )
    finally:
        simulation.stop_simulation()

    assert held_height - resting_height > 0.05


@pytest.mark.skipif(
    not runs_in_continuous_integration(), reason="MuJoCo tests only run in CI"
)
def test_a_hand_asked_to_grip_gently_lets_a_one_kilogram_cube_slip_in_physics(
    robot: FrankaMobileFR3Duo, cube_on_a_table: Statue
):
    """
    The force a grasp asks for is the force the fingers press with: 1 N each cannot hold
    1 kg up by friction, so the grasp fails.
    """
    world = robot._world
    cube = cube_on_a_table.root
    cube.inertial = Inertial.from_uniform_density(
        density=1.0 / CUBE_EDGE**3, shapes=cube.collision
    )
    ContactParameters.create_for_grasped_object().apply_to(bodies=[cube])
    [arm] = world.get_semantic_annotations_by_type(
        semantic_annotation_type=FrankaMobileFR3DuoLeftArm
    )
    from_above = GraspCandidate(
        graspable=cube_on_a_table,
        grasp_pose=Pose3Dimensional.from_xyz_rpy(
            z=CUBE_EDGE / 2, pitch=np.pi / 2, reference_frame=cube
        ),
    )
    simulation = MujocoSim(
        world=world,
        headless=True,
        cone=mujoco.mjtCone.mjCONE_ELLIPTIC,
        impratio=10.0,
        noslip_iterations=10,
    )
    simulation.start_stepped_simulation()
    try:
        simulation.step_simulation(duration=timedelta(seconds=1))
        with pytest.raises(ObjectNotHeld):
            perform_in_physics(
                PickUpAction(grasp_candidate=from_above, arm=arm, grasp_force=1.0),
                robot_extensions(robot),
                simulation,
            )
    finally:
        simulation.stop_simulation()
