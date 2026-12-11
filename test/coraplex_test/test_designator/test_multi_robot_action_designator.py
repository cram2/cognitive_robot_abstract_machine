"""
Every action performed by each of the robots the plans are written for.
"""

from semantic_digital_twin.world_description.connections import ScrewAxisConnection
import json
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
import pytest
from rustworkx.rustworkx import NoEdgeBetweenNodes
from typing_extensions import Generator, Iterable

from coraplex.datastructures.enums import DetectionTechnique
from coraplex.datastructures.trajectory import PoseTrajectory
from coraplex.exceptions import NoFloorBelowRobot
from coraplex.plans.plan_transformation import PlanRewriting
from coraplex.robot_plans.actions.base import Action, GoalWithBaseHeld
from coraplex.robot_plans.actions.composite.carrying import CarryAction
from coraplex.robot_plans.actions.composite.facing import FaceAndLookAtAction
from coraplex.robot_plans.actions.composite.searching import (
    LookAtAndDetectAction,
    SearchAction,
)
from coraplex.robot_plans.actions.composite.transporting import MoveAndPlaceAction
from coraplex.robot_plans.actions.composite.transporting import TransportAction
from coraplex.robot_plans.actions.core.container import OpenAction, CloseAction
from coraplex.robot_plans.actions.core.exceptions import (
    NavigationGoalOutsideFreeSpace,
    WidthBeyondGripperOpening,
)
from coraplex.robot_plans.actions.core.misc import DetectAction, MoveToReach
from coraplex.robot_plans.actions.core.navigation import (
    FaceAtAction,
    NavigateAction,
    LookAtAction,
    ElevatorNavigation,
)
from coraplex.robot_plans.actions.core.navigation import (
    PathPlanningNavigateAction,
)
from coraplex.robot_plans.actions.core.pick_up import (
    ReachAction,
    GraspingAction,
    PickUpAction,
)
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveTorsoAction,
    SetGripperAction,
    ParkArmsAction,
    FollowToolCenterPointPathAction,
    MoveFingersToWidthAction,
    MoveManipulatorAction,
)
from coraplex.robot_plans.plan_transformations import (
    OpenDrawerBeforeMoveAndPickUp,
    ParkArmsBeforeFirstAction,
)
from cramph.composites import Parallel, Sequence, TryInOrder
from cramph.context import ContextExtension, StatechartContext
from cramph.data_types import LifeCycleValue
from cramph.executor import StatechartExecutor
from cramph.exceptions import ExecutionFailure
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from cramph.world_modification_nodes import MoveBranch
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.monitors.overwrite_state_monitors import SetOdometry
from giskardpy.motion_statechart.tasks.align_planes import KeepHeldBodyUpright
from giskardpy.motion_statechart.tasks.cartesian_tasks import (
    CartesianPose,
    HoldPose,
)
from giskardpy.motion_statechart.tasks.collision_avoidance import (
    UpdateTemporaryCollisionRules,
)
from giskardpy.motion_statechart.tasks.drive_tasks import HolonomicBaseGoal
from giskardpy.motion_statechart.tasks.grasped_mechanism import (
    ArticulateGraspedMechanism,
)
from giskardpy.motion_statechart.tasks.gripper import MoveFingers, MoveGripper
from giskardpy.motion_statechart.tasks.joint_tasks import (
    JointPositionList,
    JointVelocityLimit,
)
from giskardpy.motion_statechart.tasks.pointing import Pointing
from giskardpy.motion_statechart.weights import DefaultWeights
from krrood.entity_query_language.factories import a, variable
from krrood_spatial_math.spatial_types import (
    Point3Dimensional,
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
    Quaternion,
    Vector3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import (
    Point2Dimensional,
    Pose2Dimensional,
)
from krrood_spatial_math.testing.orientation_comparison import (
    assert_same_axis_angle,
    assert_same_orientation,
)
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.callbacks.callback import ModelChangeCallback
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionForEndEffector,
)
from semantic_digital_twin.datastructures.definitions import (
    TorsoState,
    GripperState,
    StaticJointState,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import MissingMovableJointError
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from giskardpy.motion_statechart.cruise_velocities import DefaultCruiseVelocity
from semantic_digital_twin.reasoning.robot_predicates import get_visible_bodies
from semantic_digital_twin.robots.garmi import Garmi
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.robot_part_mixins import (
    HasMobileBase,
    HasTwoFingers,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm, EndEffector
from semantic_digital_twin.robots.stretch import Stretch
from semantic_digital_twin.robots.tiago import Tiago
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Cup,
    Milk,
    Spoon,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Door,
    Elevator,
    FirstFloor,
    Floor,
    GroundFloor,
    Handle,
    Level,
)
from semantic_digital_twin.specifications.connections import (
    ScrewAxisConnectionSpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    ActiveConnection1DOF,
    DifferentialDrive,
    FixedConnection,
)
from semantic_digital_twin.world_description.geometry import Cylinder, Scale
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body
from ..conftest import (
    grasp_point_of,
    left_or_only_arm,
    motion_nodes_in_physics_of,
    motion_nodes_of,
    nodes_of_type,
    physically_simulated_executor,
    right_or_only_arm,
)
from ..world_snapshot import WorldSnapshot
from ...plan_running import (
    context_of,
    expand,
    robot_executor,
    robot_extensions,
    run_plan,
    simulated_executor,
    statechart_of,
)

# %% standing a robot next to something


def attach_to_statechart(action, extensions) -> None:
    """
    Puts `action` into a statechart without running it, which is what gives it the world
    and the robot it reads its path out of.

    :param action: The action to attach.
    :param extensions: The context extensions of the plan the statechart is built for.
    """
    statechart_of(simulated_executor(extensions), action)


def heading_towards(
    world_P_stand: Iterable[float], world_P_target: Iterable[float], world: World
) -> Pose3Dimensional:
    """
    A pose at ``world_P_stand`` whose x-axis points at ``world_P_target``.

    This is the form
    :class:`~coraplex.robot_plans.actions.core.navigation.NavigateAction` and
    :meth:`~semantic_digital_twin.robots.robot_parts.MobileBase.pose_facing` read a
    heading in: they turn it into a base orientation using the base's own forward axis,
    so a test says where the robot should look rather than how far each base has to turn
    to look there.
    """
    world_V_heading = np.asarray(world_P_target)[:2] - np.asarray(world_P_stand)[:2]
    return Pose3Dimensional.from_xyz_rpy(
        x=np.asarray(world_P_stand)[0],
        y=np.asarray(world_P_stand)[1],
        z=np.asarray(world_P_stand)[2],
        yaw=float(np.arctan2(world_V_heading[1], world_V_heading[0])),
        reference_frame=world.root,
    )


def _handle_annotation(world, body_name: str):
    """
    :return: The handle annotation of the named body, registering one when the world
        carries none for it.
    """
    body = world.get_body_by_name(name=body_name)
    existing = [
        handle
        for handle in world.get_semantic_annotations_by_type(
            semantic_annotation_type=Handle
        )
        if handle.root is body
    ]
    if existing:
        return existing[0]
    with world.modify_world():
        world.add_semantic_annotation_recursively(
            semantic_annotation=(handle := Handle(root=body))
        )
    return handle


def stand_facing(
    robot: AbstractRobot,
    world_P_stand: Iterable[float],
    world_P_target: Iterable[float],
    world: World,
) -> HomogeneousTransformationMatrix3Dimensional:
    """
    The base pose from which ``robot`` works on ``world_P_target``, standing at
    ``world_P_stand``.

    A robot reaches along its base's forward axis rather than along the direction it
    drives in, so where a test drops it decides whether the target is in front of the
    arm or off to its side.
    """
    return robot.mobile_base.pose_facing(
        heading=heading_towards(world_P_stand, world_P_target, world)
    ).to_coordinate_change()


@pytest.fixture(
    scope="session",
    params=["hsrb", "stretch", "tiago", "pr2", "garmi"],
)
def setup_multi_robot_apartment(
    request,
    _hsr_world_setup,
    _stretch_world_setup,
    _tiago_world_setup,
    _pr2_world_setup,
    _apartment_world_setup,
    multi_story_building,
):
    apartment_copy = deepcopy(_apartment_world_setup)
    apartment_copy.merge_world_at_pose(
        other=deepcopy(multi_story_building),
        pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=0, y=-5, z=0),
    )

    if request.param == "hsrb":
        hsr_copy = deepcopy(_hsr_world_setup)
        apartment_copy.merge_world(other=hsr_copy)
        view = apartment_copy.get_semantic_annotations_by_type(
            semantic_annotation_type=HSRB
        )
        if not view:
            view = HSRB.from_world(world=apartment_copy)
        else:
            view = view[0]
        view.root.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1.5, y=2, z=0)
        )
        return apartment_copy, view
    elif request.param == "stretch":
        stretch_copy = deepcopy(_stretch_world_setup)
        apartment_copy.merge_world(
            other=stretch_copy,
        )
        view = apartment_copy.get_semantic_annotations_by_type(
            semantic_annotation_type=Stretch
        )
        if not view:
            view = Stretch.from_world(world=stretch_copy)
        else:
            view = view[0]
        view.root.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1.5, y=2, z=0)
        )
        return apartment_copy, view

    elif request.param == "tiago":
        tiago_copy = deepcopy(_tiago_world_setup)
        apartment_copy.merge_world(
            other=tiago_copy,
        )
        view = apartment_copy.get_semantic_annotations_by_type(
            semantic_annotation_type=Tiago
        )
        if not view:
            view = Tiago.from_world(world=tiago_copy)
        else:
            view = view[0]
        view.root.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1.5, y=2, z=0)
        )
        return apartment_copy, view

    elif request.param == "pr2":
        pr2_copy = deepcopy(_pr2_world_setup)
        apartment_copy.merge_world(
            other=pr2_copy,
        )
        view = apartment_copy.get_semantic_annotations_by_type(
            semantic_annotation_type=PR2
        )
        if not view:
            view = PR2.from_world(world=pr2_copy)
        else:
            view = view[0]
        view.root.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1.5, y=2, z=0)
        )
        return apartment_copy, view

    elif request.param == "garmi":
        garmi_copy = deepcopy(request.getfixturevalue("_garmi_world_setup"))
        apartment_copy.merge_world(
            other=garmi_copy,
        )
        view = apartment_copy.get_semantic_annotations_by_type(
            semantic_annotation_type=Garmi
        )[0]
        view.root.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1.5, y=2, z=0)
        )
        for arm in view.all_arms:
            joint_state = arm.get_joint_state_by_type(state_type=StaticJointState.PARK)
            joint_state.apply_to(world=apartment_copy)

        return apartment_copy, view


@pytest.fixture
def multiple_robot_apartment_context(
    setup_multi_robot_apartment,
) -> Generator[tuple[World, AbstractRobot, list[ContextExtension]]]:
    """
    The shared apartment world with one robot, the robot and the context extensions of
    its plans, returned to its initial model, state and full body control setting after
    the test.
    """
    world, view = setup_multi_robot_apartment
    snapshot = WorldSnapshot.capture(world=world)
    full_body_controlled = (
        view.mobile_base.full_body_controlled
        if isinstance(view, HasMobileBase)
        else False
    )
    yield world, view, robot_extensions(view)
    view.mobile_base.full_body_controlled = full_body_controlled
    snapshot.restore()


def test_move_torso_multi(multiple_robot_apartment_context):
    world, view, extensions = multiple_robot_apartment_context
    plan = MoveTorsoAction(torso_state=TorsoState.HIGH)
    run_plan(plan, extensions)
    joint_state = view.get_torso().get_joint_state_by_type(state_type=TorsoState.HIGH)

    for connection, target in joint_state.items():
        assert connection.position == pytest.approx(target, abs=0.01)


def test_navigate_multi(multiple_robot_apartment_context, rclpy_node):
    """
    Navigating takes each robot to the target position, with its front along the world's
    x-axis for an identity heading.
    """
    world, view, extensions = multiple_robot_apartment_context
    target_position = [5, 2, 0]

    plan = NavigateAction(
        planar_goal_pose=Pose2Dimensional.from_xy_yaw(
            x=target_position[0], y=target_position[1], reference_frame=world.root
        )
    )

    run_plan(plan, extensions)
    robot_base_position = view.root.global_transform.position.to_np()
    # An identity heading points the robot's front along the world's x-axis, whatever
    # the axes its own base happens to be modelled with.
    world_R_base = view.mobile_base.root.global_transform.rotation
    world_V_forward = world_R_base @ view.mobile_base.forward_axis

    assert robot_base_position[:3] == pytest.approx(target_position, abs=0.01)
    assert world_V_forward.to_np()[:3].flatten() == pytest.approx([1, 0, 0], abs=0.01)


def test_move_gripper_multi(multiple_robot_apartment_context):
    """
    A two-finger gripper ends up as wide as its fingertips stand in the state it was set
    to, any other hand in that state's joint positions.
    """
    world, view, extensions = multiple_robot_apartment_context
    end_effector = left_or_only_arm(view).end_effector

    for state in (GripperState.OPEN, GripperState.CLOSE):
        run_plan(
            SetGripperAction(
                gripper_configuration=end_effector.default_configuration(
                    state_type=state
                )
            ),
            extensions,
        )

        if isinstance(end_effector, HasTwoFingers):
            assert end_effector.fingertips.separation == pytest.approx(
                end_effector.separation_in(state_type=state), abs=MoveGripper.threshold
            )
            continue
        for connection, target in end_effector.get_joint_state_by_type(
            state_type=state
        ).items():
            assert connection.position == pytest.approx(target, abs=0.02)


def test_park_arms_multi(multiple_robot_apartment_context):
    """
    Parking every arm of each robot moves each arm joint to its park position.
    """
    world, robot, extensions = multiple_robot_apartment_context
    description = ParkArmsAction(arms=robot.all_arms)
    plan = description
    assert description.arms == robot.all_arms
    run_plan(plan, extensions)
    joints = []
    states = []
    for arm in robot.all_arms:
        joint_state = arm.get_joint_state_by_type(state_type=StaticJointState.PARK)
        joints.extend(joint_state.connections)
        states.extend(joint_state.target_values)
    for connection, value in zip(joints, states):
        assert_same_axis_angle(
            connection.position,
            np.array([1, 0, 0]),
            value,
            np.array([1, 0, 0]),
            decimal=1,
        )


def test_reach_action_multi(multiple_robot_apartment_context):
    """
    Reaching for the milk moves the grasp point of the left arm onto the milk and its
    tool frame into the orientation the grasp asks for.
    """
    world, view, extensions = multiple_robot_apartment_context

    left_arm = left_or_only_arm(view)

    milk = world.get_semantic_annotations_by_type(semantic_annotation_type=Milk)[0]
    grasp_pose = Pose3Dimensional(reference_frame=milk.root)
    milk_body = milk.root
    milk_body.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=-2, z=0.8, reference_frame=world.root
        )
    )
    view.root.parent_connection.origin = stand_facing(
        view, (0.3, -2.4, 0), milk_body.global_pose.position.to_np(), world
    )
    world.notify_state_change()

    plan = Sequence(
        nodes=[
            ParkArmsAction(arms=view.all_arms),
            ReachAction(
                grasp_candidate=GraspCandidate(graspable=milk, grasp_pose=grasp_pose),
                arm=left_or_only_arm(view),
            ),
        ]
    )

    run_plan(plan, extensions)
    end_effector_pose = left_arm.end_effector.tool_frame.global_transform
    end_effector_orientation = end_effector_pose.quaternion.to_np()

    target_orientation = left_arm.end_effector.tool_frame_goal(
        grasp_pose=grasp_pose
    ).quaternion

    assert grasp_point_of(left_arm) == pytest.approx([1, -2, 0.8], abs=0.01)
    assert_same_orientation(
        end_effector_orientation, target_orientation.to_np(), decimal=2
    )


def test_follow_tcp_path_multi(multiple_robot_apartment_context):
    """
    Each robot's tool center point follows a path to the milk, turned about the milk's
    own y-axis for a gripper that approaches along its z-axis.
    """
    world, robot, extensions = multiple_robot_apartment_context

    if isinstance(robot, (Tiago)):
        # do not allow since
        robot.mobile_base.full_body_controlled = False
        robot.root.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1.7, y=1.7, z=0, reference_frame=world.root
            )
        )
        world.notify_state_change()

    if isinstance(robot, (Stretch)):
        # do not allow since
        robot.mobile_base.full_body_controlled = False
        robot.root.parent_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=2.12, y=2.2, z=0, reference_frame=world.root
            )
        )
        world.notify_state_change()
    # robot.full_body_controlled = True
    left_arm = left_or_only_arm(robot)
    approach_axis = left_arm.end_effector.approach_axis.to_np()

    milk = world.get_body_by_name(name="milk.stl")
    pose_T = milk.global_transform
    pose = pose_T.pose
    if np.allclose(approach_axis, Vector3Dimensional.Z().to_np()):
        offset_T = HomogeneousTransformationMatrix3Dimensional.from_xyz_axis_angle(
            axis=Vector3Dimensional.Y(),
            angle=np.pi / 2,
            reference_frame=milk,
        )
        target_pose = (pose_T @ offset_T).pose
    else:
        target_pose = pose

    waypoints = PoseTrajectory(poses=[target_pose])
    plan = Sequence(
        nodes=[
            MoveTorsoAction(torso_state=TorsoState.HIGH),
            ParkArmsAction(arms=robot.all_arms),
            FollowToolCenterPointPathAction(
                arm=left_or_only_arm(robot), target_locations=waypoints
            ),
        ]
    )
    run_plan(plan, extensions)
    tip_pose = left_arm.end_effector.tool_frame.global_transform
    dist = np.linalg.norm(tip_pose.position - np.array(target_pose.position))
    assert dist < 0.01


def test_grasping(multiple_robot_apartment_context):
    """
    Grasping the milk at its origin ends with the milk between the fingers.
    """
    world, robot, extensions = multiple_robot_apartment_context
    left_arm = left_or_only_arm(robot)

    milk = world.get_semantic_annotations_by_type(semantic_annotation_type=Milk)[0]
    grasping_action = GraspingAction(
        grasp_candidate=GraspCandidate.from_body_origin(graspable=milk),
        arm=left_or_only_arm(robot),
    )

    milk_body = milk.root
    milk_body.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=-2, z=0.8, reference_frame=world.root
        )
    )
    robot.root.parent_connection.origin = stand_facing(
        robot, (0.3, -2.4, 0), milk_body.global_pose.position.to_np(), world
    )
    world.notify_state_change()

    plan = Sequence(
        nodes=[
            ParkArmsAction(arms=robot.all_arms),
            grasping_action,
        ]
    )
    run_plan(plan, extensions)
    # The grasp is the milk's own origin, so that is where the fingers end up.
    assert np.allclose(
        milk_body.global_pose.position.to_np().flatten()[:3],
        grasp_point_of(left_arm),
        atol=0.01,
    )


def test_pick_up_multi(multiple_robot_apartment_context, rclpy_node):
    """
    Picking up the milk leaves it attached to the gripper, between the fingers.
    """
    world, view, extensions = multiple_robot_apartment_context

    left_arm = left_or_only_arm(view)
    milk_body = world.get_body_by_name(name="milk.stl")
    milk_body.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=-2, z=0.6, reference_frame=world.root
        )
    )
    view.root.parent_connection.origin = stand_facing(
        view, (0.3, -2.4, 0), milk_body.global_pose.position.to_np(), world
    )
    world.notify_state_change()

    root = Sequence(
        nodes=[
            ParkArmsAction(arms=view.all_arms),
            PickUpAction(
                grasp_candidate=world.get_semantic_annotations_by_type(
                    semantic_annotation_type=Milk
                )[0].grasp_candidates()[0],
                arm=left_or_only_arm(view),
            ),
        ]
    )

    run_plan(root, extensions)
    assert (
        world.get_connection(
            parent=left_arm.end_effector.tool_frame,
            child=world.get_body_by_name(name="milk.stl"),
        )
        is not None
    )

    assert np.allclose(
        world.get_body_by_name(name="milk.stl")
        .global_pose.position.to_np()
        .flatten()[:3],
        grasp_point_of(left_arm),
        atol=0.01,
    )


def test_place_multi(multiple_robot_apartment_context):
    """
    On every robot, the milk is no longer attached to the tool frame once it is placed.
    """
    world, view, extensions = multiple_robot_apartment_context

    left_arm = left_or_only_arm(view)
    milk_body = world.get_body_by_name(name="milk.stl")
    milk_body.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=-2, z=0.6, reference_frame=world.root
        )
    )
    view.root.parent_connection.origin = stand_facing(
        view, (0.3, -2.4, 0), milk_body.global_pose.position.to_np(), world
    )
    world.notify_state_change()

    root = Sequence(
        nodes=[
            ParkArmsAction(arms=view.all_arms),
            PickUpAction(
                grasp_candidate=world.get_semantic_annotations_by_type(
                    semantic_annotation_type=Milk
                )[0].grasp_candidates()[0],
                arm=left_or_only_arm(view),
            ),
            PlaceAction(
                arm=left_or_only_arm(view),
                graspable=world.get_semantic_annotations_by_type(
                    semantic_annotation_type=Milk
                )[0],
                goal_pose=Pose3Dimensional(
                    Point3Dimensional.from_iterable(data=[1, -2.2, 0.6]),
                    reference_frame=world.root,
                ),
            ),
        ]
    )

    run_plan(root, extensions)
    with pytest.raises(NoEdgeBetweenNodes):
        world.get_connection(
            parent=left_arm.end_effector.tool_frame,
            child=world.get_body_by_name(name="milk.stl"),
        )

    milk_position = milk_body.global_transform.position.to_np()

    assert milk_position[:3] == pytest.approx([1, -2.2, 0.6], abs=0.01)


def test_look_at(multiple_robot_apartment_context):
    """
    Looking at a point keeps that point as the look target and runs to its end.
    """
    world, robot_view, extensions = multiple_robot_apartment_context
    description = LookAtAction(
        look_target=Pose3Dimensional(
            Point3Dimensional.from_iterable(data=[3, 0, 1]), reference_frame=world.root
        )
    )
    assert np.allclose(
        description.look_target.to_np(),
        Pose3Dimensional(
            Point3Dimensional.from_iterable(data=[3, 0, 1]), reference_frame=world.root
        ).to_np(),
        atol=1e-3,
    )

    plan = description
    run_plan(plan, extensions)


def test_detect(multiple_robot_apartment_context):
    world, robot, extensions = multiple_robot_apartment_context
    milk_body = world.get_body_by_name(name="milk.stl")

    # East of the multi-storey building the fixture merges in, so that the robot looks
    # at the milk rather than at one of the building's room walls.
    robot.root.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=5, y=-2, z=0)
    )
    milk_body.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=6, y=-2, z=1.2, reference_frame=world.root
        )
    )

    description = DetectAction(
        technique=DetectionTechnique.TYPES,
        object_sem_annotation=Milk,
    )
    plan = description
    run_plan(plan, extensions)
    # Detection returns no value; it writes what it saw into the world by moving the
    # perceived annotation's body to the detected pose.
    milk_annotations = world.get_semantic_annotations_by_type(
        semantic_annotation_type=Milk
    )
    assert milk_annotations
    perceived = milk_annotations[0]
    assert milk_body in perceived.bodies
    np.testing.assert_allclose(
        milk_body.global_pose.position.to_np().flatten()[:3],
        (6, -2, 1.2),
        atol=1e-9,
    )


def test_open(multiple_robot_apartment_context):
    """
    Opening a drawer by its handle pulls the drawer out.
    """
    world, robot, extensions = multiple_robot_apartment_context
    if isinstance(robot, Garmi):
        return

    plan = Sequence(
        nodes=[
            MoveTorsoAction(torso_state=TorsoState.HIGH),
            ParkArmsAction(arms=robot.all_arms),
            NavigateAction(
                planar_goal_pose=Pose2Dimensional.from_pose(
                    pose=Pose3Dimensional(
                        Point3Dimensional.from_iterable(data=[1.6, 1.9, 0]),
                        Quaternion.from_iterable(data=[0, 0, 0.3, 1]),
                        reference_frame=world.root,
                    )
                )
            ),
            OpenAction.from_handle(
                handle=_handle_annotation(world, "handle_cab10_m"),
                arm=left_or_only_arm(robot),
            ),
        ]
    )
    run_plan(plan, extensions)
    assert world.get_connection_by_name(
        name="cabinet10_drawer_middle_joint"
    ).position == pytest.approx(0.45, abs=0.1)


def test_close(multiple_robot_apartment_context, rclpy_node):
    """
    Closing a half open drawer by its handle pushes it shut.
    """
    world, robot, extensions = multiple_robot_apartment_context

    world.get_connection_by_name(name="cabinet10_drawer_middle_joint").position = 0.3
    world.notify_state_change()

    handle = _handle_annotation(world, "handle_cab10_m")
    navigate_position = (
        [1.5, 1.85, 0] if isinstance(robot, (Tiago, Stretch)) else [1.65, 2.0, 0]
    )

    plan = Sequence(
        nodes=[
            MoveTorsoAction(torso_state=TorsoState.HIGH),
            ParkArmsAction(arms=robot.all_arms),
            NavigateAction(
                planar_goal_pose=Pose2Dimensional.from_pose(
                    pose=heading_towards(
                        navigate_position,
                        handle.root.global_pose.position.to_np(),
                        world,
                    )
                )
            ),
            CloseAction.from_handle(handle=handle, arm=left_or_only_arm(robot)),
        ]
    )
    run_plan(plan, extensions)
    assert world.get_connection_by_name(
        name="cabinet10_drawer_middle_joint"
    ).position == pytest.approx(0, abs=0.1)


def test_facing(multiple_robot_apartment_context):
    """
    Facing the milk turns the base until the milk lies along its forward axis.
    """
    world, robot, extensions = multiple_robot_apartment_context

    milk_pose = world.get_body_by_name(name="milk.stl").global_pose
    plan = FaceAtAction(look_target=milk_pose)
    run_plan(plan, extensions)
    milk_in_base_frame = world.transform(
        spatial_object=world.get_body_by_name(name="milk.stl").global_transform,
        target_frame=robot.mobile_base.root,
    )
    # Facing the milk means it lies along the base's forward axis, which is the
    # x-axis only for a base modelled that way. The base turns about the vertical,
    # so only the horizontal direction to the milk is under test.
    base_P_milk = milk_in_base_frame.position.to_np()[:2].flatten()
    base_V_milk = base_P_milk / np.linalg.norm(base_P_milk)

    assert base_V_milk == pytest.approx(
        robot.mobile_base.forward_axis.to_np()[:2].flatten(), abs=0.01
    )


def test_transport(multiple_robot_apartment_context, rclpy_node):
    world, robot, extensions = multiple_robot_apartment_context

    description = TransportAction.from_graspable_by_closest_grasps(
        graspable=world.get_semantic_annotations_by_type(semantic_annotation_type=Milk)[
            0
        ],
        goal_pose=Pose3Dimensional(
            Point3Dimensional.from_iterable(data=[3.1, 2.2, 0.95]),
            Quaternion.from_iterable(data=[0.0, 0.0, 1.0, 0.0]),
            reference_frame=world.root,
        ),
        arm=right_or_only_arm(robot),
        context=context_of(extensions),
    )
    plan = Sequence(nodes=[MoveTorsoAction(torso_state=TorsoState.HIGH), description])
    run_plan(plan, extensions)
    milk_position = world.get_body_by_name(name="milk.stl").global_transform.to_np()[
        :3, 3
    ]
    dist = np.linalg.norm(milk_position - np.array([3.1, 2.2, 0.95]))
    assert dist <= 0.02


def test_move_to_reach(multiple_robot_apartment_context, rclpy_node):
    """
    On every robot, standing off the grasp and reaching it runs through.
    """
    world, robot, extensions = multiple_robot_apartment_context
    # a Stretch keeps its heading while it reaches, so it stands behind the grasp,
    # where its arm already points along the approach
    stand_offset = (
        Pose2Dimensional.from_xy_yaw(x=-0.55, y=0.0)
        if isinstance(robot, Stretch)
        else Pose2Dimensional.from_xy_yaw(x=0.2, y=-0.55)
    )
    move_to_reach = MoveToReach(
        target_pose_offset_robot=stand_offset,
        reference_T_grasp=Pose3Dimensional.from_xyz_rpy(
            x=0.7, y=-1.3, z=0.9, reference_frame=world.root
        ),
        hip_rotation=0.0,
        arm=world.get_semantic_annotations_by_type(semantic_annotation_type=Arm)[0],
    )

    plan = move_to_reach
    run_plan(plan, extensions)


def test_transport_open_container(multiple_robot_apartment_context, rclpy_node):
    world, robot, extensions = multiple_robot_apartment_context

    if isinstance(robot, HSRB):
        return
    target_pose = Pose3Dimensional.from_xyz_rpy(
        x=5.1, y=3.25, z=0.75, yaw=1.57, reference_frame=world.root
    )
    plan_transformations = [OpenDrawerBeforeMoveAndPickUp()]
    description = TransportAction.from_graspable_by_closest_grasps(
        graspable=world.get_semantic_annotations_by_type(
            semantic_annotation_type=Spoon
        )[0],
        goal_pose=target_pose,
        arm=right_or_only_arm(robot),
        context=context_of(extensions),
    )
    plan = Sequence(
        nodes=[
            MoveTorsoAction(torso_state=TorsoState.HIGH),
            ParkArmsAction(arms=robot.all_arms),
            description,
        ]
    )
    run_plan(plan, [*extensions, PlanRewriting(transformations=plan_transformations)])
    spoon_position = world.get_body_by_name(name="spoon.stl").global_pose
    np.testing.assert_allclose(spoon_position, target_pose, atol=0.02)


def test_multi_robot_gcs_navigation(multiple_robot_apartment_context, rclpy_node):
    """
    The robot ends up at the target, having driven around the furniture between it and
    where it started rather than through it.
    """
    world, robot, extensions = multiple_robot_apartment_context
    target_position = [5, 1]

    plan = PathPlanningNavigateAction(
        planar_goal_pose=Pose2Dimensional.from_xy_yaw(
            x=target_position[0], y=target_position[1], reference_frame=world.root
        )
    )

    run_plan(plan, extensions)
    robot_base_position = robot.global_transform.position.to_np().flatten()

    assert robot_base_position[:2] == pytest.approx(target_position, abs=0.01)


def test_gcs_navigation_arrives_at_each_waypoint_facing_the_next_one(
    multiple_robot_apartment_context,
):
    """
    Lining a waypoint's orientation up with the leg leaving it saves the next leg the
    turn it would otherwise start with, which is what a differential drive pays for.
    """
    world, robot, extensions = multiple_robot_apartment_context

    action = PathPlanningNavigateAction(
        planar_goal_pose=Pose2Dimensional.from_xy_yaw(
            x=5, y=1, reference_frame=world.root
        )
    )
    attach_to_statechart(action, extensions)

    waypoints = action._waypoints()
    path = action._path()

    # The path starts at the first waypoint the robot has to travel to, not at the
    # waypoint it is already standing on.
    assert len(path) == len(waypoints) - 1

    for pose, waypoint, next_waypoint in zip(path, waypoints[1:], waypoints[2:]):
        world_V_travel = np.array(
            [float(next_waypoint.x - waypoint.x), float(next_waypoint.y - waypoint.y)]
        )
        world_V_facing = pose.rotation_matrix.to_np()[:2, 0]

        assert world_V_facing == pytest.approx(
            world_V_travel / np.linalg.norm(world_V_travel), abs=0.01
        )


def test_gcs_navigation_plans_on_the_floor_the_robot_stands_on(
    multiple_robot_apartment_context,
):
    """
    The free space the robot drives through is the one above the floor it stands on, so
    the multi-storey building standing next to the apartment contributes obstacles but
    not the surface the path is laid out on.
    """
    world, robot, extensions = multiple_robot_apartment_context

    action = PathPlanningNavigateAction(
        planar_goal_pose=Pose2Dimensional.from_xy_yaw(
            x=5, y=1, reference_frame=world.root
        )
    )
    attach_to_statechart(action, extensions)

    floor = action._floor
    assert floor in world.get_semantic_annotations_by_type(
        semantic_annotation_type=Floor
    )

    base_pose = robot.root.global_pose
    floor_box = floor.bounding_box_collection_at_origin(
        origin=HomogeneousTransformationMatrix3Dimensional(reference_frame=world.root)
    ).bounding_box()
    assert floor_box.min_x <= float(base_pose.x) <= floor_box.max_x
    assert floor_box.min_y <= float(base_pose.y) <= floor_box.max_y
    # Mesh files store positions as 32-bit floats.
    assert floor_box.max_z == pytest.approx(float(base_pose.z), abs=1e-6)

    waypoints = action._waypoints()
    assert [waypoint.reference_frame for waypoint in waypoints] == [
        floor.supporting_surface
    ] * len(waypoints)


def test_gcs_navigation_takes_a_waypoints_height_from_that_waypoints_frame(
    multiple_robot_apartment_context,
):
    """
    A waypoint is expressed in the floor's frame, so the height the robot keeps while
    driving to it has to be read in that same frame rather than in the world's.
    """
    world, robot, extensions = multiple_robot_apartment_context

    action = PathPlanningNavigateAction(
        planar_goal_pose=Pose2Dimensional.from_xy_yaw(
            x=5, y=1, reference_frame=world.root
        )
    )
    attach_to_statechart(action, extensions)

    # The last pose is the requested target, which carries the caller's own height.
    for pose in action._path()[:-1]:
        base_in_pose_frame = world.transform(
            spatial_object=robot.root.global_transform,
            target_frame=pose.reference_frame,
        )
        assert float(pose.reference_frame.global_pose.z) == pytest.approx(
            float(base_in_pose_frame.reference_frame.global_pose.z)
        )


def floor_sunk_into_by(*, world: World, robot: AbstractRobot, depth: float) -> Floor:
    """
    :param world: The world the robot stands in.
    :param robot: The robot to lay the floor under.
    :param depth: How far the floor's top lies above the robot's base, in m.
    :return: A thin floor spanning the apartment around the robot.
    """
    base_position = robot.root.global_pose.to_np()[:3, 3]
    thickness = 0.01
    span = 20.0
    with world.modify_world():
        return Floor.create_with_new_body_in_world(
            name="mat",
            world=world,
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=base_position[0],
                y=base_position[1],
                z=base_position[2] + depth - thickness / 2,
                reference_frame=world.root,
            ),
            scale=Scale(x=span, y=span, z=thickness),
        )


def test_gcs_navigation_plans_on_the_floor_a_robot_has_sunk_into(
    multiple_robot_apartment_context,
):
    """
    A simulated base settles a little into the floor it stands on, which leaves it
    standing on that floor rather than on what lies below it.

    The target lies a metre ahead of the robot, where even the widest base reaches on
    the mat.
    """
    world, robot, extensions = multiple_robot_apartment_context
    action = PathPlanningNavigateAction(
        planar_goal_pose=Pose2Dimensional.from_xy_yaw(
            x=1.5, y=3, reference_frame=world.root
        )
    )
    mat = floor_sunk_into_by(
        world=world, robot=robot, depth=action.floor_top_tolerance / 2
    )
    attach_to_statechart(action, extensions)

    assert action._floor is mat


def test_gcs_navigation_does_not_plan_on_a_floor_above_the_robot(
    multiple_robot_apartment_context,
):
    """
    A floor whose top lies further above the base than the tolerance is one the robot
    stands below, not on.

    The floor is laid after the action is expanded, since it blocks the path from where
    the robot stands.
    """
    world, robot, extensions = multiple_robot_apartment_context
    action = PathPlanningNavigateAction(
        planar_goal_pose=Pose2Dimensional.from_xy_yaw(
            x=5, y=1, reference_frame=world.root
        )
    )
    attach_to_statechart(action, extensions)
    mat = floor_sunk_into_by(
        world=world, robot=robot, depth=action.floor_top_tolerance * 2
    )

    assert action._floor is not mat


def place_robot_inside_an_obstacle_margin(
    *, world: World, robot: AbstractRobot, action: PathPlanningNavigateAction
) -> Point2Dimensional:
    """
    Stands the robot 1 cm closer to the apartment's main table than its navigable space
    allows.

    :param world: The apartment world.
    :param robot: The robot to move.
    :param action: The navigation whose navigable space the robot is placed outside of.
    :return: The free point nearest where the robot now stands, in the world's frame.
    """
    navigable_space = action._floor.navigable_space(
        robot=robot, margin=action.obstacle_clearance
    )
    table = Point2Dimensional.from_pose(
        pose=world.get_body_by_name(name="table_area_main").global_pose
    )
    edge = world.transform(
        spatial_object=navigable_space.nearest_free_point(
            point=table
        ).to_point_3_dimensional(),
        target_frame=world.root,
    )
    towards_the_table = table.to_np()[:2] - edge.to_np()[:2]
    inside_the_margin = edge.to_np()[:2] + 0.01 * towards_the_table / np.linalg.norm(
        towards_the_table
    )
    robot.root.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=inside_the_margin[0],
            y=inside_the_margin[1],
            z=float(robot.root.global_pose.z),
            reference_frame=world.root,
        )
    )
    world.notify_state_change()
    return edge


def test_gcs_navigation_leaves_from_the_free_point_nearest_a_robot_too_close_to_an_obstacle(
    multiple_robot_apartment_context,
):
    """
    A robot that stopped closer to furniture than its base radius still drives off, from
    the free point nearest where it stands.
    """
    world, robot, extensions = multiple_robot_apartment_context
    action = PathPlanningNavigateAction(
        planar_goal_pose=Pose2Dimensional.from_xy_yaw(
            x=5, y=1, reference_frame=world.root
        )
    )
    attach_to_statechart(action, extensions)
    edge = place_robot_inside_an_obstacle_margin(
        world=world, robot=robot, action=action
    )

    first_waypoint = world.transform(
        spatial_object=action._waypoints()[0].to_point_3_dimensional(),
        target_frame=world.root,
    )

    assert first_waypoint.to_np()[:2] == pytest.approx(edge.to_np()[:2], abs=1e-6)


def test_gcs_navigation_keeps_the_obstacle_clearance(
    multiple_robot_apartment_context,
):
    """
    The base keeps the clearance beyond its radius, so a robot that stands within it but
    beyond its radius leaves from the edge of the clearance, not from where it stands.

    With the clearance, the widest base reaches the table only from the far side of the
    apartment, so the navigation is attached once the robot stands at the table, and
    drives to a target on that side.
    """
    world, robot, extensions = multiple_robot_apartment_context
    placing = PathPlanningNavigateAction(
        planar_goal_pose=Pose2Dimensional.from_xy_yaw(
            x=1.5, y=3, reference_frame=world.root
        ),
        obstacle_clearance=0.1,
    )
    attach_to_statechart(placing, extensions)
    edge = place_robot_inside_an_obstacle_margin(
        world=world, robot=robot, action=placing
    )
    action = PathPlanningNavigateAction(
        planar_goal_pose=Pose2Dimensional.from_xy_yaw(
            x=4.5, y=2, reference_frame=world.root
        ),
        obstacle_clearance=placing.obstacle_clearance,
    )
    attach_to_statechart(action, extensions)

    first_waypoint = world.transform(
        spatial_object=action._waypoints()[0].to_point_3_dimensional(),
        target_frame=world.root,
    )

    assert first_waypoint.to_np()[:2] == pytest.approx(edge.to_np()[:2], abs=1e-6)


def test_gcs_navigation_needs_a_floor_below_the_robot(
    multiple_robot_apartment_context,
):
    """
    Without a floor there is no surface to lay a path out on, which is a broken world
    rather than an unreachable target.
    """
    world, robot, extensions = multiple_robot_apartment_context
    robot.root.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=-50, y=-50, z=0)
    )
    world.notify_state_change()

    action = PathPlanningNavigateAction(
        planar_goal_pose=Pose2Dimensional.from_xy_yaw(
            x=5, y=1, reference_frame=world.root
        )
    )

    with pytest.raises(NoFloorBelowRobot) as raised:
        attach_to_statechart(action, extensions)

    assert raised.value.robot is robot


def test_gcs_navigation_to_a_goal_inside_furniture_is_an_execution_failure(
    multiple_robot_apartment_context,
):
    """
    A goal inside furniture is a target the robot cannot reach rather than a broken
    world, so whoever runs the drive can recover from it.
    """
    world, robot, extensions = multiple_robot_apartment_context
    table = world.get_body_by_name(name="table_area_main")

    action = PathPlanningNavigateAction(
        planar_goal_pose=Pose2Dimensional.from_pose(pose=table.global_pose)
    )

    with pytest.raises(NavigationGoalOutsideFreeSpace) as raised:
        attach_to_statechart(action, extensions)

    assert isinstance(raised.value, ExecutionFailure)
    assert raised.value.goal is action.planar_goal_pose


def test_gcs_navigation_with_an_open_goal_skips_a_goal_inside_furniture(
    multiple_robot_apartment_context,
):
    """
    A drive whose goal is left open tries the next goal when one lies inside furniture.
    """
    world, robot, extensions = multiple_robot_apartment_context
    table = world.get_body_by_name(name="table_area_main")
    reachable_position = [5, 1]

    navigate = a(PathPlanningNavigateAction)(
        planar_goal_pose=variable(
            Pose2Dimensional,
            domain=[
                Pose2Dimensional.from_pose(pose=table.global_pose),
                Pose2Dimensional.from_xy_yaw(
                    x=reachable_position[0],
                    y=reachable_position[1],
                    reference_frame=world.root,
                ),
            ],
        )
    )

    run_plan(Sequence(nodes=[navigate]), extensions)
    robot_base_position = robot.global_transform.position.to_np().flatten()

    assert robot_base_position[:2] == pytest.approx(reachable_position, abs=0.01)


# %% riding an elevator


@dataclass(eq=False, kw_only=True)
class ElevatorOperator(ModelChangeCallback):
    """
    Drives an elevator to a floor as soon as a robot boards it, standing in for whatever
    operates the elevator in the real world.

    Reacting to the model change that boards the robot rather than polling for it matters
    here: the plan runs on simulated time that advances as fast as the machine allows, so
    every control cycle spent waiting is taken from the same budget the motions afterwards
    need.
    """

    elevator: Elevator = field(kw_only=True)
    """
    The elevator this operator drives.
    """

    floor: Level = field(kw_only=True)
    """
    The floor the elevator is sent to once the robot is aboard.
    """

    robot: AbstractRobot = field(kw_only=True)
    """
    The robot whose boarding sets the elevator off.
    """

    robot_boarded: bool = field(default=False, init=False)
    """
    Whether the robot was ever observed aboard the elevator.
    """

    def on_model_change(self, **kwargs):
        if self.robot.root.parent_kinematic_structure_entity is not self.elevator.root:
            return
        self.robot_boarded = True
        self.elevator.close()
        self.elevator.drive_to_floor(floor=self.floor)
        self.elevator.open()


def test_elevator_navigation_needs_doors_that_can_open():
    """
    Navigating with an elevator whose door has no movable joint is refused.
    """
    world = World.create_with_root_body(root_body_name="root")
    with world.modify_world():
        elevator = Elevator.create_with_new_body_in_world(
            name="elevator", world=world, scale=Scale(x=2, y=2, z=2)
        )
        door = Door.create_with_new_body_in_world(
            name="door", world=world, scale=Scale(x=0.05, y=1, z=2)
        )
        elevator.add(part=door)
        ground_floor = GroundFloor.create_with_new_region_in_world(
            name="ground_floor", world=world, scale=Scale(x=4, y=4, z=0.1)
        )
    navigation = ElevatorNavigation(elevator=elevator, target_floor=ground_floor)

    with pytest.raises(MissingMovableJointError):
        navigation._elevator_open_at_floor(target_floor=ground_floor)


def test_elevator_navigation_needs_a_cabin_that_can_move():
    """
    Navigating with an elevator whose cabin has no movable joint is refused.
    """
    world = World.create_with_root_body(root_body_name="root")
    with world.modify_world():
        elevator = Elevator.create_with_new_body_in_world(
            name="elevator", world=world, scale=Scale(x=2, y=2, z=2)
        )
        door = Door.create_with_new_body_in_world(
            name="door",
            world=world,
            scale=Scale(x=0.05, y=1, z=2),
            parent_connection_specification=ScrewAxisConnectionSpecification(
                screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                    axis=Vector3Dimensional.Y()
                ),
            ),
        )
        elevator.add(part=door)
        ground_floor = GroundFloor.create_with_new_region_in_world(
            name="ground_floor", world=world, scale=Scale(x=4, y=4, z=0.1)
        )
    navigation = ElevatorNavigation(elevator=elevator, target_floor=ground_floor)

    with pytest.raises(MissingMovableJointError):
        navigation._elevator_open_at_floor(target_floor=ground_floor)


def test_elevator_navigation(multiple_robot_apartment_context, rclpy_node):
    world, robot, extensions = multiple_robot_apartment_context

    elevator = world.get_semantic_annotations_by_type(
        semantic_annotation_type=Elevator
    )[0]
    elevator.open()

    first_floor = world.get_semantic_annotations_by_type(
        semantic_annotation_type=FirstFloor
    )[0]
    starting_height = float(robot.root.global_pose.position.z)
    elevator_travel = float(
        elevator.drive_position_for_floor(floor=first_floor)
    ) - float(elevator.movable_joint.position)

    operator = ElevatorOperator(
        _world=world, elevator=elevator, floor=first_floor, robot=robot
    )
    action = ElevatorNavigation(elevator=elevator, target_floor=first_floor)
    plan = action

    robot.root.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=-5, z=0, reference_frame=world.root
        )
    )

    # The operator watches every model change of the shared world, so it has to stop
    # before the next test runs on it, whether or not the ride succeeds.
    try:
        run_plan(plan, extensions)
    finally:
        operator.stop()

    cabin_position = elevator.root.global_transform.position.to_np().flatten()

    # The robot ends up in front of the elevator's opening, a floor higher.
    distance_from_cabin_center = float(elevator.scale.x) / 2 + action.exit_clearance
    expected_position = (
        cabin_position[:3]
        + elevator.hole_direction.to_np().flatten()[:3]
        * -1
        * distance_from_cabin_center
    )
    expected_position[2] = starting_height + elevator_travel

    assert operator.robot_boarded
    assert robot.root.global_transform.position.to_np().flatten()[:3] == pytest.approx(
        expected_position, abs=0.01
    )


# %% searching for an object


def test_search_action(multiple_robot_apartment_context) -> None:
    """
    Searching where the object stands ends with the robot standing where it can see the
    object, having detected it on the first look.
    """
    world, robot, extensions = multiple_robot_apartment_context
    milk_body = world.get_body_by_name(name="milk.stl")
    # East of the multi-storey building the fixture merges in, where every robot has the
    # clearance to stand somewhere the milk is visible from.
    milk_body.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=6, y=-2, z=1.2, reference_frame=world.root
        )
    )
    search = SearchAction.looking_around(
        target_location=milk_body.global_pose,
        object_semantic_annotation=Milk,
        context=context_of(extensions),
    )

    run_plan(search, extensions)

    assert milk_body in get_visible_bodies(robot.get_default_camera())
    first_detection = next(
        node for node in search.descendants if isinstance(node, DetectAction)
    )
    assert first_detection.life_cycle_state == LifeCycleValue.SUCCEEDED


def test_a_search_looks_at_the_target_then_at_the_ends_of_a_cross_around_it(
    multiple_robot_apartment_context,
):
    """
    A search looks at its target first and then at the four ends of a cross of the given
    arm length around it.
    """
    world, robot, extensions = multiple_robot_apartment_context
    target = Pose3Dimensional.from_xyz_rpy(x=6, y=-2, z=1.2, reference_frame=world.root)
    arm = 0.3

    search = SearchAction.looking_around(
        target_location=target,
        object_semantic_annotation=Milk,
        context=context_of(extensions),
        cross_arm_length=arm,
    )

    x, y, z = target.position.to_np()[:3]
    looks = [look.look_at for look in search.looks]
    np.testing.assert_allclose(
        [look.look_target.position.to_np()[:3] for look in looks],
        [
            [x, y, z],
            [x + arm, y, z],
            [x - arm, y, z],
            [x, y + arm, z],
            [x, y - arm, z],
        ],
    )
    assert all(look.look_target.reference_frame is world.root for look in looks)


def test_a_search_detects_within_its_cross_and_the_detection_margin(
    multiple_robot_apartment_context,
):
    world, robot, extensions = multiple_robot_apartment_context
    target = Pose3Dimensional.from_xyz_rpy(x=6, y=-2, z=1.2, reference_frame=world.root)
    arm = 0.3
    margin = 0.2

    search = SearchAction.looking_around(
        target_location=target,
        object_semantic_annotation=Milk,
        context=context_of(extensions),
        cross_arm_length=arm,
        detection_margin=margin,
    )

    half_extent = arm + margin
    for look in search.looks:
        box = look.detect.detection_box
        np.testing.assert_allclose(
            [
                [interval.lower, interval.upper]
                for interval in (box.x_interval, box.y_interval, box.z_interval)
            ],
            [
                [coordinate - half_extent, coordinate + half_extent]
                for coordinate in target.position.to_np()[:3]
            ],
        )
        assert box.origin.reference_frame is world.root


def test_a_search_leaves_the_world_as_it_found_it(multiple_robot_apartment_context):
    world, robot, extensions = multiple_robot_apartment_context
    milk_body = world.get_body_by_name(name="milk.stl")
    milk_body.parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=6, y=-2, z=1.2, reference_frame=world.root
        )
    )
    bodies_before = list(world.kinematic_structure_entities)

    run_plan(
        SearchAction.looking_around(
            target_location=milk_body.global_pose,
            object_semantic_annotation=Milk,
            context=context_of(extensions),
        ),
        extensions,
    )

    assert list(world.kinematic_structure_entities) == bodies_before


def test_a_search_tries_the_looks_it_is_given_in_turn(
    multiple_robot_apartment_context,
):
    """
    Where a search looks is up to whoever builds it, such as a look a bit further up.
    """
    world, robot, extensions = multiple_robot_apartment_context
    above_the_target = Pose3Dimensional.from_xyz_rpy(
        x=6, y=-2, z=1.6, reference_frame=world.root
    )
    look_up = LookAtAndDetectAction(
        look_at=LookAtAction(look_target=above_the_target),
        detect=DetectAction(
            technique=DetectionTechnique.TYPES, object_sem_annotation=Milk
        ),
    )
    search = SearchAction(
        navigate=NavigateAction(
            planar_goal_pose=Pose2Dimensional.from_pose(pose=robot.root.global_pose)
        ),
        looks=[look_up],
    )

    expand(search, extensions)

    [try_in_order] = nodes_of_type(search, TryInOrder)
    assert try_in_order.nodes == [look_up]


# %% what an action expands into


def test_move_torso_runs_the_joint_goal_of_the_requested_state(
    multiple_robot_apartment_context,
):
    """
    Moving the torso drives it to the joint state that torso state stands for.
    """
    _, robot, extensions = multiple_robot_apartment_context
    action = MoveTorsoAction(torso_state=TorsoState.HIGH)

    expand(action, extensions)

    [joint_goal] = nodes_of_type(action, JointPositionList)
    assert joint_goal.goal_state == robot.get_torso().get_joint_state_by_type(
        state_type=TorsoState.HIGH
    )


def test_set_gripper_drives_the_gripper_it_names(multiple_robot_apartment_context):
    """
    Setting a gripper drives that gripper, with one goal.
    """
    _, robot, extensions = multiple_robot_apartment_context
    end_effector = left_or_only_arm(robot).end_effector
    action = SetGripperAction(
        gripper_configuration=end_effector.default_configuration(
            state_type=GripperState.OPEN
        )
    )

    expand(action, extensions)

    [goal] = nodes_of_type(action, MoveFingers)
    assert goal.finger_connections
    assert set(goal.finger_connections) <= set(end_effector.finger_connections)


def test_park_arms_caps_joint_velocity_only_when_asked(
    multiple_robot_apartment_context,
) -> None:
    """
    The velocity cap is a limit run alongside the park goal, not always present.
    """
    _, robot, extensions = multiple_robot_apartment_context
    capped = ParkArmsAction(arms=robot.all_arms, max_joint_velocity=0.1)
    uncapped = ParkArmsAction(arms=robot.all_arms)

    expand(capped, extensions)
    expand(uncapped, extensions)

    [limit] = nodes_of_type(capped, JointVelocityLimit)
    assert limit.max_joint_velocity == capped.max_joint_velocity
    assert limit in capped.nodes
    assert nodes_of_type(uncapped, JointVelocityLimit) == []


def test_closing_drives_the_mechanism_to_the_closed_joint_position(
    multiple_robot_apartment_context,
) -> None:
    """
    Closing drives the mechanism to the closed joint position the action was given.
    """
    world, robot, extensions = multiple_robot_apartment_context
    handle = _handle_annotation(world, "handle_cab10_m")
    action = CloseAction(
        grasp_candidate=handle.grasp_candidates()[0],
        arm=left_or_only_arm(robot),
        closed_joint_position=0.02,
    )

    expand(action, extensions)

    [closing] = nodes_of_type(action, ArticulateGraspedMechanism)
    assert closing.goal_position == action.closed_joint_position


def test_opening_drives_the_mechanism_to_its_upper_limit(
    multiple_robot_apartment_context,
) -> None:
    """
    Opening drives the mechanism to the upper limit of its joint.
    """
    world, robot, extensions = multiple_robot_apartment_context
    handle = _handle_annotation(world, "handle_cab10_m")
    action = OpenAction(
        grasp_candidate=handle.grasp_candidates()[0],
        arm=left_or_only_arm(robot),
    )

    expand(action, extensions)

    [opening] = nodes_of_type(action, ArticulateGraspedMechanism)
    mechanism = handle.root.get_first_parent_connection_of_type(
        connection_type=ActiveConnection1DOF
    )
    assert opening.goal_position == mechanism.dof.limits.upper.position


def test_look_at_points_the_default_camera(multiple_robot_apartment_context):
    """
    Looking somewhere aims the robot's own camera, and runs nothing else.
    """
    _, robot, extensions = multiple_robot_apartment_context
    action = LookAtAction(look_target=Pose3Dimensional())

    expand(action, extensions)

    [pointing] = nodes_of_type(action, Pointing)
    assert pointing.kinematic_chain.tip == robot.get_default_camera().root


def test_look_at_points_along_the_optical_viewing_direction(
    multiple_robot_apartment_context,
):
    """
    Looking somewhere aims the camera's optical viewing direction, expressed in the
    camera's optical root.
    """
    _, robot, extensions = multiple_robot_apartment_context
    camera = robot.get_default_camera()
    action = LookAtAction(look_target=Pose3Dimensional())

    expand(action, extensions)

    [pointing] = nodes_of_type(action, Pointing)
    assert np.array_equal(
        pointing.pointing_axis.to_np(), camera.viewing_direction.to_np()
    )
    assert pointing.pointing_axis.reference_frame is camera.root


def test_following_a_path_runs_one_goal_per_waypoint(
    multiple_robot_apartment_context,
):
    """
    Every waypoint of the path becomes a goal of its own, in order.
    """
    _, robot, extensions = multiple_robot_apartment_context
    waypoints = [Pose3Dimensional(), Pose3Dimensional(), Pose3Dimensional()]
    action = FollowToolCenterPointPathAction(
        target_locations=PoseTrajectory(poses=waypoints), arm=left_or_only_arm(robot)
    )

    expand(action, extensions)

    assert len(nodes_of_type(action, CartesianPose)) == len(waypoints)


def test_moving_the_manipulator_relaxes_collisions_only_when_allowed(
    multiple_robot_apartment_context,
) -> None:
    """
    The gripper is only let through its surroundings when the caller asks.
    """
    _, robot, extensions = multiple_robot_apartment_context
    arm = left_or_only_arm(robot)
    allowed = MoveManipulatorAction(
        goal_pose=Pose3Dimensional(), arm=arm, allow_gripper_collision=True
    )
    forbidden = MoveManipulatorAction(
        goal_pose=Pose3Dimensional(), arm=arm, allow_gripper_collision=False
    )

    expand(allowed, extensions)
    expand(forbidden, extensions)

    [rule] = allowed.temporary_collision_rules
    assert rule.end_effector is arm.end_effector
    assert forbidden.temporary_collision_rules == []
    assert nodes_of_type(allowed, UpdateTemporaryCollisionRules) == []
    assert len(nodes_of_type(forbidden, CartesianPose)) == 1


def test_moving_the_manipulator_holds_the_base_beside_its_pose(
    multiple_robot_apartment_context,
) -> None:
    """
    The hold on the base runs in a parallel beside the pose rather than in it, so the
    pose holds only its own tasks.
    """
    world, robot, extensions = multiple_robot_apartment_context
    with world.modify_world():
        robot.mobile_base.full_body_controlled = False
    action = MoveManipulatorAction(
        goal_pose=Pose3Dimensional(),
        arm=left_or_only_arm(robot),
        allow_gripper_collision=True,
    )

    expand(action, extensions)

    [pose] = nodes_of_type(action, CartesianPose)
    [hold_base] = nodes_of_type(action, HoldPose)
    assert hold_base.parent_node is pose.parent_node
    assert nodes_of_type(action, Parallel) == [pose.parent_node, pose]


def test_a_tool_center_point_goal_runs_beside_the_hold_on_the_base(
    multiple_robot_apartment_context,
) -> None:
    """
    The hold on the base runs in a parallel beside the pose rather than in it, so the
    pose holds only its own tasks.
    """
    world, robot, extensions = multiple_robot_apartment_context
    with world.modify_world():
        robot.mobile_base.full_body_controlled = False
    arm = left_or_only_arm(robot)
    action = MoveManipulatorAction(
        goal_pose=Pose3Dimensional(),
        arm=arm,
        allow_gripper_collision=False,
    )
    expand(action, extensions)

    goal = action.tool_center_point_goal(target=Pose3Dimensional(), arm=arm)

    assert (type(goal), [type(node) for node in goal.nodes]) == (
        GoalWithBaseHeld,
        [CartesianPose, HoldPose],
    )


@pytest.mark.parametrize(
    "cruise_linear_velocity, expected_cruise_linear_velocity",
    [(0.05, 0.05), (None, DefaultCruiseVelocity.TRANSLATION)],
    ids=["asked for", "default"],
)
def test_a_tool_center_point_goal_approaches_at_the_speed_asked_for(
    multiple_robot_apartment_context,
    cruise_linear_velocity: float | None,
    expected_cruise_linear_velocity: float,
) -> None:
    """
    The speed of the tool center point is the cruise velocity of its pose goal, and no
    speed asked for keeps the default of the goal.
    """
    world, robot, extensions = multiple_robot_apartment_context
    arm = left_or_only_arm(robot)
    action = MoveManipulatorAction(
        goal_pose=Pose3Dimensional(),
        arm=arm,
        allow_gripper_collision=False,
    )
    expand(action, extensions)

    goal = action.tool_center_point_goal(
        target=Pose3Dimensional(),
        arm=arm,
        cruise_linear_velocity=cruise_linear_velocity,
    )

    [pose] = [node for node in [goal, *goal.nodes] if isinstance(node, CartesianPose)]
    assert pose.cruise_linear_velocity == expected_cruise_linear_velocity


@pytest.mark.parametrize(
    "cruise_angular_velocity, expected_cruise_angular_velocity",
    [(0.3, 0.3), (None, DefaultCruiseVelocity.ROTATION)],
    ids=["asked for", "default"],
)
def test_a_tool_center_point_goal_turns_at_the_speed_asked_for(
    multiple_robot_apartment_context,
    cruise_angular_velocity: float | None,
    expected_cruise_angular_velocity: float,
) -> None:
    """
    How fast the tool center point turns is the angular cruise velocity of its pose
    goal, and no speed asked for keeps the default of the goal.
    """
    world, robot, extensions = multiple_robot_apartment_context
    arm = left_or_only_arm(robot)
    action = MoveManipulatorAction(
        goal_pose=Pose3Dimensional(),
        arm=arm,
        allow_gripper_collision=False,
    )
    expand(action, extensions)

    goal = action.tool_center_point_goal(
        target=Pose3Dimensional(),
        arm=arm,
        cruise_angular_velocity=cruise_angular_velocity,
    )

    [pose] = [node for node in [goal, *goal.nodes] if isinstance(node, CartesianPose)]
    assert pose.cruise_angular_velocity == expected_cruise_angular_velocity


def test_a_reach_approaches_at_its_tuned_speeds(
    multiple_robot_apartment_context,
) -> None:
    """
    A reach moves to the pre-grasp pose at its pre-approach speed and onto the grasp at
    its final approach speed.
    """
    world, robot, extensions = multiple_robot_apartment_context
    milk = world.get_semantic_annotations_by_type(semantic_annotation_type=Milk)[0]
    action = ReachAction(
        grasp_candidate=GraspCandidate(
            graspable=milk, grasp_pose=Pose3Dimensional(reference_frame=milk.root)
        ),
        arm=left_or_only_arm(robot),
        pre_approach_cruise_linear_velocity=0.05,
        final_approach_cruise_linear_velocity=0.02,
    )

    expand(action, extensions)

    assert [
        pose.cruise_linear_velocity for pose in nodes_of_type(action, CartesianPose)
    ] == [
        action.pre_approach_cruise_linear_velocity,
        action.final_approach_cruise_linear_velocity,
    ]


@pytest.fixture
def robot_without_differential_drive_context(multiple_robot_apartment_context):
    """
    The multi-robot context, skipped for a robot with a differential drive, which every
    executor drives with a goal of its own.
    """
    world, robot, extensions = multiple_robot_apartment_context
    if isinstance(robot.drive, DifferentialDrive):
        pytest.skip(f"{type(robot).__name__} drives differentially")
    return multiple_robot_apartment_context


def test_navigating_drives_the_base_towards_what_it_should_face(
    robot_without_differential_drive_context,
):
    """
    Navigating commands the base pose, and runs nothing else.
    """
    _, robot, extensions = robot_without_differential_drive_context
    action = NavigateAction(planar_goal_pose=Pose2Dimensional())

    statechart_of(robot_executor(extensions), action)

    [drive] = nodes_of_type(action, HolonomicBaseGoal)
    assert drive.mobile_base is robot.mobile_base


def test_navigating_writes_the_odometry_when_simulated(
    robot_without_differential_drive_context,
):
    """
    A simulated run has no drive to follow a pose, so it sets the odometry itself.
    """
    _, _, extensions = robot_without_differential_drive_context
    action = NavigateAction(planar_goal_pose=Pose2Dimensional())

    expand(action, extensions)

    assert len(nodes_of_type(action, SetOdometry)) == 1
    assert nodes_of_type(action, HolonomicBaseGoal) == []


def test_navigating_drives_the_base_when_physically_simulated(
    robot_without_differential_drive_context,
):
    """
    A robot whose wheels have to carry it cannot be put at a pose by saying so, which is
    why performing in physics is told apart from performing kinematically.
    """
    _, robot, extensions = robot_without_differential_drive_context
    action = NavigateAction(planar_goal_pose=Pose2Dimensional())

    statechart_of(physically_simulated_executor(extensions), action)

    assert nodes_of_type(action, SetOdometry) == []
    [drive] = nodes_of_type(action, HolonomicBaseGoal)
    assert drive.mobile_base is robot.mobile_base


# %% a robot that does not move its whole body stands still while it moves an arm


def arm_and_look_actions(robot: AbstractRobot) -> list[Action]:
    """
    :return: One of every action that moves an arm or the head while the base is meant
        to stand.
    """
    arm = left_or_only_arm(robot)
    return [
        MoveManipulatorAction(
            goal_pose=Pose3Dimensional(),
            arm=arm,
            allow_gripper_collision=False,
        ),
        FollowToolCenterPointPathAction(
            target_locations=PoseTrajectory(poses=[Pose3Dimensional()]), arm=arm
        ),
        LookAtAction(look_target=Pose3Dimensional()),
    ]


def test_moving_an_arm_or_looking_holds_the_base_of_a_robot_that_stands_still(
    multiple_robot_apartment_context,
):
    """
    A goal relative to the robot is bound when it starts, so a base that collision
    avoidance pushes afterwards carries the goal away from its target.
    """
    world, robot, extensions = multiple_robot_apartment_context
    with world.modify_world():
        robot.mobile_base.full_body_controlled = False

    for action in arm_and_look_actions(robot):
        expand(action, extensions)

        [hold_base] = nodes_of_type(action, HoldPose)
        assert hold_base.kinematic_chain.root == world.root
        assert hold_base.kinematic_chain.tip == robot.root
        assert hold_base.weight == DefaultWeights.WEIGHT_ABOVE_COLLISION_AVOIDANCE


def test_moving_an_arm_or_looking_leaves_a_full_body_controlled_base_free(
    multiple_robot_apartment_context,
):
    """
    A robot that may move its whole body drives while it reaches, so its base is not
    held.
    """
    world, robot, extensions = multiple_robot_apartment_context
    with world.modify_world():
        robot.mobile_base.full_body_controlled = True

    for action in arm_and_look_actions(robot):
        expand(action, extensions)

        assert nodes_of_type(action, HoldPose) == []


# %% sending the fingers to a width


def test_fingers_sent_to_a_width_are_given_the_distance_between_their_facing_points(
    multiple_robot_apartment_context,
) -> None:
    """
    The distance between the fingertips is what Giskard is given, so it finds the joint
    positions that realise it rather than being told them.
    """
    _, robot, extensions = multiple_robot_apartment_context
    gripper = left_or_only_arm(robot).end_effector
    action = MoveFingersToWidthAction(two_finger_gripper=gripper, width=0.04)

    statechart_of(physically_simulated_executor(extensions), action)

    goal = action.goal
    assert isinstance(goal, MoveGripper)
    assert goal.two_finger_gripper is gripper
    assert goal.width == action.width


def test_a_squeeze_sends_the_fingers_past_the_width(
    multiple_robot_apartment_context,
) -> None:
    """
    A squeeze sends each finger past the width by the squeeze.
    """
    _, robot, extensions = multiple_robot_apartment_context
    gripper = left_or_only_arm(robot).end_effector
    width = 0.04
    squeeze = 0.001
    touching = MoveFingersToWidthAction(two_finger_gripper=gripper, width=width)
    pressing = MoveFingersToWidthAction(
        two_finger_gripper=gripper, width=width, squeeze=squeeze
    )

    statechart_of(physically_simulated_executor(extensions), touching)
    statechart_of(physically_simulated_executor(extensions), pressing)

    assert pressing.goal.width == pytest.approx(touching.goal.width - 2 * squeeze)


def test_fingers_squeezing_an_object_are_done_once_it_stops_them(
    multiple_robot_apartment_context,
) -> None:
    """
    A squeeze sends the fingers into the object, which they never reach, so fingers that
    stopped moving against it count as done.
    """
    _, robot, extensions = multiple_robot_apartment_context
    gripper = left_or_only_arm(robot).end_effector
    pressing = MoveFingersToWidthAction(
        two_finger_gripper=gripper, width=0.04, squeeze=0.001
    )

    statechart_of(physically_simulated_executor(extensions), pressing)

    assert pressing.goal.tolerate_finger_stall


def test_fingers_sent_only_to_a_width_have_to_reach_it(
    multiple_robot_apartment_context,
) -> None:
    """
    Fingers sent only to a width do not settle for stalling before they reach it.
    """
    _, robot, extensions = multiple_robot_apartment_context
    gripper = left_or_only_arm(robot).end_effector
    touching = MoveFingersToWidthAction(two_finger_gripper=gripper, width=0.04)

    statechart_of(physically_simulated_executor(extensions), touching)

    assert not touching.goal.tolerate_finger_stall


def test_fingers_sent_to_a_width_stand_that_far_apart(
    multiple_robot_apartment_context,
):
    """
    The fingertips end up the width apart, whether the fingers slide or swing on hinges.
    """
    _, robot, extensions = multiple_robot_apartment_context
    gripper = left_or_only_arm(robot).end_effector
    action = MoveFingersToWidthAction(two_finger_gripper=gripper, width=0.04)

    run_plan(action, extensions)

    assert gripper.fingertips.separation == pytest.approx(
        action.width, abs=action.threshold
    )


def test_fingers_are_not_sent_wider_than_their_gripper_opens(
    multiple_robot_apartment_context,
):
    """
    Sending the fingers wider than the gripper opens is rejected.
    """
    _, robot, extensions = multiple_robot_apartment_context
    gripper = left_or_only_arm(robot).end_effector
    action = MoveFingersToWidthAction(
        two_finger_gripper=gripper, width=gripper.separation_when_open + 0.01
    )

    with pytest.raises(WidthBeyondGripperOpening):
        statechart_of(physically_simulated_executor(extensions), action)


def test_fingers_may_be_sent_as_wide_as_their_gripper_opens(
    multiple_robot_apartment_context,
) -> None:
    """
    The fingers may be sent exactly as wide as the gripper opens.
    """
    _, robot, extensions = multiple_robot_apartment_context
    gripper = left_or_only_arm(robot).end_effector
    action = MoveFingersToWidthAction(
        two_finger_gripper=gripper, width=gripper.separation_when_open
    )

    statechart_of(physically_simulated_executor(extensions), action)

    assert isinstance(action.goal, MoveGripper)


# %% what holds a picked object


def branch_moves_of(nodes: list[StatechartNode]) -> list[MoveBranch]:
    """
    :return: The nodes among `nodes` that move a body under a new parent.
    """
    return [node for node in nodes if isinstance(node, MoveBranch)]


def test_a_kinematically_simulated_pick_is_held_by_the_world(
    multiple_robot_apartment_context,
):
    """
    Nothing in a world moved kinematically holds an object, so the object is put under
    the gripper for it to be held at all.
    """
    world, robot, extensions = multiple_robot_apartment_context
    milk = world.get_semantic_annotations_by_type(semantic_annotation_type=Milk)[0]
    arm = right_or_only_arm(robot)
    pick_up = PickUpAction(grasp_candidate=milk.grasp_candidates()[0], arm=arm)

    [attaching] = branch_moves_of(motion_nodes_of(pick_up, extensions))

    assert attaching.branch_root is milk.root
    assert attaching.new_parent is arm.end_effector.tool_frame


def test_a_physically_simulated_pick_is_held_by_its_own_grip(
    multiple_robot_apartment_context,
):
    """
    The pads hold the object in physics, so putting it under the gripper as well would
    hold it whether or not the grasp did.
    """
    world, robot, extensions = multiple_robot_apartment_context
    milk = world.get_semantic_annotations_by_type(semantic_annotation_type=Milk)[0]
    pick_up = PickUpAction(
        grasp_candidate=milk.grasp_candidates()[0], arm=right_or_only_arm(robot)
    )

    assert branch_moves_of(motion_nodes_in_physics_of(pick_up, extensions)) == []


def test_a_physically_simulated_place_is_released_by_its_own_grip(
    multiple_robot_apartment_context,
):
    """
    Releasing is the same move the other way, and in physics the pads opening is what
    lets the object go, so the model is left alone here too.
    """
    world, robot, extensions = multiple_robot_apartment_context
    milk = world.get_semantic_annotations_by_type(semantic_annotation_type=Milk)[0]
    plan = Sequence(
        nodes=[
            PickUpAction(
                grasp_candidate=milk.grasp_candidates()[0], arm=right_or_only_arm(robot)
            ),
            PlaceAction(
                arm=right_or_only_arm(robot),
                graspable=milk,
                goal_pose=Pose3Dimensional.from_xyz_rpy(
                    x=1, y=1, z=0.8, reference_frame=world.root
                ),
            ),
        ]
    )

    assert branch_moves_of(motion_nodes_in_physics_of(plan, extensions)) == []


# %% cups to pick up and carry


def add_cup(
    world: World, name: str, world_T_cup: HomogeneousTransformationMatrix3Dimensional
) -> Cup:
    """
    :param world: The world the cup is added to.
    :param name: The name of the body of the cup.
    :param world_T_cup: Where the cup hovers.
    :return: The annotation of a cup fixed to the root of `world`.
    """
    shapes = ShapeCollection(shapes=[Cylinder(width=0.08, height=0.07)])
    body = Body(name=PrefixedName(name=name), collision=shapes, visual=shapes)
    cup = Cup(root=body)
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        world.add_connection(
            connection=FixedConnection(
                parent=world.root,
                child=body,
                parent_T_connection_expression=world_T_cup,
            )
        )
        world.add_semantic_annotation(semantic_annotation=cup)
    return cup


def cup_in_reach(robot: AbstractRobot, name: str, roll: float = 0.0) -> Cup:
    """
    Stands `robot` facing along the world's x-axis, with a new cup ahead of it and to
    its left.

    :param robot: The robot that is to reach the cup.
    :param name: The name of the body of the cup.
    :param roll: How far the cup is tilted about the world's x-axis.
    :return: The cup.
    """
    world = robot._world
    cup = add_cup(
        world,
        name,
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1, y=-2, z=0.8, roll=roll, reference_frame=world.root
        ),
    )
    # A Stretch keeps its heading while it reaches, so it stands behind the cup, where
    # its arm already points at it.
    world_P_stand = (0.45, -2.0, 0) if isinstance(robot, Stretch) else (0.3, -2.3, 0)
    robot.root.parent_connection.origin = stand_facing(
        robot, world_P_stand, (1.3, world_P_stand[1], 0), world
    )
    world.notify_state_change()
    return cup


def test_a_pick_up_from_above_comes_down_onto_the_objects_origin(
    multiple_robot_apartment_context,
):
    """
    A pick-up from above grasps the cup at its origin, approaching along the cup's
    negative z-axis.
    """
    world, robot, extensions = multiple_robot_apartment_context
    cup = cup_in_reach(robot, "cup")
    arm = left_or_only_arm(robot)

    pick_up = PickUpAction.from_above(graspable=cup, arm=arm)

    cup_T_grasp = pick_up.grasp_candidate.grasp_pose
    assert pick_up.grasp_candidate.graspable is cup
    assert pick_up.arm is arm
    assert cup_T_grasp.reference_frame is cup.root
    np.testing.assert_allclose(cup_T_grasp.position.to_np()[:3], [0, 0, 0])
    np.testing.assert_allclose(
        cup_T_grasp.rotation_matrix.to_np()[:3, 0], [0, 0, -1], atol=1e-9
    )


# %% carrying held objects upright


def tilt_from_upright(body: Body) -> float:
    """
    :param body: The body to measure.
    :return: The angle in radians between the z-axis of `body` and the world's z-axis.
    """
    up_in_world = body.global_pose.to_np()[:3, 2]
    return float(np.arccos(np.clip(up_in_world[2], -1.0, 1.0)))


def cup_held_tilted(robot: AbstractRobot) -> Cup:
    """
    :param robot: The robot that holds the cup.
    :return: A cup fixed below the tool frame of the left or only gripper of `robot`,
        its z-axis tilted away from the world's z-axis.
    """
    world = robot._world
    tool_frame = left_or_only_arm(robot).end_effector.tool_frame
    shapes = ShapeCollection(shapes=[Cylinder(width=0.08, height=0.07)])
    body = Body(name=PrefixedName(name="held_cup"), collision=shapes, visual=shapes)
    cup = Cup(root=body)
    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        world.add_connection(
            connection=FixedConnection(
                parent=tool_frame,
                child=body,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    roll=0.4, pitch=0.3, reference_frame=tool_frame
                ),
            )
        )
        world.add_semantic_annotation(semantic_annotation=cup)
    return cup


def drive_ahead(robot: AbstractRobot) -> NavigateAction:
    """
    :param robot: The robot that drives.
    :return: The drive moving `robot` a short way.
    """
    return NavigateAction(
        planar_goal_pose=Pose2Dimensional.from_xy_yaw(x=0.3, reference_frame=robot.root)
    )


def test_a_tilted_cup_in_a_gripper_ends_upright(multiple_robot_apartment_context):
    """
    A cup held before the plan starts is turned upright during the drive.
    """
    _, robot, extensions = multiple_robot_apartment_context
    cup = cup_held_tilted(robot)
    carry = CarryAction(
        navigate=drive_ahead(robot), holding_arms=[left_or_only_arm(robot)]
    )

    run_plan(carry, extensions)

    assert tilt_from_upright(cup.root) <= carry.upright_threshold


def test_a_cup_picked_up_earlier_in_the_plan_ends_upright(
    multiple_robot_apartment_context,
):
    """
    The carry expands before the pick-up runs and finds the cup when it starts.
    """
    _, robot, extensions = multiple_robot_apartment_context
    cup = cup_in_reach(robot, "tilted_cup", roll=0.3)
    arm = left_or_only_arm(robot)
    carry = CarryAction(navigate=drive_ahead(robot), holding_arms=[arm])

    run_plan(
        Sequence(nodes=[PickUpAction.from_above(graspable=cup, arm=arm), carry]),
        [*extensions, PlanRewriting(transformations=[ParkArmsBeforeFirstAction()])],
    )

    # The cup is held with the orientation error the gripper reached its grasp with.
    assert (
        tilt_from_upright(cup.root)
        <= carry.upright_threshold + PickUpAction.orientation_threshold
    )


def test_a_robot_holding_nothing_drives_with_its_arms_parked(
    multiple_robot_apartment_context,
) -> None:
    """
    Without a holding arm, the drive and the parking of every arm are all a carry does.
    """
    _, robot, extensions = multiple_robot_apartment_context
    carry = CarryAction(navigate=drive_ahead(robot), holding_arms=[])

    run_plan(carry, extensions)

    navigate, park_arms = carry.nodes
    assert navigate is carry.navigate
    assert isinstance(park_arms, ParkArmsAction)
    assert park_arms.arms == robot.all_arms


def test_only_the_arms_holding_nothing_are_parked(
    multiple_robot_apartment_context,
) -> None:
    """
    A holding arm stays out of the parking, which would swing its object around.
    """
    _, robot, extensions = multiple_robot_apartment_context
    cup_held_tilted(robot)
    holding_arm = left_or_only_arm(robot)
    carry = CarryAction(navigate=drive_ahead(robot), holding_arms=[holding_arm])

    run_plan(carry, extensions)

    parked_arms = [
        arm
        for node in carry.nodes
        if isinstance(node, ParkArmsAction)
        for arm in node.arms
    ]
    assert parked_arms == [arm for arm in robot.all_arms if arm is not holding_arm]


def test_a_carry_holds_all_its_steps_once_it_expanded(
    multiple_robot_apartment_context,
) -> None:
    """
    Nothing is held yet when the carry expands, and it needs no step added later.
    """
    _, robot, extensions = multiple_robot_apartment_context
    arm = left_or_only_arm(robot)
    carry = CarryAction(navigate=drive_ahead(robot), holding_arms=[arm])

    expand(carry, extensions)

    assert carry.nodes[0] is carry.navigate
    assert [
        node.end_effector
        for node in carry.nodes
        if isinstance(node, KeepHeldBodyUpright)
    ] == [arm.end_effector]


def test_an_arm_with_nothing_below_its_tool_frame_is_not_parked(
    multiple_robot_apartment_context,
) -> None:
    """
    An object contact alone carries is not in the world model, so its arm has to stay
    where the plan left it.
    """
    world, robot, extensions = multiple_robot_apartment_context
    arm = left_or_only_arm(robot)
    tool_frame = arm.end_effector.tool_frame
    world_R_tool_before = tool_frame.global_pose.to_np()[:3, :3]
    up_in_tool = world_R_tool_before.T @ np.array([0.0, 0.0, 1.0])
    carry = CarryAction(navigate=drive_ahead(robot), holding_arms=[arm])

    run_plan(carry, extensions)

    up_in_world = tool_frame.global_pose.to_np()[:3, :3] @ up_in_tool
    assert np.arccos(np.clip(up_in_world[2], -1.0, 1.0)) <= carry.upright_threshold
    assert arm not in [
        parked
        for node in carry.nodes
        if isinstance(node, ParkArmsAction)
        for parked in node.arms
    ]


def test_a_cup_picked_up_by_a_statement_ends_upright(
    multiple_robot_apartment_context,
) -> None:
    """
    The pick-up is grounded only when it starts, after the carry joined the plan.
    """
    _, robot, extensions = multiple_robot_apartment_context
    cup = cup_in_reach(robot, "tilted_cup", roll=0.3)
    arm = left_or_only_arm(robot)
    carry = CarryAction(navigate=drive_ahead(robot), holding_arms=[arm])

    run_plan(
        Sequence(
            nodes=[
                a(PickUpAction)(
                    grasp_candidate=PickUpAction.from_above(
                        graspable=cup, arm=arm
                    ).grasp_candidate,
                    arm=arm,
                ),
                carry,
            ]
        ),
        [*extensions, PlanRewriting(transformations=[ParkArmsBeforeFirstAction()])],
    )

    # The cup is held with the orientation error the gripper reached its grasp with.
    assert (
        tilt_from_upright(cup.root)
        <= carry.upright_threshold + PickUpAction.orientation_threshold
    )


def test_a_carry_grounded_from_a_statement_ends_upright(
    multiple_robot_apartment_context,
) -> None:
    """
    The monitor giving up on a grounded carry watches its arm steps too, so it does not
    fire once the drive arrived while the arms still move.
    """
    _, robot, extensions = multiple_robot_apartment_context
    cup = cup_held_tilted(robot)

    run_plan(
        Sequence(
            nodes=[
                a(CarryAction)(
                    navigate=a(NavigateAction)(
                        planar_goal_pose=drive_ahead(robot).planar_goal_pose
                    ),
                    holding_arms=[left_or_only_arm(robot)],
                )
            ]
        ),
        extensions,
    )

    assert tilt_from_upright(cup.root) <= CarryAction.upright_threshold


def test_a_carry_runs_where_the_statechart_was_received(
    multiple_robot_apartment_context,
) -> None:
    """
    Giskard ticks a statechart it received through JSON, in a context that does not hold
    the robot, and reports the state of as many nodes as the sender holds.
    """
    world, robot, extensions = multiple_robot_apartment_context
    cup = cup_held_tilted(robot)
    carry = CarryAction(
        navigate=drive_ahead(robot), holding_arms=[left_or_only_arm(robot)]
    )
    sender = simulated_executor(extensions)
    sent = statechart_of(sender, carry)
    sender.prepare(statechart=sent)
    receiver = StatechartExecutor(
        context=StatechartContext(world=world), extensions=[MotionControl()]
    )

    received = Statechart.from_json(
        data=json.loads(json.dumps(sent.to_json())),
        context=receiver.context,
        world=world,
        **WorldEntityWithIDKwargsTracker.from_world(world=world).create_kwargs(),
    )
    receiver.compile(statechart=received)
    receiver.tick_until_end(timeout=10_000)

    assert len(received.nodes) == len(sent.nodes)
    assert tilt_from_upright(cup.root) <= carry.upright_threshold


def test_a_placing_carries_its_object_to_where_it_stands(
    multiple_robot_apartment_context,
) -> None:
    """
    The carry is the first of the steps, before the robot turns towards the target and
    places.
    """
    _, robot, extensions = multiple_robot_apartment_context
    cup = cup_held_tilted(robot)
    target = Pose3Dimensional.from_xyz_rpy(x=0.8, z=0.8, reference_frame=robot.root)
    move_and_place = MoveAndPlaceAction(
        carry=CarryAction(
            navigate=drive_ahead(robot), holding_arms=[left_or_only_arm(robot)]
        ),
        face_and_look_at=FaceAndLookAtAction(
            face_at=FaceAtAction(look_target=target),
            look_at=LookAtAction(look_target=target),
        ),
        place=PlaceAction(arm=left_or_only_arm(robot), graspable=cup, goal_pose=target),
    )

    expand(move_and_place, extensions)

    assert move_and_place.nodes[0] is move_and_place.carry


# %% both arms handling objects at once


@dataclass(kw_only=True)
class CupForEachArm:
    """
    A two-armed robot whose base moves with its arms, with one cup for each arm to pick
    up.
    """

    world: World
    """
    The world holding the robot and the cups.
    """

    context_extensions: list[ContextExtension]
    """
    The context extensions the plans of the robot read.
    """

    pick_ups: list[PickUpAction]
    """
    The pick-up of each cup, the nearer cup with the left arm and the farther one with
    the right arm.
    """

    def extensions_parking_first(self) -> list[ContextExtension]:
        """
        :return: The context extensions of the plans of the robot, parking its arms
            before the first action of a plan.
        """
        return [
            *self.context_extensions,
            PlanRewriting(transformations=[ParkArmsBeforeFirstAction()]),
        ]

    def places(self) -> list[PlaceAction]:
        """
        :return: The actions that set each cup down to the side of where it is now, the
            first far away and the second close by, so that one gripper opens while the
            other arm is still on its way. Far away is as far as Tiago's left arm reaches
            while the right one moves too.
        """
        return [
            PlaceAction(
                arm=pick_up.arm,
                graspable=pick_up.grasp_candidate.graspable,
                goal_pose=self.world.transform(
                    spatial_object=Pose3Dimensional.from_xyz_rpy(
                        y=sideways_distance,
                        reference_frame=pick_up.grasp_candidate.graspable.root,
                    ),
                    target_frame=self.world.root,
                ),
            )
            for pick_up, sideways_distance in zip(self.pick_ups, [0.2, -0.02])
        ]


@pytest.fixture
def cup_for_each_arm(multiple_robot_apartment_context) -> CupForEachArm:
    """
    A robot with two arms standing before two cups out of reach, one nearer than the
    other, with one pick-up of a cup for each arm.
    """
    world, robot, extensions = multiple_robot_apartment_context
    left_arm = robot.get_left_arm_if_specified()
    right_arm = robot.get_right_arm_if_specified()
    if left_arm is None or right_arm is None:
        pytest.skip(f"{type(robot).__name__} has no left and right arm")
    robot.mobile_base.full_body_controlled = True
    robot.root.parent_connection.origin = stand_facing(
        robot, (0.3, -2, 0), (1.3, -2, 0), world
    )
    world.notify_state_change()
    # The cups are out of reach and at different distances, so the base has to move
    # and one arm is done before the other. They stand low and turned 2.1 rad for
    # Tiago's grippers, which are long and mounted turned by about that on the wrist.
    near_cup = add_cup(
        world,
        "near_cup",
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1.2, y=-1.8, z=0.7, yaw=2.1, reference_frame=world.root
        ),
    )
    far_cup = add_cup(
        world,
        "far_cup",
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=1.5, y=-2.2, z=0.7, yaw=2.1, reference_frame=world.root
        ),
    )
    return CupForEachArm(
        world=world,
        context_extensions=extensions,
        pick_ups=[
            PickUpAction.from_above(graspable=near_cup, arm=left_arm),
            PickUpAction.from_above(graspable=far_cup, arm=right_arm),
        ],
    )


def test_a_gripper_closes_at_its_grasp_although_the_other_arm_is_moving(
    cup_for_each_arm: CupForEachArm,
) -> None:
    """
    Each gripper closes on its cup's grasp although the other arm still moves.
    """
    run_plan(
        Parallel(nodes=cup_for_each_arm.pick_ups),
        cup_for_each_arm.extensions_parking_first(),
    )

    world = cup_for_each_arm.world
    for pick_up in cup_for_each_arm.pick_ups:
        # A goal puts the point the fingers meet at on the grasp, not the tool frame.
        np.testing.assert_allclose(
            grasp_point_of(pick_up.arm),
            world.transform(
                spatial_object=pick_up.grasp_candidate.grasp_pose,
                target_frame=world.root,
            )
            .position.to_np()
            .flatten()[:3],
            atol=pick_up.position_threshold,
        )


def test_a_gripper_opens_at_its_place_target_although_the_other_arm_is_moving(
    cup_for_each_arm: CupForEachArm,
) -> None:
    """
    Two places running in parallel each leave their own cup at their own target.
    """
    # One after the other, so that both cups sit in their grippers at their grasps.
    run_plan(
        Sequence(nodes=cup_for_each_arm.pick_ups),
        cup_for_each_arm.extensions_parking_first(),
    )
    places = cup_for_each_arm.places()

    run_plan(Parallel(nodes=places), cup_for_each_arm.context_extensions)

    for place, pick_up in zip(places, cup_for_each_arm.pick_ups):
        np.testing.assert_allclose(
            pick_up.grasp_candidate.graspable.root.global_pose.position.to_np()[:3],
            place.goal_pose.position.to_np()[:3],
            atol=2 * place.position_threshold,
        )


# %% the gripper while its object is reattached


def allowances_while_reattaching(
    plan: StatechartNode,
    extensions: list[ContextExtension],
    end_effector: EndEffector,
    max_ticks: int = 5000,
) -> list[bool]:
    """
    Run `plan` simulated, tick by tick, until it succeeded.

    :param plan: The plan to run, which moves one body under a new parent.
    :param extensions: The context extensions of the plan.
    :param end_effector: The end effector touching the moved body.
    :param max_ticks: How many ticks `plan` is given to succeed.
    :return: For every tick after which the body was still being moved, whether
        `end_effector` was allowed to touch its surroundings, which is what the
        collision check of the next tick reads.
    """
    executor = simulated_executor(extensions)
    executor.compile(statechart=statechart_of(executor, plan))
    [reattaching] = branch_moves_of(plan.descendants)
    allowances = []
    for _ in range(max_ticks):
        if plan.life_cycle_state == LifeCycleValue.SUCCEEDED:
            break
        executor.tick()
        if reattaching.life_cycle_state == LifeCycleValue.RUNNING:
            allowances.append(
                any(
                    isinstance(rule, AllowCollisionForEndEffector)
                    and rule.end_effector is end_effector
                    for rule in executor.context.world.collision_manager.temporary_rules
                )
            )
    assert plan.life_cycle_state == LifeCycleValue.SUCCEEDED
    return allowances


def test_a_gripper_may_touch_its_surroundings_while_its_grasp_is_reattached(
    cup_for_each_arm: CupForEachArm,
) -> None:
    """
    The gripper is closed around the object, touching whatever the object rests on, from
    closing to lifting, so the moment the object is put under it is no exception.
    """
    pick_up = cup_for_each_arm.pick_ups[0]

    allowances = allowances_while_reattaching(
        pick_up, cup_for_each_arm.extensions_parking_first(), pick_up.arm.end_effector
    )

    assert allowances == [True]


def test_a_gripper_may_touch_its_surroundings_while_its_release_is_reattached(
    cup_for_each_arm: CupForEachArm,
) -> None:
    """
    The gripper still surrounds the object it has just let go of when the object is put
    back under the world.
    """
    pick_up = cup_for_each_arm.pick_ups[0]
    run_plan(pick_up, cup_for_each_arm.extensions_parking_first())
    place = cup_for_each_arm.places()[0]

    allowances = allowances_while_reattaching(
        place, cup_for_each_arm.context_extensions, pick_up.arm.end_effector
    )

    assert allowances == [True]
