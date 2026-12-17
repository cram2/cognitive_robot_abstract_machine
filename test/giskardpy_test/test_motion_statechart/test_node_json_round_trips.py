"""
Every motion statechart node class sent through JSON inside a statechart.
"""

from __future__ import annotations

import pytest
from typing_extensions import Any

from cramph.context import StatechartContext
from cramph.executor import StatechartExecutor
from cramph.node import StatechartNode
from giskardpy import motion_statechart
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart import ros2_nodes
from giskardpy.motion_statechart.tasks.drive_tasks import (
    DifferentialDriveBaseGoal,
    HolonomicBaseGoal,
    WalkingBaseGoal,
    BaseHeading,
    BaseOrientation,
    BasePosition,
    BaseTurnTowardsGoalPosition,
    DrivenBaseTask,
    PacedBaseOrientation,
    PacedBasePosition,
    PacedBaseTurnTowardsGoalPosition,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import (
    CartesianPoseStraight,
    CartesianOrientation,
    CartesianPose,
    CartesianPosition,
    CartesianPositionStraight,
    CartesianPositionTrajectory,
    DistanceAlongAxis,
    HoldOrientation,
    HoldPose,
    RigidCoupling,
)
from giskardpy.motion_statechart.monitors.collision_monitors import (
    ExternalCollisionDistanceMonitor,
    SelfCollisionDistanceMonitor,
)
from giskardpy.motion_statechart.tasks.collision_avoidance import (
    ExternalCollisionAvoidance,
    SelfCollisionAvoidance,
    SetInitialTemporaryCollisionRules,
    UpdateTemporaryCollisionRules,
    _CancelBecauseCollisionViolated,
    _CancelBecauseExternalCollisionViolated,
    _CancelBecauseSelfCollisionViolated,
    _CollisionAvoidanceTask,
    _ExternalCollisionAvoidanceTask,
    _SelfCollisionAvoidanceTask,
)
from giskardpy.motion_statechart.tasks.gripper import (
    MoveFingersToJointState,
    MoveGripper,
)
from giskardpy.motion_statechart.tasks.grasped_mechanism import (
    ArticulateGraspedMechanism,
)
from giskardpy.motion_statechart.tasks.cylinder_insertion import (
    InsertCylinder,
    StayOnLineTask,
)
from giskardpy.motion_statechart.graph_node import (
    EndMotion,
    StructureCopyMotionStatechartNode,
    Task,
)
from giskardpy.motion_statechart.monitors.cartesian_monitors import (
    DistanceToLine,
    OrientationReached,
    PointingAt,
    PoseReached,
    PositionReached,
    VectorsAligned,
)
from giskardpy.motion_statechart.monitors.feature_monitors import (
    AngleMonitor,
    DistanceMonitor,
    FeatureFunctionMonitor,
    HeightMonitor,
    PerpendicularMonitor,
)
from giskardpy.motion_statechart.monitors.joint_monitors import JointPositionReached
from giskardpy.motion_statechart.monitors.monitors import LocalMinimumReached
from giskardpy.motion_statechart.monitors.overwrite_state_monitors import (
    SetOdometry,
    SetSeedConfiguration,
)
from giskardpy.motion_statechart.monitors.grasp_monitors import (
    CancelBecauseObjectNotHeld,
    HoldingObject,
    StillGrasping,
)
from giskardpy.motion_statechart.monitors.sensor_monitors import PassageClear
from giskardpy.motion_statechart.monitors.progress_monitors import (
    AnyMonitoredTaskShortOfItsGoal,
    NoMonitoredTaskApproachingItsGoal,
    Stalled,
    StillProgressing,
    _CancelBecauseNoProgress,
)
from giskardpy.motion_statechart.tasks.align_planes import (
    AlignPlanes,
    KeepHeldBodyUpright,
)
from giskardpy.motion_statechart.tasks.feature_functions import (
    AlignPerpendicular,
    AngleGoal,
    DistanceGoal,
    HeightGoal,
    ReachPoint,
)
from giskardpy.motion_statechart.tasks.balance_tasks import CenterOfMassOverTheFeet
from giskardpy.motion_statechart.tasks.grasp_bar import GraspBar
from giskardpy.motion_statechart.tasks.joint_tasks import (
    JointPositionList,
    JointVelocityLimit,
)
from giskardpy.motion_statechart.tasks.pointing import (
    Pointing,
    PointingCone,
)
from giskardpy.motion_statechart.tasks.weight_scaling_goals import MaxManipulability
from giskardpy.motion_statechart.tasks.wiggle_insert import WiggleInsert
from giskardpy.qp.qp_controller_config import QPControllerConfig
from semantic_digital_twin.adapters.sensors.lidar import Lidar
from semantic_digital_twin.robots.robot_parts import MobileBase
from semantic_digital_twin.robots.walking import StandingBalance, WalkingPace
from semantic_digital_twin.collision_checking.collision_rules import (
    AvoidCollisionBetweenGroups,
)
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.robots.robot_parts import AbstractRobot, EndEffector
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    RotationMatrix,
    Vector3Dimensional,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    ActiveConnection1DOF,
    DifferentialDrive,
)
from semantic_digital_twin.world_description.world_entity import Body

from ..motion_control_context import create_context_with_motion_control
from ...statechart_json_round_trip import (
    NodeRoundTripCase,
    NodeRoundTripTests,
    WorldFixture,
    concrete_node_types,
)
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain

# %% what the nodes of the cases refer to


def _root(world: World) -> Body:
    return world.root


def _tip(world: World) -> Body:
    """
    :return: The tool frame of the right arm of the PR2.
    """
    return world.get_kinematic_structure_entity_by_name(name="r_gripper_tool_frame")


def _connection(world: World) -> ActiveConnection1DOF:
    """
    :return: The torso joint of the PR2.
    """
    return world.get_connection_by_name(name="torso_lift_joint")


def _robot(world: World) -> AbstractRobot:
    return world.get_semantic_annotations_by_type(
        semantic_annotation_type=AbstractRobot
    )[0]


def _lidar(world: World) -> Lidar:
    """
    :return: The lidar on the base of the PR2.
    """
    return world.get_semantic_annotations_by_type(semantic_annotation_type=Lidar)[0]


def _point(world: World) -> Point3Dimensional:
    return Point3Dimensional(0.1, 0.2, 0.3, reference_frame=_root(world))


def _tip_point(world: World) -> Point3Dimensional:
    return Point3Dimensional(0.0, 0.0, 0.1, reference_frame=_tip(world))


def _root_axis(world: World) -> Vector3Dimensional:
    return Vector3Dimensional.Z(reference_frame=_root(world))


def _tip_axis(world: World) -> Vector3Dimensional:
    return Vector3Dimensional.X(reference_frame=_tip(world))


def _pose(world: World) -> Pose3Dimensional:
    return Pose3Dimensional.from_xyz_rpy(x=0.1, yaw=0.2, reference_frame=_root(world))


def _transformation(world: World) -> HomogeneousTransformationMatrix3Dimensional:
    return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=0.1, yaw=0.2, reference_frame=_root(world)
    )


def _orientation(world: World) -> RotationMatrix:
    return RotationMatrix.from_rpy(yaw=0.2, reference_frame=_root(world))


def _joint_goal(world: World) -> JointPositionList:
    return JointPositionList(
        goal_state=JointState.from_mapping(mapping={_connection(world): 0.5})
    )


def _driven_base_node(
    node_type: type[DrivenBaseTask], world: World, **parameters: Any
) -> DrivenBaseTask:
    """
    :param parameters: The parameters `node_type` takes beyond those of every
        :class:`DrivenBaseTask`.
    :return: A node of `node_type` moving the base of the differential drive in `world`
        to a pose given in the drive's parent.
    """
    return node_type(
        driven_body=world.get_connections_by_type(connection_type=DifferentialDrive)[
            0
        ].child,
        goal_pose=_pose(world),
        parent_T_goal_reference_frame=HomogeneousTransformationMatrix3Dimensional(
            reference_frame=_root(world)
        ),
        **parameters,
    )


def _walking_pace() -> WalkingPace:
    """
    :return: A pace a base on legs walks up to a pose at.
    """
    return WalkingPace(
        slowing_rate=1.0,
        slowest_speed=0.1,
        fastest_speed=0.4,
        slowest_turn=0.2,
        fastest_turn=0.6,
        arrival_tolerance=0.05,
    )


def _collision_rule(world: World) -> AvoidCollisionBetweenGroups:
    return AvoidCollisionBetweenGroups(
        buffer_zone_distance=0.05,
        violated_distance=0.0,
        body_group_a=[_robot(world).root],
        body_group_b=[world.get_kinematic_structure_entity_by_name(name="environment")],
    )


# %% nodes of the cases


def _still_progressing_cancelling_the_motion(world: World) -> list[StatechartNode]:
    task = _joint_goal(world)
    still_progressing = StillProgressing(monitored_node=task)
    return [task, still_progressing, still_progressing.cancel_motion()]


def _still_grasping_cancelling_the_motion(world: World) -> list[StatechartNode]:
    closing = _joint_goal(world)
    still_grasping = StillGrasping.from_closing_step(
        two_finger_gripper=_robot(world).right_arm.end_effector,
        object_width=0.05,
        closing_step=closing,
    )
    return [
        closing,
        still_grasping,
        still_grasping.holding(),
        still_grasping.cancel_motion(),
    ]


def _external_collision_avoidance(world: World) -> list[StatechartNode]:
    return [ExternalCollisionAvoidance(robot=_robot(world))]


def _self_collision_avoidance(world: World) -> list[StatechartNode]:
    return [SelfCollisionAvoidance(robot=_robot(world))]


def _feature_fields(world: World) -> dict[str, KinematicChain]:
    """
    :param world: The world the features are taken from.
    :return: The keyword arguments giving a feature node its kinematic chain.
    """
    return {"kinematic_chain": KinematicChain(root=_root(world), tip=_tip(world))}


def _cartesian_cases() -> list[NodeRoundTripCase]:
    """
    :return: The cases of the nodes with a goal in Cartesian space.
    """
    return [
        NodeRoundTripCase(
            node_type=CartesianPose,
            build_nodes=lambda world: [
                CartesianPose(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world)),
                    goal_pose=_pose(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=HolonomicBaseGoal,
            build_nodes=lambda world: [
                HolonomicBaseGoal(
                    mobile_base=world.get_semantic_annotations_by_type(
                        semantic_annotation_type=MobileBase
                    )[0],
                    goal_pose=_pose(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=CartesianPoseStraight,
            build_nodes=lambda world: [
                CartesianPoseStraight(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world)),
                    goal_pose=_pose(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        *[
            NodeRoundTripCase(
                node_type=node_type,
                build_nodes=lambda world, node_type=node_type: [
                    node_type(
                        kinematic_chain=KinematicChain(
                            root=_root(world), tip=_tip(world)
                        )
                    )
                ],
                world_fixture=WorldFixture.PR2_WORLD,
            )
            for node_type in [HoldOrientation, HoldPose, RigidCoupling]
        ],
        NodeRoundTripCase(
            node_type=CartesianPosition,
            build_nodes=lambda world: [
                CartesianPosition(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world)),
                    goal_point=_point(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=DistanceAlongAxis,
            build_nodes=lambda world: [
                DistanceAlongAxis(
                    root_link=_root(world),
                    reference_point=_point(world),
                    tip_point=_tip_point(world),
                    axis=_root_axis(world),
                    distance=0.1,
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=CartesianPositionStraight,
            build_nodes=lambda world: [
                CartesianPositionStraight(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world)),
                    goal_point=_point(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=CartesianPositionTrajectory,
            build_nodes=lambda world: [
                CartesianPositionTrajectory(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world)),
                    goal_points=[_point(world), _point(world)],
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=CartesianOrientation,
            build_nodes=lambda world: [
                CartesianOrientation(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world)),
                    goal_orientation=_orientation(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=DifferentialDriveBaseGoal,
            build_nodes=lambda world: [
                DifferentialDriveBaseGoal(
                    mobile_base=world.get_semantic_annotations_by_type(
                        semantic_annotation_type=MobileBase
                    )[0],
                    goal_pose=_pose(world),
                )
            ],
            world_fixture=WorldFixture.CYLINDER_BOT_DIFF_WORLD,
        ),
        *[
            NodeRoundTripCase(
                node_type=node_type,
                build_nodes=lambda world, node_type=node_type: [
                    _driven_base_node(node_type, world)
                ],
                world_fixture=WorldFixture.CYLINDER_BOT_DIFF_WORLD,
            )
            for node_type in [
                BasePosition,
                BaseOrientation,
                BaseHeading,
                BaseTurnTowardsGoalPosition,
            ]
        ],
        NodeRoundTripCase(
            node_type=WalkingBaseGoal,
            build_nodes=lambda world: [
                WalkingBaseGoal(
                    mobile_base=world.get_semantic_annotations_by_type(
                        semantic_annotation_type=MobileBase
                    )[0],
                    goal_pose=_pose(world),
                    pace=_walking_pace(),
                )
            ],
            world_fixture=WorldFixture.CYLINDER_BOT_DIFF_WORLD,
        ),
        *[
            NodeRoundTripCase(
                node_type=node_type,
                build_nodes=lambda world, node_type=node_type: [
                    _driven_base_node(node_type, world, pace=_walking_pace())
                ],
                world_fixture=WorldFixture.CYLINDER_BOT_DIFF_WORLD,
            )
            for node_type in [
                PacedBasePosition,
                PacedBaseOrientation,
                PacedBaseTurnTowardsGoalPosition,
            ]
        ],
        NodeRoundTripCase(
            node_type=AlignPlanes,
            build_nodes=lambda world: [
                AlignPlanes(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world)),
                    reference_normal=_root_axis(world),
                    tip_normal=_tip_axis(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=KeepHeldBodyUpright,
            build_nodes=lambda world: [
                KeepHeldBodyUpright(
                    root_link=_root(world),
                    end_effector=world.get_semantic_annotations_by_type(
                        semantic_annotation_type=EndEffector
                    )[0],
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=Pointing,
            build_nodes=lambda world: [
                Pointing(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world)),
                    goal_point=_point(world),
                    pointing_axis=_tip_axis(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=PointingCone,
            build_nodes=lambda world: [
                PointingCone(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world)),
                    goal_point=_point(world),
                    pointing_axis=_tip_axis(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=GraspBar,
            build_nodes=lambda world: [
                GraspBar(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world)),
                    tip_grasp_axis=_tip_axis(world),
                    bar_center=_point(world),
                    bar_axis=_root_axis(world),
                    bar_length=0.4,
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=WiggleInsert,
            build_nodes=lambda world: [
                WiggleInsert(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world)),
                    hole_point=_point(world),
                    hole_normal=_root_axis(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=InsertCylinder,
            build_nodes=lambda world: [
                InsertCylinder(
                    tip_link=_tip(world),
                    tip_P_tool=_tip_point(world),
                    hole_point=_point(world),
                    tip_V_axis=_tip_axis(world),
                    hole_normal=_root_axis(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=StayOnLineTask,
            build_nodes=lambda world: [
                StayOnLineTask(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world)),
                    tip_P_tool=_tip_point(world),
                    root_P_start=_point(world),
                    root_P_end=Point3Dimensional(
                        0.1, 0.2, 0.5, reference_frame=_root(world)
                    ),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=MaxManipulability,
            build_nodes=lambda world: [
                MaxManipulability(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world))
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=ArticulateGraspedMechanism,
            build_nodes=lambda world: [
                ArticulateGraspedMechanism(
                    environment_link=world.get_body_by_name(name="torso_lift_link"),
                    tip_link=world.get_semantic_annotations_by_type(
                        semantic_annotation_type=EndEffector
                    )[0].tool_frame,
                    goal_position=0.0,
                    holding_end_effector=world.get_semantic_annotations_by_type(
                        semantic_annotation_type=EndEffector
                    )[0],
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
    ]


def _feature_cases() -> list[NodeRoundTripCase]:
    return [
        NodeRoundTripCase(
            node_type=AlignPerpendicular,
            build_nodes=lambda world: [
                AlignPerpendicular(
                    **_feature_fields(world),
                    tip_normal=_tip_axis(world),
                    reference_normal=_root_axis(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=AngleGoal,
            build_nodes=lambda world: [
                AngleGoal(
                    **_feature_fields(world),
                    tip_vector=_tip_axis(world),
                    reference_vector=_root_axis(world),
                    lower_angle=0.1,
                    upper_angle=0.2,
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=DistanceGoal,
            build_nodes=lambda world: [
                DistanceGoal(
                    **_feature_fields(world),
                    tip_point=_tip_point(world),
                    reference_point=_point(world),
                    lower_limit=0.1,
                    upper_limit=0.2,
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=HeightGoal,
            build_nodes=lambda world: [
                HeightGoal(
                    **_feature_fields(world),
                    tip_point=_tip_point(world),
                    reference_point=_point(world),
                    lower_limit=0.1,
                    upper_limit=0.2,
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=ReachPoint,
            build_nodes=lambda world: [
                ReachPoint(
                    **_feature_fields(world),
                    tip_point=_tip_point(world),
                    reference_point=_point(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=PerpendicularMonitor,
            build_nodes=lambda world: [
                PerpendicularMonitor(
                    **_feature_fields(world),
                    tip_normal=_tip_axis(world),
                    reference_normal=_root_axis(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=AngleMonitor,
            build_nodes=lambda world: [
                AngleMonitor(
                    **_feature_fields(world),
                    tip_vector=_tip_axis(world),
                    reference_vector=_root_axis(world),
                    lower_angle=0.1,
                    upper_angle=0.2,
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=DistanceMonitor,
            build_nodes=lambda world: [
                DistanceMonitor(
                    **_feature_fields(world),
                    tip_point=_tip_point(world),
                    reference_point=_point(world),
                    lower_limit=0.1,
                    upper_limit=0.2,
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=HeightMonitor,
            build_nodes=lambda world: [
                HeightMonitor(
                    **_feature_fields(world),
                    tip_point=_tip_point(world),
                    reference_point=_point(world),
                    lower_limit=0.1,
                    upper_limit=0.2,
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
    ]


def _monitor_cases() -> list[NodeRoundTripCase]:
    """
    :return: The monitors whose JSON round trip is tested.
    """
    return [
        NodeRoundTripCase(
            node_type=PoseReached,
            build_nodes=lambda world: [
                PoseReached(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world)),
                    goal_pose=_transformation(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=PositionReached,
            build_nodes=lambda world: [
                PositionReached(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world)),
                    goal_point=_point(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=OrientationReached,
            build_nodes=lambda world: [
                OrientationReached(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world)),
                    goal_orientation=_orientation(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=PointingAt,
            build_nodes=lambda world: [
                PointingAt(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world)),
                    goal_point=_point(world),
                    pointing_axis=_tip_axis(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=VectorsAligned,
            build_nodes=lambda world: [
                VectorsAligned(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world)),
                    reference_normal=_root_axis(world),
                    tip_normal=_tip_axis(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=DistanceToLine,
            build_nodes=lambda world: [
                DistanceToLine(
                    kinematic_chain=KinematicChain(root=_root(world), tip=_tip(world)),
                    center_point=_point(world),
                    line_axis=_root_axis(world),
                    line_length=0.4,
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=JointPositionReached,
            build_nodes=lambda world: [
                JointPositionReached(connection=_connection(world), position=0.5)
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=LocalMinimumReached,
            build_nodes=lambda world: [LocalMinimumReached()],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=SetSeedConfiguration,
            build_nodes=lambda world: [
                SetSeedConfiguration(
                    seed_configuration=JointState.from_mapping(
                        mapping={_connection(world): 0.5}
                    )
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=SetOdometry,
            build_nodes=lambda world: [SetOdometry(base_pose=_transformation(world))],
            world_fixture=WorldFixture.CYLINDER_BOT_WORLD,
        ),
        NodeRoundTripCase(
            node_type=NoMonitoredTaskApproachingItsGoal,
            build_nodes=lambda world: [
                task := _joint_goal(world),
                NoMonitoredTaskApproachingItsGoal(monitored_tasks=[task]),
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=AnyMonitoredTaskShortOfItsGoal,
            build_nodes=lambda world: [
                task := _joint_goal(world),
                AnyMonitoredTaskShortOfItsGoal(monitored_tasks=[task]),
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=Stalled,
            build_nodes=lambda world: [
                task := _joint_goal(world),
                Stalled(monitored_node=task),
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=StillProgressing,
            build_nodes=_still_progressing_cancelling_the_motion,
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=_CancelBecauseNoProgress,
            build_nodes=_still_progressing_cancelling_the_motion,
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=StillGrasping,
            build_nodes=_still_grasping_cancelling_the_motion,
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=HoldingObject,
            build_nodes=_still_grasping_cancelling_the_motion,
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=CancelBecauseObjectNotHeld,
            build_nodes=_still_grasping_cancelling_the_motion,
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=PassageClear,
            build_nodes=lambda world: [
                PassageClear(
                    lidar=_lidar(world),
                    passage_start=_point(world),
                    passage_end=_tip_point(world),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
    ]


def _joint_and_base_cases() -> list[NodeRoundTripCase]:
    """
    :return: The joint, gripper and base nodes whose JSON round trip is tested.
    """
    return [
        NodeRoundTripCase(
            node_type=EndMotion,
            build_nodes=lambda world: [EndMotion()],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=Task,
            build_nodes=lambda world: [Task()],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=StructureCopyMotionStatechartNode,
            build_nodes=lambda world: [StructureCopyMotionStatechartNode()],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=JointPositionList,
            build_nodes=lambda world: [_joint_goal(world)],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=CenterOfMassOverTheFeet,
            build_nodes=lambda world: [
                CenterOfMassOverTheFeet(
                    robot_root=_robot(world).root,
                    feet=[world.get_body_by_name(name="r_gripper_palm_link")],
                    balance=StandingBalance(
                        foot_names=["r_gripper_palm_link"],
                        support_margin=0.05,
                        maximal_center_of_mass_speed=0.1,
                        maximal_center_of_mass_acceleration=0.5,
                    ),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=JointVelocityLimit,
            build_nodes=lambda world: [
                JointVelocityLimit(connections=[_connection(world)])
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=MoveGripper,
            build_nodes=lambda world: [
                MoveGripper(
                    two_finger_gripper=world.get_semantic_annotations_by_type(
                        semantic_annotation_type=EndEffector
                    )[0],
                    width=0.04,
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
        NodeRoundTripCase(
            node_type=MoveFingersToJointState,
            build_nodes=lambda world: [
                MoveFingersToJointState(
                    goal_state=world.get_semantic_annotations_by_type(
                        semantic_annotation_type=EndEffector
                    )[0].get_joint_state_by_type(state_type=GripperState.CLOSE),
                )
            ],
            world_fixture=WorldFixture.PR2_WORLD,
        ),
    ]


def _collision_cases() -> list[NodeRoundTripCase]:
    """
    :return: The collision nodes whose JSON round trip is tested.
    """
    return [
        NodeRoundTripCase(
            node_type=UpdateTemporaryCollisionRules,
            build_nodes=lambda world: [
                UpdateTemporaryCollisionRules(temporary_rules=[_collision_rule(world)])
            ],
            world_fixture=WorldFixture.CYLINDER_BOT_WORLD,
        ),
        NodeRoundTripCase(
            node_type=SetInitialTemporaryCollisionRules,
            build_nodes=lambda world: [
                SetInitialTemporaryCollisionRules(
                    temporary_rules=[_collision_rule(world)]
                )
            ],
            world_fixture=WorldFixture.CYLINDER_BOT_WORLD,
        ),
        NodeRoundTripCase(
            node_type=ExternalCollisionDistanceMonitor,
            build_nodes=lambda world: [
                ExternalCollisionDistanceMonitor(
                    body=_robot(world).root, distance_threshold=0.05
                )
            ],
            world_fixture=WorldFixture.CYLINDER_BOT_WORLD,
        ),
        NodeRoundTripCase(
            node_type=SelfCollisionDistanceMonitor,
            build_nodes=lambda world: [
                SelfCollisionDistanceMonitor(
                    body_a=world.get_kinematic_structure_entity_by_name(name="l_thumb"),
                    body_b=world.get_kinematic_structure_entity_by_name(name="r_thumb"),
                    distance_threshold=0.05,
                )
            ],
            world_fixture=WorldFixture.SELF_COLLISION_BOT_WORLD,
        ),
        *[
            NodeRoundTripCase(
                node_type=node_type,
                build_nodes=_external_collision_avoidance,
                world_fixture=WorldFixture.CYLINDER_BOT_WORLD,
            )
            for node_type in (
                ExternalCollisionAvoidance,
                _ExternalCollisionAvoidanceTask,
                _CancelBecauseExternalCollisionViolated,
            )
        ],
        *[
            NodeRoundTripCase(
                node_type=node_type,
                build_nodes=_self_collision_avoidance,
                world_fixture=WorldFixture.SELF_COLLISION_BOT_WORLD,
            )
            for node_type in (
                SelfCollisionAvoidance,
                _SelfCollisionAvoidanceTask,
                _CancelBecauseSelfCollisionViolated,
            )
        ],
    ]


def _cases() -> list[NodeRoundTripCase]:
    """
    :return: One case per motion statechart node class that needs no ROS.
    """
    return [
        *_joint_and_base_cases(),
        *_cartesian_cases(),
        *_feature_cases(),
        *_monitor_cases(),
        *_collision_cases(),
    ]


def _node_types_never_added_to_a_statechart() -> set[type[StatechartNode]]:
    """
    :return: The node classes that only hold what their subclasses share.
    """
    return {
        FeatureFunctionMonitor,
        _CollisionAvoidanceTask,
        _CancelBecauseCollisionViolated,
    }


# %% sender and receiver


@pytest.fixture(params=_cases(), ids=lambda case: case.node_type.__name__)
def case(request: pytest.FixtureRequest) -> NodeRoundTripCase:
    return request.param


@pytest.fixture()
def receiving_executor(
    case: NodeRoundTripCase, request: pytest.FixtureRequest
) -> StatechartExecutor:
    """
    :return: An executor with simulated motion control in the world of `case`.
    """
    return StatechartExecutor(
        context=StatechartContext(world=request.getfixturevalue(case.world_fixture)),
        extensions=[
            MotionControl(
                qp_controller_config=QPControllerConfig.create_with_simulation_defaults()
            )
        ],
    )


@pytest.fixture()
def sending_context(
    case: NodeRoundTripCase, request: pytest.FixtureRequest
) -> StatechartContext:
    return create_context_with_motion_control(
        request.getfixturevalue(case.world_fixture)
    )


@pytest.fixture()
def cases() -> list[NodeRoundTripCase]:
    return _cases()


@pytest.fixture()
def node_types_needing_a_case() -> set[type[StatechartNode]]:
    """
    :return: The motion statechart node classes that need no ROS and are added to
        statecharts.
    """
    return (
        concrete_node_types(motion_statechart)
        - concrete_node_types(ros2_nodes)
        - _node_types_never_added_to_a_statechart()
    )


# %% round trips


class TestMotionStatechartNodeRoundTrips(NodeRoundTripTests):
    pass
