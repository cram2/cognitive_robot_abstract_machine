"""
How the PR2 handles laboratory glass, shared by the laboratory's robot demos: its
posture at the bench, the clearances it keeps, and how it takes, carries and sets down
vessels with its left gripper.
"""

from __future__ import annotations

import math
from abc import ABC
from dataclasses import dataclass, field
from pathlib import Path

from typing_extensions import List, Optional

from coraplex.robot_plans.actions.base import Action
from cramph.data_types import LifeCycleValue
from cramph.composites import Sequence
from krrood.entity_query_language.factories import entity, the, variable
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
    AvoidCollisionBetweenGroups,
)
from semantic_digital_twin.datastructures.definitions import (
    StaticJointState,
    TorsoState,
)
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.semantic_annotations.semantic_annotations import Container
from krrood_spatial_math.spatial_types import Pose3Dimensional, Quaternion
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import Body

from cramera_bridge.laboratory.grasping import RackPlaceAction, VesselPickUpAction
from cramera_bridge.laboratory.world import LaboratoryEnvironment
from cramera_bridge.performing import TaskContext
from cramera_bridge.robot_task import RobotTaskDemo
from cramera_bridge.visualization import LiveVisualization
from cramera_protocol.live_messages import SavedScene

# %% speeds


@dataclass(frozen=True)
class TransferSpeeds:
    """
    How fast the tool moves in each stage of moving a vessel, in metres per second: slow
    near the glass and the openings it is taken from or set into.
    """

    approach: float = 0.12
    """
    Towards the vessel.
    """

    final_approach: float = 0.025
    """
    The last part of the way to the grasp.
    """

    lift: float = 0.04
    """
    Lifting the vessel out of its slot.
    """

    transport: float = 0.08
    """
    Carrying the vessel above the target.
    """

    placing: float = 0.02
    """
    Lowering the vessel into its slot.
    """

    retract: float = 0.08
    """
    Moving away after letting go.
    """


# %% grips


@dataclass(frozen=True)
class VesselGrip:
    """
    How the left gripper takes a vessel, lifts it out of where it stands and sets it
    down: suited to the opening the vessel is set into.
    """

    orientation: Quaternion
    """
    The tool's orientation relative to the upright vessel.
    """

    height: float
    """
    How high above the vessel's bottom the tool takes it, in metres.
    """

    approach_clearance: float
    """
    How far from the vessel's axis the approach to it starts, in metres.
    """

    grasp_tolerance: float
    """
    How far the tool may stop from the grasp before the fingers close, in metres: the
    coupled fingers close about the tool, so this offset takes from one pad's clearance.
    """

    lift: float
    """
    How far the vessel is lifted out of where it stood, in metres.
    """

    lowering: float
    """
    How far above its target the vessel is lowered from, in metres.
    """

    upright: bool = False
    """
    Whether the vessel is lifted and carried upright, as CRAM's pickup and placing do;
    otherwise it is lifted and carried by the tool's position only, and lets the vessel
    tilt until it is lowered.
    """


# %% observation


def smallest_collision_distance(
    world: World, smallest: Optional[float]
) -> Optional[float]:
    """
    :param world: The world a run moves.
    :param smallest: The smallest distance of a checked collision pair so far, in
        metres, or None if none was measured yet.
    :return: The smaller of that and the distances of the pairs the world's collision
        manager checks now; `smallest` while the manager has no collision matrix yet.
    """
    manager = world.collision_manager
    if not hasattr(manager, "collision_matrix"):
        return smallest
    distances = [
        float(contact.distance) for contact in manager.compute_collisions().contacts
    ]
    if smallest is not None:
        distances.append(smallest)
    return min(distances, default=None)


# %% demo


@dataclass
class VesselTaskDemo(RobotTaskDemo, ABC):
    """
    A PR2 task at the laboratory bench that takes, carries and sets down vessels with
    its left gripper.
    """

    live_url_file: Optional[Path] = None
    """
    Where the owning viewer reads this run's live address, or None for standalone use.
    """

    lift: float = 0.16
    """
    How high a vessel is lifted out of its slot, clear of its neighbours, in metres.
    """

    position_tolerance: float = 0.0005
    """
    The tool's position tolerance at a slot, in metres.
    """

    orientation_tolerance: float = 0.003
    """
    The tool's orientation tolerance at a slot, in radians.
    """

    obstacle_clearance: float = 0.003
    """
    How far the gripper and the vessels keep from the laboratory, in metres.
    """

    closing_velocity: float = 0.1
    """
    How fast the fingers close, in radians per second.
    """

    finger_tolerance: float = 0.0001
    """
    How close the fingers come to their stop, in radians.
    """

    pad_clearance: float = 0.00025
    """
    The clearance each pad keeps from the glass, in metres.
    """

    approach_margin: float = 0.1
    """
    How far beyond a vessel's radius the approach starts, in metres.
    """

    tool_orientation: Quaternion = field(
        default_factory=lambda: Quaternion.from_rpy(
            roll=0, pitch=math.pi / 2, yaw=-math.pi / 4
        )
    )
    """
    The tool's orientation relative to the upright vessel: from above, diagonal to the
    rack's rows.
    """

    speeds: TransferSpeeds = field(default_factory=lambda: TransferSpeeds())
    """
    How fast the tool moves in each stage.
    """

    plan: Optional[Sequence] = field(init=False, default=None)
    """
    The current run's plan, once it is built.
    """

    @property
    def laboratory(self) -> LaboratoryEnvironment:
        """
        The laboratory environment.
        """
        return self.environment

    def vessel_in(self, slot: str) -> str:
        """
        :param slot: A rack slot a vessel starts in.
        :return: The vessel's key.
        """
        return {
            placement.slot: placement.key for placement in self.laboratory.bench.tubes
        }[slot]

    # %% context

    def the_robot(self, world: World) -> PR2:
        """
        :param world: The world built for the task.
        :return: The PR2 in it, found by an entity query.
        """
        robot = variable(PR2, world.semantic_annotations)
        return the(entity(robot)).first()

    def posture(self, world: World) -> PR2:
        """
        Park the arms and raise the torso; the arm steps hold the base where it stands.

        :param world: The world built for the task.
        :return: The robot.
        """
        robot = self.the_robot(world)
        robot.mobile_base.full_body_controlled = False
        for arm in (robot.left_arm, robot.right_arm):
            arm.get_joint_state_by_type(state_type=StaticJointState.PARK).apply_to(
                world=world
            )
        robot.torso.get_joint_state_by_type(state_type=TorsoState.HIGH).apply_to(
            world=world
        )
        for connection in robot.torso.active_connections:
            connection.position = connection.dof.limits.upper.position
        return robot

    def keep_clear(self, world: World, robot: PR2, vessels: List[Body]) -> None:
        """
        Keep the gripper and the handled vessels clear of the laboratory and of each
        other, except for the intended contacts of a grasp between the gripper and a
        handled vessel.

        :param world: The world built for the task.
        :param robot: The robot.
        :param vessels: The vessels the task handles.
        """
        gripper = robot.left_arm.end_effector.bodies_with_collision
        laboratory = [
            body
            for body in world.bodies
            if body not in robot.bodies and body.has_collision()
        ]
        with world.modify_world():
            world.collision_manager.add_ignore_collision_rule(
                rule=AllowCollisionBetweenGroups(
                    body_group_a=gripper, body_group_b=vessels
                )
            )
            world.collision_manager.add_default_rule(
                rule=AvoidCollisionBetweenGroups(
                    body_group_a=gripper,
                    body_group_b=[body for body in laboratory if body not in vessels],
                    buffer_zone_distance=self.obstacle_clearance,
                    violated_distance=0.0,
                )
            )
            for vessel in vessels:
                world.collision_manager.add_default_rule(
                    rule=AvoidCollisionBetweenGroups(
                        body_group_a=[vessel],
                        body_group_b=[
                            body for body in laboratory if body is not vessel
                        ],
                        buffer_zone_distance=self.obstacle_clearance,
                        violated_distance=0.0,
                    )
                )

    @staticmethod
    def task_context(world: World, robot: PR2) -> TaskContext:
        """
        :param world: The world built for the task.
        :param robot: The robot.
        :return: The context the task's plans run in; the tight tolerances at the slots
            are those of the actions handling the vessels.
        """
        return TaskContext(world=world, robot=robot)

    # %% handling

    @property
    def top_grip(self) -> VesselGrip:
        """
        Taking a vessel from above at its grasp height, the tool at
        :attr:`tool_orientation`, lifting and lowering it by :attr:`lift`.
        """
        return VesselGrip(
            orientation=self.tool_orientation,
            height=self.laboratory.vessels.grasp_height,
            approach_clearance=self.approach_clearance,
            grasp_tolerance=self.position_tolerance,
            lift=self.lift,
            lowering=self.lift,
        )

    def grasp(
        self, context: TaskContext, body: Body, grip: Optional[VesselGrip] = None
    ) -> GraspCandidate:
        """
        :param context: The world and the robot.
        :param body: The upright vessel.
        :param grip: How the vessel is taken; :attr:`top_grip` by default.
        :return: The left gripper's grasp on the vessel.
        """
        grip = self.top_grip if grip is None else grip
        orientation = grip.orientation.to_np()
        return self.grasp_at(
            context,
            self.container_of(context, body),
            Pose3Dimensional.from_xyz_quaternion(
                pos_z=grip.height,
                quat_x=orientation[0],
                quat_y=orientation[1],
                quat_z=orientation[2],
                quat_w=orientation[3],
                reference_frame=body,
            ),
        )

    @staticmethod
    def container_of(context: TaskContext, body: Body) -> Container:
        """
        :param context: The world and the robot.
        :param body: A vessel.
        :return: The vessel's annotation as a container, added to the world when it has
            none: CRAM stores a plan with the world's entities named by their id, so a
            grasp on an annotation the world does not hold could not be read back.
        """
        world = context.world
        for annotation in world.get_semantic_annotations_by_type(
            semantic_annotation_type=Container
        ):
            if annotation.root is body:
                return annotation
        container = Container(root=body)
        with world.modify_world():
            world.add_semantic_annotation(semantic_annotation=container)
        return container

    @staticmethod
    def grasp_at(
        context: TaskContext, graspable: IsGraspable, tool_pose: Pose3Dimensional
    ) -> GraspCandidate:
        """
        :param context: The world and the robot.
        :param graspable: What the gripper takes.
        :param tool_pose: Where the left gripper's tool frame is while it holds it.
        :return: The left gripper's grasp with its tool frame at that pose.
        """
        gripper = context.robot.left_arm.end_effector
        return GraspCandidate(
            graspable=graspable,
            grasp_pose=Pose3Dimensional(
                position=tool_pose.to_coordinate_change()
                @ gripper.tool_P_grasp_when_closed,
                orientation=(
                    tool_pose.rotation_matrix.to_coordinate_change()
                    @ gripper.tool_R_grasp
                ).quaternion,
                reference_frame=tool_pose.reference_frame,
            ),
        )

    @property
    def approach_clearance(self) -> float:
        """
        How far from a vessel's axis the approach to it starts, in metres.
        """
        return self.laboratory.vessels.outer_radius + self.approach_margin

    def pick_up(
        self,
        context: TaskContext,
        grasp: GraspCandidate,
        grip: Optional[VesselGrip] = None,
    ) -> VesselPickUpAction:
        """
        :param context: The world and the robot.
        :param grasp: The left gripper's grasp on a vessel.
        :param grip: How the vessel is taken; :attr:`top_grip` by default.
        :return: Taking the vessel and lifting it out of where it stands.
        """
        grip = self.top_grip if grip is None else grip
        return VesselPickUpAction(
            grasp_candidate=grasp,
            arm=context.robot.left_arm,
            approach_clearance=grip.approach_clearance,
            retreat_distance=grip.lift,
            pre_approach_cruise_linear_velocity=self.speeds.approach,
            final_approach_cruise_linear_velocity=self.speeds.final_approach,
            lift_cruise_linear_velocity=self.speeds.lift,
            max_grasp_closing_velocity=self.closing_velocity,
            finger_position_threshold=self.finger_tolerance,
            contact_clearance=self.pad_clearance,
            grasp_position_threshold=grip.grasp_tolerance,
            upright=grip.upright,
            position_threshold=self.position_tolerance,
            orientation_threshold=self.orientation_tolerance,
        )

    def place(
        self,
        context: TaskContext,
        grasp: GraspCandidate,
        target: Pose3Dimensional,
        grip: Optional[VesselGrip] = None,
    ) -> RackPlaceAction:
        """
        :param context: The world and the robot.
        :param grasp: The grasp the vessel is held by.
        :param target: Where the vessel's bottom ends.
        :param grip: How the vessel was taken; :attr:`top_grip` by default.
        :return: Lowering the vessel into its target and letting go.
        """
        grip = self.top_grip if grip is None else grip
        return RackPlaceAction(
            graspable=grasp.graspable,
            goal_pose=target,
            arm=context.robot.left_arm,
            approach_clearance=grip.approach_clearance,
            retreat_distance=grip.lowering,
            transport_cruise_linear_velocity=self.speeds.transport,
            placing_cruise_linear_velocity=self.speeds.placing,
            retract_cruise_linear_velocity=self.speeds.retract,
            upright=grip.upright,
            position_threshold=self.position_tolerance,
            orientation_threshold=self.orientation_tolerance,
        )

    # %% success

    def action_statuses(self) -> List[str]:
        """
        :return: How each action of the plan ended, by its life cycle state's name: the
            actions of its steps, and the actions they took in turn, in plan order; an
            action that never ran is not started.
        """
        if self.plan is None:
            return []
        if not self.plan.belongs_to_statechart():
            return [LifeCycleValue.NOT_STARTED.name for _ in self.plan.nodes]
        return [
            node.life_cycle_state.name
            for node in self.plan.descendants
            if isinstance(node, Action)
        ]

    @staticmethod
    def all_succeeded(statuses: List[str]) -> bool:
        """
        :param statuses: How each action of a plan ended.
        :return: Whether the plan holds actions and every one of them succeeded.
        """
        return bool(statuses) and all(
            status == LifeCycleValue.SUCCEEDED.name for status in statuses
        )

    # %% running

    def on_live_started(self, visualization: LiveVisualization) -> None:
        """
        :param visualization: The started server whose real port the viewer needs.
        """
        if self.live_url_file is not None:
            self.live_url_file.parent.mkdir(parents=True, exist_ok=True)
            self.live_url_file.write_text(visualization.url(), encoding="utf-8")

    def run(self) -> SavedScene:
        """
        :return: The measured recording; the live announcement is withdrawn on failure
            as well as success.
        """
        if self.live_url_file is not None:
            self.live_url_file.unlink(missing_ok=True)
        try:
            return super().run()
        finally:
            if self.live_url_file is not None:
                self.live_url_file.unlink(missing_ok=True)
