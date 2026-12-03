"""
Joint-driven screwing actions for the Coraplex statechart API.

A :class:`~semantic_digital_twin.world_description.connections.ScrewAxisConnection`
couples rotation and translation into one degree of freedom when helical, so
:class:`ScrewJointAction`, :class:`ScrewThreadAction` and :class:`InsertScrewAction`
drive the screw joint directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from coraplex.robot_plans.actions.base import (
    Action,
    GoalAction,
    SequentialAction,
)
from coraplex.robot_plans.actions.core.exceptions import (
    MissingScrewDisplacement,
    MissingSingleDegreeOfFreedomConnection,
    NegativeScrewTurns,
    NonToolGraspForScrewing,
    UnsupportedScrewConnection,
)
from coraplex.robot_plans.actions.core.pick_up import GraspingAction
from coraplex.robot_plans.mixins import (
    GraspPoseSequence,
    HasAllowGripperCollisionParameter,
    HasApproachClearanceParameter,
    HasArmParameter,
    HasGraspApproach,
    HasGraspCandidateParameter,
    HasGraspableParameter,
    HasMaxReleaseOpeningVelocityParameter,
    HasPlacingCruiseLinearVelocityParameter,
    HasRetractCruiseLinearVelocityParameter,
    HasTransportCruiseLinearVelocityParameter,
    HasVariablePoses,
    MovesToolCenterPoint,
    OperatesGripper,
    ReattachesBranches,
)
from cramph.composites import Parallel
from cramph.node import StatechartNode
from cramph.world_access import WorldAccess
from giskardpy.motion_statechart.mixins import (
    HasCruiseLinearVelocityParameter,
    HasGoalPoseParameter,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import HoldPose
from giskardpy.motion_statechart.tasks.grasped_mechanism import (
    ArticulateGraspedMechanism,
)
from krrood.patterns.field_metadata import JSONMetadata
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from semantic_digital_twin.collision_checking.collision_matrix import CollisionRule
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionForEndEffector,
)
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.semantic_annotations import Tool
from semantic_digital_twin.world_description.connections import (
    ActiveConnection1DOF,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
)

# %% thread displacement helper


def compute_screw_joint_goal_angle(
    *,
    connection: ActiveConnection1DOF,
    turns: float | None = None,
    travel_distance: float | None = None,
) -> float:
    """
    Compute the joint angle that drives a screw joint by ``turns`` or
    ``travel_distance``.

    Positive ``turns`` advance inwards against an axis pointing from parent to screw.

    :param connection: The screw joint to compute the goal for.
    :param turns: Revolutions to screw inwards.
    :param travel_distance: Signed translation in metres; overrides ``turns``.
    :return: The signed joint angle in radians, clamped to the lower limit.
    """
    if (
        not isinstance(connection, ScrewAxisConnection)
        or not connection.behaves_like_a_helical_connection
    ):
        raise UnsupportedScrewConnection(connection=connection)
    if travel_distance is None:
        if turns is None:
            raise MissingScrewDisplacement(connection=connection)
        if turns < 0.0:
            raise NegativeScrewTurns(turns=turns)
        pitch = abs(float(connection.screw_axis.translation_per_radian)) * 2.0 * math.pi
        travel_distance = -turns * pitch

    angle = float(connection.position_for_translation(distance=travel_distance))
    lower_limit = connection.dof.limits.lower.position
    if lower_limit is not None:
        angle = max(float(lower_limit), angle)
    return angle


# %% joint-driven screwing actions


@dataclass(eq=False, repr=False, kw_only=True)
class ScrewJointAction(GoalAction, HasArmParameter, HasAllowGripperCollisionParameter):
    """
    Turns a threaded body by driving its own degree of freedom with
    :class:`~giskardpy.motion_statechart.tasks.grasped_mechanism.ArticulateGraspedMechanism`.
    """

    screw_body: Body
    """
    The threaded body whose parent :class:`ActiveConnection1DOF` is driven.
    """

    allow_gripper_collision: bool = True
    """
    Whether the end effector and any held body may touch the surroundings while
    screwing.
    """

    turns: float = 1.0
    """
    Revolutions to screw inwards.

    Ignored when :attr:`travel_distance` is set.
    """

    travel_distance: float | None = None
    """
    Signed translation along the joint axis in metres, positive moving out of the
    thread.
    """

    @property
    def screw_connection(self) -> ActiveConnection1DOF:
        """
        :return: The single-degree-of-freedom parent connection of :attr:`screw_body`.
        :raises MissingSingleDegreeOfFreedomConnection: If :attr:`screw_body` has no
            such parent.
        """
        world = self.screw_body._world
        entity: KinematicStructureEntity = self.screw_body
        while (
            world is not None
            and entity != world.root
            and entity.parent_connection is not None
        ):
            connection = entity.parent_connection
            if isinstance(connection, ActiveConnection1DOF):
                return connection
            entity = connection.parent
        raise MissingSingleDegreeOfFreedomConnection(body=self.screw_body)

    def create_temporary_collision_rules(self) -> list[CollisionRule]:
        """
        Differs from
        :meth:`~coraplex.robot_plans.actions.base.Action.create_temporary_collision_rules`
        by allowing :attr:`arm`'s end effector and held bodies to touch surroundings.
        """
        if not self.allow_gripper_collision:
            return []
        return [AllowCollisionForEndEffector(end_effector=self.arm.end_effector)]

    @property
    def goal_position(self) -> float:
        """
        :return: The joint angle in radians reaching the requested insertion.
        """
        return compute_screw_joint_goal_angle(
            connection=self.screw_connection,
            turns=self.turns,
            travel_distance=self.travel_distance,
        )

    def create_goal(self) -> StatechartNode:
        return ArticulateGraspedMechanism(
            tip_link=self.arm.end_effector.tool_frame,
            environment_link=self.screw_body,
            goal_position=self.goal_position,
        )


@dataclass(eq=False, repr=False, kw_only=True)
class ScrewThreadAction(
    MovesToolCenterPoint,
    OperatesGripper,
    SequentialAction,
    HasGraspCandidateParameter,
    HasArmParameter,
    HasAllowGripperCollisionParameter,
    HasApproachClearanceParameter,
    HasCruiseLinearVelocityParameter,
):
    """
    Screws a threaded body in by turning its joint, either by hand or with a held
    :class:`~semantic_digital_twin.semantic_annotations.semantic_annotations.Tool`.
    """

    turns: float = 1.0
    """
    Revolutions the screw stands inwards from its joint's zero position after screwing.
    """

    tool_grasp: GraspCandidate | None = None
    """
    Grasp by which :attr:`arm` already holds a driving tool, or ``None`` to turn by
    hand.
    """

    allow_gripper_collision: bool = True
    """
    Whether the end effector and any held body may touch the surroundings while
    screwing.
    """

    approach_clearance: float = 0.05
    """
    The gap in metres between the screw and the gripper or tool tip before engaging.
    """

    release_clearance: float = 0.05
    """
    How far in metres the gripper or tool tip backs off along the grasp approach axis
    after screwing.
    """

    release: bool = True
    """
    Whether to open the gripper before retracting; ignored while holding a tool.
    """

    def create_temporary_collision_rules(self) -> list[CollisionRule]:
        """
        Differs from
        :meth:`~coraplex.robot_plans.actions.base.Action.create_temporary_collision_rules`
        by allowing :attr:`arm`'s end effector and held bodies to touch surroundings.
        """
        if not self.allow_gripper_collision:
            return []
        return [AllowCollisionForEndEffector(end_effector=self.arm.end_effector)]

    @property
    def tool_tip_T_tool_frame(self) -> Pose3Dimensional | None:
        """
        :return: Pose of the gripper's tool frame relative to the held tool's tip, or
            ``None`` without a tool.
        :raises NonToolGraspForScrewing: If :attr:`tool_grasp` does not belong to a
            :class:`~semantic_digital_twin.semantic_annotations.semantic_annotations.Tool`.
        """
        if self.tool_grasp is None:
            return None
        tool = self.tool_grasp.graspable
        if not isinstance(tool, Tool):
            raise NonToolGraspForScrewing(graspable=tool)
        tool_T_tool_frame = self.arm.end_effector.tool_frame_goal_for_grasp(
            grasp_pose=self.tool_grasp.grasp_pose
        )
        return tool.root._world.transform(
            spatial_object=tool_T_tool_frame, target_frame=tool.get_tool_frame()
        )

    def _clearance_distance(self, *, clearance: float) -> float:
        """
        :param clearance: Extra gap in metres past the screw body's bounding box.
        :return: Back-off distance along the grasp approach axis in metres.
        """
        graspable_body = self.grasp_candidate.graspable.root
        if not graspable_body.has_collision():
            return clearance
        return (
            HasGraspApproach.distance_to_boundary(
                body=graspable_body, reference_T_grasp=self.grasp_candidate.grasp_pose
            )
            + clearance
        )

    def _backed_off_grasp_pose(self, *, distance: float) -> Pose3Dimensional:
        """
        :param distance: Distance in metres to back off along the grasp's ``-X`` axis.
        :return: The backed-off grasp pose in :attr:`grasp_candidate`'s reference frame.
        """
        grasp_T_back_off = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=-distance
        )
        return (
            self.grasp_candidate.grasp_pose.to_coordinate_change() @ grasp_T_back_off
        ).pose

    def tool_frame_goal_for_tip(
        self, *, grasp_pose: Pose3Dimensional
    ) -> Pose3Dimensional:
        """
        :param grasp_pose: Target grasp frame whose ``+X`` approach axis the held tool
            tip aligns with.
        :return: Matching goal pose for :attr:`arm`'s tool frame.
        """
        grasp_T_tip = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            pitch=math.pi / 2.0
        )
        tip_goal = (grasp_pose.to_coordinate_change() @ grasp_T_tip).pose
        tip_T_tool_frame = self.tool_tip_T_tool_frame
        if tip_T_tool_frame is None:
            return tip_goal
        return tip_goal.to_coordinate_change() @ tip_T_tool_frame

    def create_steps(self) -> list[StatechartNode]:
        end_effector = self.arm.end_effector
        screw_body = self.grasp_candidate.graspable.root
        if self.tool_grasp is None:
            back_off_pose = HasGraspApproach.pre_grasp_pose(
                reference_T_grasp=self.grasp_candidate.grasp_pose,
                end_effector=end_effector,
                distance=self._clearance_distance(clearance=self.release_clearance),
            )
            steps: list[StatechartNode] = [
                GraspingAction(
                    grasp_candidate=self.grasp_candidate,
                    arm=self.arm,
                    approach_clearance=self.approach_clearance,
                    pre_approach_cruise_linear_velocity=self.cruise_linear_velocity,
                    final_approach_cruise_linear_velocity=self.cruise_linear_velocity,
                ),
                ScrewJointAction(
                    screw_body=screw_body,
                    arm=self.arm,
                    turns=self.turns,
                    allow_gripper_collision=self.allow_gripper_collision,
                ),
            ]
            if self.release:
                steps.append(
                    self.gripper_goal_type.create_gripper_goal(
                        configuration=end_effector.default_configuration(
                            state_type=GripperState.OPEN
                        )
                    )
                )
            steps.append(
                self.tool_center_point_goal(
                    target=back_off_pose,
                    arm=self.arm,
                    cruise_linear_velocity=self.cruise_linear_velocity,
                )
            )
            return steps

        pre_approach_pose = self._backed_off_grasp_pose(
            distance=self._clearance_distance(clearance=self.approach_clearance)
        )
        retract_pose = self._backed_off_grasp_pose(
            distance=self._clearance_distance(clearance=self.release_clearance)
        )
        return [
            self.tool_center_point_goal(
                target=self.tool_frame_goal_for_tip(grasp_pose=pre_approach_pose),
                arm=self.arm,
                cruise_linear_velocity=self.cruise_linear_velocity,
            ),
            self.tool_center_point_goal(
                target=self.tool_frame_goal_for_tip(
                    grasp_pose=self.grasp_candidate.grasp_pose
                ),
                arm=self.arm,
                cruise_linear_velocity=self.cruise_linear_velocity,
            ),
            ScrewJointAction(
                screw_body=screw_body,
                arm=self.arm,
                turns=self.turns,
                allow_gripper_collision=self.allow_gripper_collision,
            ),
            self.tool_center_point_goal(
                target=self.tool_frame_goal_for_tip(grasp_pose=retract_pose),
                arm=self.arm,
                cruise_linear_velocity=self.cruise_linear_velocity,
            ),
        ]


# %% inserting a held screw into its hole


@dataclass(eq=False, repr=False, kw_only=True)
class InsertScrewAction(
    MovesToolCenterPoint,
    OperatesGripper,
    ReattachesBranches,
    HasVariablePoses,
    SequentialAction,
    HasArmParameter,
    HasGraspableParameter,
    HasGoalPoseParameter,
    HasGraspApproach,
    HasPlacingCruiseLinearVelocityParameter,
    HasTransportCruiseLinearVelocityParameter,
    HasMaxReleaseOpeningVelocityParameter,
    HasRetractCruiseLinearVelocityParameter,
):
    """
    Sets :attr:`graspable` into :attr:`goal_pose`, reattaches it to :attr:`counterpart`,
    optionally turns it by hand, then releases and withdraws.

    The grasp is measured on start; the screw keeps its helical
    :class:`~semantic_digital_twin.world_description.connections.ScrewAxisConnection`
    across :class:`~cramph.world_modification_nodes.MoveBranch`.
    """

    counterpart: Body
    """
    The body the screw is threaded into, such as a plate or an airplane part.
    """

    turn_by_hand: bool = True
    """
    Whether to turn the screw by :attr:`hand_turns` before letting go.
    """

    hand_turns: float = 0.1
    """
    Revolutions the screw stands inwards after turning by hand.
    """

    _tool_goals: GraspPoseSequence | None = field(
        default=None,
        init=False,
        repr=False,
        metadata=JSONMetadata(serialize=True).as_dict(),
    )
    """
    The tool frame goals releasing the screw into its hole, set to the release of the
    grasp measured when this insertion starts.

    Sent along with the insertion, because a receiver does not expand it again.
    """

    def create_temporary_collision_rules(self) -> list[CollisionRule]:
        """
        Differs from
        :meth:`~coraplex.robot_plans.actions.base.Action.create_temporary_collision_rules`
        by allowing :attr:`arm`'s end effector to touch the hole surroundings.
        """
        return [AllowCollisionForEndEffector(end_effector=self.arm.end_effector)]

    def create_steps(self) -> list[StatechartNode]:
        end_effector = self.arm.end_effector
        reference_frame = self.goal_pose.reference_frame
        self._tool_goals = GraspPoseSequence(
            pre_grasp=self.create_variable_pose(
                name="pre_grasp", reference_frame=reference_frame
            ),
            grasp=self.create_variable_pose(
                name="grasp", reference_frame=reference_frame
            ),
            retreat=self.create_variable_pose(
                name="retreat", reference_frame=reference_frame
            ),
        )
        screw = self.graspable.root
        steps: list[StatechartNode] = [
            self.tool_center_point_goal(
                target=self._tool_goals.retreat,
                arm=self.arm,
                cruise_linear_velocity=self.transport_cruise_linear_velocity,
            ),
            self.tool_center_point_goal(
                target=self._tool_goals.grasp,
                arm=self.arm,
                cruise_linear_velocity=self.placing_cruise_linear_velocity,
            ),
            *self.reattach(branch_root=screw, new_parent=self.counterpart),
        ]
        if self.turn_by_hand:
            steps.append(
                ScrewJointAction(screw_body=screw, arm=self.arm, turns=self.hand_turns)
            )
        steps.extend(
            [
                Parallel(
                    nodes=[
                        self.gripper_goal_type.create_gripper_goal(
                            configuration=end_effector.default_configuration(
                                state_type=GripperState.OPEN,
                                finger_velocity=self.max_release_opening_velocity,
                            )
                        ),
                        HoldPose(
                            kinematic_chain=KinematicChain(
                                root=self.controlled_root,
                                tip=end_effector.tool_frame,
                            )
                        ),
                    ]
                ),
                self.tool_center_point_goal(
                    target=self._tool_goals.pre_grasp,
                    arm=self.arm,
                    cruise_linear_velocity=self.retract_cruise_linear_velocity,
                ),
            ]
        )
        return steps

    @property
    def variable_poses(self) -> list[Pose3Dimensional]:
        return self._tool_goals.poses

    def compute_world_access(self) -> WorldAccess:
        """
        Differs from :meth:`~cramph.node.StatechartNode.compute_world_access` in also
        reading where :attr:`graspable` is attached, since the grasp it inserts is
        measured there when it starts.
        """
        return (
            super()
            .compute_world_access()
            .union_with(other=WorldAccess(read_frames=frozenset({self.graspable.root})))
        )

    def on_start(self) -> None:
        """
        Differs from :meth:`~coraplex.robot_plans.actions.base.Action.on_start` in also
        setting :attr:`_tool_goals` to the insertion of the grasp :attr:`arm` has on
        :attr:`graspable` now.
        """
        super().on_start()
        end_effector = self.arm.end_effector
        grasp = GraspCandidate(
            self.graspable,
            end_effector.body_T_grasp(
                body=self.graspable.root,
                tool_P_grasp=end_effector.tool_P_grasp_when_closed,
            ),
        )
        insert_sequence = self.grasp_pose_sequence(
            reference_T_grasp=grasp.moved_to(reference_T_object=self.goal_pose),
            end_effector=end_effector,
            grasp_candidate=grasp,
        )
        for variable_pose, pose in zip(self._tool_goals.poses, insert_sequence.poses):
            self.set_variable_pose(variable_pose=variable_pose, value=pose)
