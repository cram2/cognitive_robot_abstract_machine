"""
Joint-driven screwing actions for the Coraplex statechart API.

A :class:`~semantic_digital_twin.world_description.connections.ScrewAxisConnection`
couples rotation and translation into one degree of freedom when helical, so
:class:`ScrewJointAction`, :class:`ScrewByHandAction`, :class:`ScrewWithToolAction`
and :class:`InsertScrewAction` drive the screw joint directly.
"""

from __future__ import annotations

import math
from abc import ABC
from dataclasses import dataclass

from typing_extensions import Self

from coraplex.robot_plans.actions.base import (
    GoalAction,
    SequentialAction,
)
from coraplex.robot_plans.actions.core.exceptions import (
    MissingSingleDegreeOfFreedomConnection,
    NegativeScrewTurns,
    NonToolGraspForScrewing,
    UnsupportedScrewConnection,
)
from coraplex.robot_plans.actions.core.pick_up import GraspingAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.mixins import (
    GraspPoseSequence,
    HasAllowGripperCollisionParameter,
    HasApproachClearanceParameter,
    HasArmParameter,
    HasGraspApproach,
    HasGraspCandidateParameter,
    MovesToolCenterPoint,
    OperatesGripper,
)
from cramph.composites import Parallel
from cramph.node import StatechartNode
from giskardpy.motion_statechart.mixins import HasCruiseLinearVelocityParameter
from giskardpy.motion_statechart.tasks.cartesian_tasks import HoldPose
from giskardpy.motion_statechart.tasks.grasped_mechanism import (
    ArticulateGraspedMechanism,
)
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
from semantic_digital_twin.robots.robot_parts import Arm
from semantic_digital_twin.semantic_annotations.semantic_annotations import Tool
from semantic_digital_twin.world_description.connections import (
    ActiveConnection1DOF,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.world_description.world_entity import Body

# %% joint-driven screwing actions


@dataclass(eq=False, repr=False, kw_only=True)
class ScrewJointAction(GoalAction, HasArmParameter, HasAllowGripperCollisionParameter):
    """
    Turns a threaded body by driving its own degree of freedom with
    :class:`~giskardpy.motion_statechart.tasks.grasped_mechanism.ArticulateGraspedMechanism`.
    """

    screw_body: Body
    """
    The threaded body whose parent :class:`ScrewAxisConnection` is driven.
    """

    travel_distance: float
    """
    Signed translation along the joint axis in metres, positive moving out of the
    thread.
    """

    @staticmethod
    def _find_screw_connection(*, screw_body: Body) -> ScrewAxisConnection:
        """
        :param screw_body: Threaded body whose ancestor connection is checked.
        :return: The helical :class:`ScrewAxisConnection` ancestor of ``screw_body``.
        :raises MissingSingleDegreeOfFreedomConnection: If ``screw_body`` has no
            single-degree-of-freedom parent connection.
        :raises UnsupportedScrewConnection: If the single-degree-of-freedom parent
            connection is not a helical :class:`ScrewAxisConnection`.
        """
        world = screw_body._world
        if world is None:
            raise MissingSingleDegreeOfFreedomConnection(body=screw_body)
        connection = next(
            (
                ancestor
                for ancestor in reversed(
                    world.compute_chain_of_connections(root=world.root, tip=screw_body)
                )
                if isinstance(ancestor, ActiveConnection1DOF)
            ),
            None,
        )
        if connection is None:
            raise MissingSingleDegreeOfFreedomConnection(body=screw_body)
        if (
            not isinstance(connection, ScrewAxisConnection)
            or not connection.behaves_like_a_helical_connection
        ):
            raise UnsupportedScrewConnection(connection=connection)
        return connection

    @property
    def screw_connection(self) -> ScrewAxisConnection:
        """
        :return: The helical :class:`ScrewAxisConnection` ancestor of :attr:`screw_body`.
        :raises MissingSingleDegreeOfFreedomConnection: If :attr:`screw_body` has no
            single-degree-of-freedom parent connection.
        :raises UnsupportedScrewConnection: If the single-degree-of-freedom parent
            connection is not a helical :class:`ScrewAxisConnection`.
        """
        return self._find_screw_connection(screw_body=self.screw_body)

    @classmethod
    def from_turns(
        cls,
        *,
        screw_body: Body,
        arm: Arm,
        turns: float,
        allow_gripper_collision: bool = False,
    ) -> Self:
        """
        Create a :class:`ScrewJointAction` from a non-negative number of revolutions to
        screw inwards.

        :param screw_body: The threaded body whose parent :class:`ScrewAxisConnection`
            is driven.
        :param arm: The arm driving the screw.
        :param turns: Revolutions to screw inwards.
        :param allow_gripper_collision: Whether the arm's end effector and held bodies
            may touch surroundings.
        :return: Action whose :attr:`travel_distance` corresponds to ``turns``.
        :raises MissingSingleDegreeOfFreedomConnection: If ``screw_body`` has no single-
            degree-of-freedom parent connection.
        :raises UnsupportedScrewConnection: If the single-degree-of-freedom parent
            connection is not a helical :class:`ScrewAxisConnection`.
        :raises NegativeScrewTurns: If ``turns`` is negative.
        """
        if turns < 0.0:
            raise NegativeScrewTurns(turns=turns)
        connection = cls._find_screw_connection(screw_body=screw_body)
        pitch = abs(float(connection.screw_axis.translation_per_radian)) * 2.0 * math.pi
        return cls(
            screw_body=screw_body,
            arm=arm,
            travel_distance=-turns * pitch,
            allow_gripper_collision=allow_gripper_collision,
        )

    def create_temporary_collision_rules(self) -> list[CollisionRule]:
        """
        Differs from
        :meth:`~coraplex.robot_plans.actions.base.Action.create_temporary_collision_rules`
        by allowing :attr:`arm`'s end effector and held bodies to touch surroundings when
        :attr:`allow_gripper_collision` is ``True``.
        """
        if not self.allow_gripper_collision:
            return []
        return [AllowCollisionForEndEffector(end_effector=self.arm.end_effector)]

    @property
    def goal_position(self) -> float:
        """
        :return: The joint angle in radians reaching :attr:`travel_distance`, clamped to
            the joint limits.
        :raises MissingSingleDegreeOfFreedomConnection: If :attr:`screw_body` has no
            single-degree-of-freedom parent connection.
        :raises UnsupportedScrewConnection: If :attr:`screw_connection` is not helical.
        """
        connection = self.screw_connection
        angle = float(
            connection.position_for_translation(distance=self.travel_distance)
        )
        lower_limit = connection.dof.limits.lower.position
        if lower_limit is not None:
            angle = max(float(lower_limit), angle)
        upper_limit = connection.dof.limits.upper.position
        if upper_limit is not None:
            angle = min(float(upper_limit), angle)
        return angle

    def create_goal(self) -> StatechartNode:
        return ArticulateGraspedMechanism(
            tip_link=self.arm.end_effector.tool_frame,
            environment_link=self.screw_body,
            goal_position=self.goal_position,
        )


@dataclass(eq=False, repr=False, kw_only=True)
class ScrewThreadAction(
    MovesToolCenterPoint,
    SequentialAction,
    HasGraspCandidateParameter,
    HasArmParameter,
    HasAllowGripperCollisionParameter,
    HasApproachClearanceParameter,
    HasCruiseLinearVelocityParameter,
    ABC,
):
    """
    Base action for screwing a threaded body in by turning its joint.
    """

    turns: float = 1.0
    """
    Revolutions the screw stands inwards from its joint's zero position after screwing.
    """

    release_clearance: float = 0.05
    """
    How far in metres the gripper or tool tip backs off along the grasp approach axis
    after screwing.
    """

    def create_temporary_collision_rules(self) -> list[CollisionRule]:
        """
        Differs from
        :meth:`~coraplex.robot_plans.actions.base.Action.create_temporary_collision_rules`
        by allowing :attr:`arm`'s end effector and held bodies to touch surroundings when
        :attr:`allow_gripper_collision` is ``True``.
        """
        if not self.allow_gripper_collision:
            return []
        return [AllowCollisionForEndEffector(end_effector=self.arm.end_effector)]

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


@dataclass(eq=False, repr=False, kw_only=True)
class ScrewByHandAction(ScrewThreadAction, OperatesGripper):
    """
    Screws a threaded body in by grasping it directly with :attr:`arm` and turning its
    joint.
    """

    def create_steps(self) -> list[StatechartNode]:
        end_effector = self.arm.end_effector
        screw_body = self.grasp_candidate.graspable.root
        back_off_pose = HasGraspApproach.pre_grasp_pose(
            reference_T_grasp=self.grasp_candidate.grasp_pose,
            end_effector=end_effector,
            distance=self._clearance_distance(clearance=self.release_clearance),
        )
        return [
            GraspingAction(
                grasp_candidate=self.grasp_candidate,
                arm=self.arm,
                approach_clearance=self.approach_clearance,
                pre_approach_cruise_linear_velocity=self.cruise_linear_velocity,
                final_approach_cruise_linear_velocity=self.cruise_linear_velocity,
            ),
            ScrewJointAction.from_turns(
                screw_body=screw_body,
                arm=self.arm,
                turns=self.turns,
                allow_gripper_collision=self.allow_gripper_collision,
            ),
            self.gripper_goal_type.create_gripper_goal(
                configuration=end_effector.default_configuration(
                    state_type=GripperState.OPEN
                )
            ),
            self.tool_center_point_goal(
                target=back_off_pose,
                arm=self.arm,
                cruise_linear_velocity=self.cruise_linear_velocity,
            ),
        ]


@dataclass(eq=False, repr=False, kw_only=True)
class ScrewWithToolAction(ScrewThreadAction):
    """
    Screws a threaded body in by engaging it with a held
    :class:`~semantic_digital_twin.semantic_annotations.semantic_annotations.Tool` and
    turning its joint.
    """

    tool_grasp: GraspCandidate
    """
    Grasp by which :attr:`arm` already holds the driving tool.
    """

    @property
    def tool_tip_T_tool_frame(self) -> Pose3Dimensional:
        """
        :return: Pose of the gripper's tool frame relative to the held tool's tip.
        :raises NonToolGraspForScrewing: If :attr:`tool_grasp` does not belong to a
            :class:`~semantic_digital_twin.semantic_annotations.semantic_annotations.Tool`.
        """
        tool = self.tool_grasp.graspable
        if not isinstance(tool, Tool):
            raise NonToolGraspForScrewing(graspable=tool)
        tool_T_tool_frame = self.arm.end_effector.tool_frame_goal_for_grasp(
            grasp_pose=self.tool_grasp.grasp_pose
        )
        return tool.root._world.transform(
            spatial_object=tool_T_tool_frame, target_frame=tool.get_tool_frame()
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
        return tip_goal.to_coordinate_change() @ self.tool_tip_T_tool_frame

    def create_steps(self) -> list[StatechartNode]:
        screw_body = self.grasp_candidate.graspable.root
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
            ScrewJointAction.from_turns(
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
class InsertScrewAction(PlaceAction):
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

    def create_steps(self) -> list[StatechartNode]:
        """
        Differs from
        :meth:`~coraplex.robot_plans.actions.core.placing.PlaceAction.create_steps` by
        reattaching :attr:`graspable` to :attr:`counterpart` before letting go,
        optionally turning it by hand with :class:`ScrewJointAction`, and holding the
        current pose while opening the gripper.
        """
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
                ScrewJointAction.from_turns(
                    screw_body=screw,
                    arm=self.arm,
                    turns=self.hand_turns,
                )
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
                        # HoldPose keeps the gripper at its turned orientation rather
                        # than snapping back to _tool_goals.grasp after ScrewJointAction.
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
