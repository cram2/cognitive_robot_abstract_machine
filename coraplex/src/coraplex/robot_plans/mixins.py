"""
Reusable parameters for actions: the inputs an action is given and the knobs that tune
how it carries them out, and the behaviour several actions share.

.. note:: This module does not use ``from __future__ import annotations``, so the
    fields an action inherits from it carry their types as type objects rather than as
    strings that would have to be resolved against the action's own module.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np


from coraplex.robot_plans.actions.base import Action
from cramph.data_types import Framework
from cramph.node import StatechartNode
from cramph.world_modification_nodes import MoveBranch
from giskardpy.motion_statechart.tasks.gripper import (
    MoveFingers,
    MovesGripperToConfiguration,
)
from giskardpy.motion_statechart.mixins import (
    HasOrientationThresholdParameter,
    HasPositionThresholdParameter,
)
from krrood.patterns.mixin import ParameterMixin
from krrood.symbolic_math.symbolic_math import FloatVariable
from giskardpy.motion_statechart.cruise_velocities import DefaultCruiseVelocity
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from semantic_digital_twin.collision_checking.collision_matrix import CollisionRule
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
    AllowCollisionForEndEffector,
)
from semantic_digital_twin.datastructures.definitions import TorsoState
from semantic_digital_twin.datastructures.robots.gripper_configuration import (
    GripperConfiguration,
)
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.robots.robot_part_mixins import HasFingers
from semantic_digital_twin.robots.robot_parts import (
    AbstractRobot,
    Arm,
    Camera,
    EndEffector,
)
from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
from semantic_digital_twin.semantic_annotations.semantic_annotations import Tool
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Pose3Dimensional,
)
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from krrood_spatial_math.cartesian_frame_3_dimensional import CartesianFrame3Dimensional
from semantic_digital_twin.world_description.world_entity import (
    Body,
    KinematicStructureEntity,
)
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain


# %% what an action acts on


@dataclass(kw_only=True, eq=False)
class HasArmParameter(ParameterMixin):
    """
    Mixin for actions that operate one of the robot's arms.
    """

    arm: Arm
    """
    The arm the action uses.
    """


@dataclass(kw_only=True, eq=False)
class HasCameraParameter(ParameterMixin):
    """
    Mixin for actions that point a camera.
    """

    camera: Camera | None = None
    """
    The camera the action points; ``None`` stands for the robot's default camera, see
    :meth:`pointed_camera`.
    """

    def pointed_camera(self, *, robot: AbstractRobot) -> Camera:
        """
        :param robot: The robot carrying the camera.
        :return: :attr:`camera`, or the default camera of `robot` if none was given.
        """
        if self.camera is None:
            return robot.get_default_camera()
        return self.camera


@dataclass(kw_only=True, eq=False)
class HasGraspCandidateParameter(ParameterMixin):
    """
    Mixin for actions that close a gripper on something. The grasp names the object it
    is on, so that is not asked for separately.
    """

    grasp_candidate: GraspCandidate
    """
    The grasp to take hold by.

    One of the object's own
    :meth:`~semantic_digital_twin.semantic_annotations.mixins.IsGraspable.grasp_candidates`.
    """


@dataclass(kw_only=True, eq=False)
class HasGraspableParameter(ParameterMixin):
    """
    Mixin for actions that act on an object a gripper holds or is to hold, without
    being given the grasp.
    """

    graspable: IsGraspable
    """
    The object acted on.
    """


@dataclass(kw_only=True, eq=False)
class HasToolParameter(ParameterMixin):
    """
    Mixin for actions that manipulate an object with a held tool.
    """

    tool: Tool
    """
    The tool the action uses.
    """


# %% where an action goes


@dataclass(kw_only=True, eq=False)
class HasPlanarGoalPoseParameter(ParameterMixin):
    """
    Mixin for actions that drive the robot's base to a spot on the floor.
    """

    planar_goal_pose: Pose2Dimensional
    """
    Where the robot's base ends up on the floor, and which way the robot faces, given as
    the heading of the pose.
    """


@dataclass(kw_only=True, eq=False)
class HasLookTargetParameter(ParameterMixin):
    """
    Mixin for actions that orient the robot toward a pose.
    """

    look_target: Pose3Dimensional
    """
    The pose the action orients the robot toward.
    """


# %% robot states an action sets


@dataclass(kw_only=True, eq=False)
class HasGripperConfigurationParameter(ParameterMixin):
    """
    Mixin for actions that bring a gripper into a configuration.
    """

    gripper_configuration: GripperConfiguration
    """
    The configuration the gripper is to reach.
    """


@dataclass(kw_only=True, eq=False)
class HasTorsoStateParameter(ParameterMixin):
    """
    Mixin for actions that set the torso to a defined state.
    """

    torso_state: TorsoState
    """
    The torso state the action sets.
    """


@dataclass(kw_only=True, eq=False)
class HasAllowGripperCollisionParameter(ParameterMixin):
    """
    Mixin for actions that may permit the gripper to collide with the environment.
    """

    allow_gripper_collision: bool = False
    """
    Whether the gripper is allowed to touch its surroundings during the action.
    """


# %% thresholds


@dataclass(kw_only=True, eq=False)
class HasGraspDetectionThresholdParameter(ParameterMixin):
    """
    Mixin for actions that check whether an object is held between the gripper's
    fingers.
    """

    grasp_detection_threshold: float = 0.9
    """
    Minimum fraction of sampled rays between the gripper's fingers that must hit the
    target object for it to count as grasped/held (see
    :func:`~semantic_digital_twin.reasoning.robot_predicates.is_body_gripped`).
    """


# %% per-action tuning


@dataclass(kw_only=True, eq=False)
class HasPreApproachCruiseLinearVelocityParameter(ParameterMixin):
    """
    Mixin for actions that move the gripper to a pre-grasp pose before a grasp.
    """

    pre_approach_cruise_linear_velocity: float | None = None
    """
    Speed (in m/s) of the tool center point approaching the pre-pose, set as the cruise velocity of its
    pose goal. ``None`` keeps the default of
    :class:`~giskardpy.motion_statechart.tasks.cartesian_tasks.CartesianPose`.
    """


@dataclass(kw_only=True, eq=False)
class HasFinalApproachCruiseLinearVelocityParameter(ParameterMixin):
    """
    Mixin for actions that move the gripper from a pre-grasp pose onto a grasp.
    """

    final_approach_cruise_linear_velocity: float | None = None
    """
    Speed (in m/s) of the tool center point on the final approach onto the target pose, set as the cruise velocity of its
    pose goal. ``None`` keeps the default of
    :class:`~giskardpy.motion_statechart.tasks.cartesian_tasks.CartesianPose`.
    """


@dataclass(kw_only=True, eq=False)
class HasMaxGraspClosingVelocityParameter(ParameterMixin):
    """
    Mixin for actions that close the fingers onto an object.
    """

    max_grasp_closing_velocity: float | None = None
    """
    Maximum finger joint velocity (in m/s) used while closing onto the object, enforced
    via
    :class:`~giskardpy.motion_statechart.tasks.joint_tasks.JointVelocityLimit`. ``None``
    leaves the speed unconstrained.
    """


@dataclass(kw_only=True, eq=False)
class HasLiftCruiseLinearVelocityParameter(ParameterMixin):
    """
    Mixin for actions that lift a grasped object.
    """

    lift_cruise_linear_velocity: float | None = None
    """
    Speed (in m/s) of the tool center point lifting the object clear of the table after grasping, set as the cruise velocity of its
    pose goal. ``None`` keeps the default of
    :class:`~giskardpy.motion_statechart.tasks.cartesian_tasks.CartesianPose`.
    """


@dataclass(kw_only=True, eq=False)
class HasObjectFrictionParameter(ParameterMixin):
    """
    Mixin for actions that take hold of an object whose friction may be set for them.
    """

    object_friction: float | None = None
    """
    Sliding friction coefficient to apply to the target object's geom before this pick,
    overriding the world's default. Not consumed by this action itself -- applying it is
    the caller's responsibility (see
    :meth:`~physics_simulators.mujoco_simulator.MujocoSimulator.set_geom_friction`);
    recorded here for persistence. ``None`` leaves the friction untouched.
    """


@dataclass(kw_only=True, eq=False)
class HasPlacingCruiseLinearVelocityParameter(ParameterMixin):
    """
    Mixin for actions that lower a held object onto where it is put down.
    """

    placing_cruise_linear_velocity: float | None = None
    """
    Speed (in m/s) of the tool center point on the final descent onto the target location, set as the cruise velocity of its
    pose goal. ``None`` keeps the default of
    :class:`~giskardpy.motion_statechart.tasks.cartesian_tasks.CartesianPose`.
    """


@dataclass(kw_only=True, eq=False)
class HasTransportCruiseLinearVelocityParameter(ParameterMixin):
    """
    Mixin for actions that carry a held object above where it is put down.
    """

    transport_cruise_linear_velocity: float | None = None
    """
    Speed (in m/s) of the tool center point carrying the held object above the target location, before the
    final descent, set as the cruise velocity of its
    pose goal. ``None`` keeps the default of
    :class:`~giskardpy.motion_statechart.tasks.cartesian_tasks.CartesianPose`.
    """


@dataclass(kw_only=True, eq=False)
class HasMaxReleaseOpeningVelocityParameter(ParameterMixin):
    """
    Mixin for actions that open the gripper to let go of an object.
    """

    max_release_opening_velocity: float | None = None
    """
    Maximum finger joint velocity (in m/s) used while opening the gripper to release
    the object, enforced via
    :class:`~giskardpy.motion_statechart.tasks.joint_tasks.JointVelocityLimit`. ``None``
    leaves the speed unconstrained.
    """


@dataclass(kw_only=True, eq=False)
class HasRetractCruiseLinearVelocityParameter(ParameterMixin):
    """
    Mixin for actions that withdraw the gripper from an object they let go of.
    """

    retract_cruise_linear_velocity: float | None = None
    """
    Speed (in m/s) of the tool center point retracting away from the placed object, set as the cruise velocity of its
    pose goal. ``None`` keeps the default of
    :class:`~giskardpy.motion_statechart.tasks.cartesian_tasks.CartesianPose`.
    """


# %% grasp approach


@dataclass(kw_only=True, eq=False)
class HasApproachClearanceParameter(ParameterMixin):
    """
    Mixin for actions that stop the gripper short of an object before moving onto it.
    """

    approach_clearance: float = 0.1
    """
    The gap in meters between the object and the gripper at the pre-grasp pose.
    """


@dataclass(kw_only=True, eq=False)
class HasRetreatDistanceParameter(ParameterMixin):
    """
    Mixin for actions that raise the gripper once it leaves a grasp.
    """

    retreat_distance: float = 0.1
    """
    How far in meters the gripper rises when it leaves a grasp or a placed object.
    """


@dataclass(kw_only=True)
class GraspPoseSequence:
    """
    The tool frame goals that approach a grasp, reach it and withdraw from it.
    """

    pre_grasp: Pose3Dimensional
    """
    Where the gripper waits before it moves onto the grasp, clear of the object.
    """

    grasp: Pose3Dimensional
    """
    The tool frame goal at the grasp itself.
    """

    retreat: Pose3Dimensional
    """
    Where the gripper rises to when it leaves the grasp.
    """

    @property
    def poses(self) -> list[Pose3Dimensional]:
        """
        :return: :attr:`pre_grasp`, :attr:`grasp` and :attr:`retreat`, in this order.
        """
        return [self.pre_grasp, self.grasp, self.retreat]


# %% behaviour shared by actions


@dataclass(eq=False, repr=False, kw_only=True)
class HasGraspApproach(
    Action, HasApproachClearanceParameter, HasRetreatDistanceParameter, ABC
):
    """
    An action that turns a grasp frame (x-axis along the approach, see
    :class:`~semantic_digital_twin.grasping.grasp_candidates.GraspCandidate`) into the
    tool frame goals that approach it, reach it and withdraw from it.
    """

    def grasp_pose_sequence(
        self,
        *,
        reference_T_grasp: Pose3Dimensional,
        end_effector: EndEffector,
        grasp_candidate: GraspCandidate | None = None,
    ) -> GraspPoseSequence:
        """
        :param reference_T_grasp: The grasp frame to reach; for a release, where the
            object is to be put.
        :param end_effector: The end effector that is to reach it.
        :param grasp_candidate: The grasp whose object the pre-grasp pose has to stay
            outside of; ``None`` keeps only :attr:`approach_clearance`.
        :return: The tool frame goals around the grasp.
        """
        tool_goal = end_effector.tool_frame_goal_for_grasp(grasp_pose=reference_T_grasp)
        return GraspPoseSequence(
            pre_grasp=self.pre_grasp_pose(
                reference_T_grasp=reference_T_grasp,
                end_effector=end_effector,
                distance=self._approach_distance(grasp_candidate=grasp_candidate),
            ),
            grasp=tool_goal,
            retreat=self._retreat_pose(
                reference_T_grasp=reference_T_grasp, tool_goal=tool_goal
            ),
        )

    @staticmethod
    def pre_grasp_pose(
        *,
        reference_T_grasp: Pose3Dimensional,
        end_effector: EndEffector,
        distance: float,
    ) -> Pose3Dimensional:
        """
        The goal back along the direction the gripper approaches a grasp from, aimed at
        the point the fingers meet as the grasp itself is.

        :param reference_T_grasp: The grasp frame, whose x-axis is the approach.
        :param end_effector: The end effector that reaches it.
        :param distance: How far back along the approach direction, in meters.
        :return: The tool frame goal, in ``reference_T_grasp``'s frame.
        """
        grasp_T_pre_grasp = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=-distance
        )
        return end_effector.tool_frame_goal_for_grasp(
            grasp_pose=(
                reference_T_grasp.to_coordinate_change() @ grasp_T_pre_grasp
            ).pose
        )

    def _approach_distance(self, *, grasp_candidate: GraspCandidate | None) -> float:
        """
        :param grasp_candidate: The grasp on the object, or ``None`` when there is no
            object.
        :return: The distance in meters from the grasp back to the pre-grasp pose: the
            distance to the object's bounding box along the approach, plus
            :attr:`approach_clearance`.
        """
        if (
            grasp_candidate is None
            or not grasp_candidate.graspable.root.has_collision()
        ):
            return self.approach_clearance
        return (
            self.distance_to_boundary(
                body=grasp_candidate.graspable.root,
                reference_T_grasp=grasp_candidate.grasp_pose,
            )
            + self.approach_clearance
        )

    @staticmethod
    def distance_to_boundary(
        *, body: Body, reference_T_grasp: Pose3Dimensional
    ) -> float:
        """
        The distance the gripper has to retrace from a grasp before it leaves the
        bounding box of `body`.

        :param body: The body whose bounding box the gripper has to leave.
        :param reference_T_grasp: The grasp frame, whose x-axis is the approach.
        :return: The distance in meters, zero when the grasp already lies outside the
            box.
        """
        bounding_box = body.collision.bounding_box_collection_in_frame(
            reference_frame=body
        ).bounding_box()

        body_T_grasp = body._world.transform(
            spatial_object=reference_T_grasp, target_frame=body
        ).to_np()
        grasp_position = body_T_grasp[:3, 3]
        # The grasp frame's x-axis is where the gripper comes from, so it retraces -x.
        retrace_direction = -body_T_grasp[:3, 0]
        intervals = (
            bounding_box.x_interval,
            bounding_box.y_interval,
            bounding_box.z_interval,
        )
        minimum = np.array([interval.lower for interval in intervals])
        maximum = np.array([interval.upper for interval in intervals])

        distances = [
            (
                (maximum[axis] if retrace_direction[axis] > 0 else minimum[axis])
                - grasp_position[axis]
            )
            / retrace_direction[axis]
            for axis in range(3)
            if not np.isclose(retrace_direction[axis], 0)
        ]
        return max(min(distances, default=0.0), 0.0)

    def _retreat_pose(
        self, *, reference_T_grasp: Pose3Dimensional, tool_goal: Pose3Dimensional
    ) -> Pose3Dimensional:
        """
        The tool frame goal :attr:`retreat_distance` above the grasp along the world's
        z-axis (a grasp frame's own z-axis can lie flat).

        :param reference_T_grasp: The grasp frame that was reached.
        :param tool_goal: The tool frame goal at the grasp, whose orientation is kept.
        :return: The retreat pose, in ``reference_T_grasp``'s frame.
        """
        target = reference_T_grasp.reference_frame
        world = target._world
        world_T_grasp = world.transform(
            spatial_object=reference_T_grasp.to_coordinate_change(),
            target_frame=world.root,
        )
        world_T_lift = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            z=self.retreat_distance, reference_frame=world.root
        )
        return Pose3Dimensional(
            world.transform(
                spatial_object=(world_T_lift @ world_T_grasp).position,
                target_frame=target,
            ),
            tool_goal.quaternion,
            reference_frame=target,
        )


@dataclass(eq=False, repr=False, kw_only=True)
class MovesToolCenterPoint(
    Action, HasPositionThresholdParameter, HasOrientationThresholdParameter, ABC
):
    """
    An action that moves an arm's tool center point.
    """

    position_threshold: float = 0.005
    """
    Tighter than that of a pose goal, so an approach does not stop short of a small
    object.
    """

    orientation_threshold: float = 0.02
    """
    Looser than that of a pose goal.
    """

    def tool_center_point_goal(
        self,
        *,
        target: Pose3Dimensional,
        arm: Arm,
        cruise_linear_velocity: float | None = None,
        cruise_angular_velocity: float | None = None,
    ) -> CartesianPose:
        """
        :param target: Where the tool center point should end up.
        :param arm: The arm whose tool center point is moved.
        :param cruise_linear_velocity: Speed of the tool center point, in m/s, or
            ``None`` for the default of :class:`CartesianPose`.
        :param cruise_angular_velocity: How fast the tool center point turns, in rad/s,
            or ``None`` for the default of :class:`CartesianPose`.
        :return: The goal moving the tool center point there, holding the task keeping
            the base still, see
            :meth:`~coraplex.robot_plans.actions.base.Action.keep_base_still`.
        """
        goal = CartesianPose(
            kinematic_chain=KinematicChain(
                root=self.controlled_root, tip=arm.end_effector.tool_frame
            ),
            goal_pose=target,
            cruise_linear_velocity=(
                DefaultCruiseVelocity.TRANSLATION
                if cruise_linear_velocity is None
                else cruise_linear_velocity
            ),
            cruise_angular_velocity=(
                DefaultCruiseVelocity.ROTATION
                if cruise_angular_velocity is None
                else cruise_angular_velocity
            ),
            position_threshold=self.position_threshold,
            orientation_threshold=self.orientation_threshold,
        )
        for node in self.keep_base_still():
            goal.add_node(node=node)
        return goal


@dataclass(eq=False, repr=False, kw_only=True)
class OperatesGripper(Action, ABC):
    """
    An action that brings a gripper into a configuration, such as opening or closing
    it.
    """

    gripper_goal_type: type[MovesGripperToConfiguration] = field(
        default=MoveFingers, init=False
    )
    """
    The kind of node bringing the gripper into the configurations this action asks for,
    as set by the plan transformations configuring the action.
    """


@dataclass(eq=False, repr=False, kw_only=True)
class TouchesTheSupportOfItsGrasp(
    Action, HasGraspCandidateParameter, HasArmParameter, ABC
):
    """
    An action that brings the gripper of :attr:`arm` around the object of
    :attr:`grasp_candidate`, where the gripper may touch the object, and its fingers the
    body the object rests on once a plan transformation names it.
    """

    support_the_fingers_touch: Body | None = field(default=None, init=False)
    """
    The body the grasped object rests on, which only the fingers may touch while the
    action runs, as set by the plan transformations configuring the action; ``None``
    lets the whole gripper touch anything.
    """

    def create_hand_contact_rules(self) -> list[CollisionRule]:
        """
        :return: New rules allowing what the gripper and the grasped object may touch
            while this action runs: anything, except that only the fingers may touch
            :attr:`support_the_fingers_touch`.
        """
        end_effector = self.arm.end_effector
        support = self.support_the_fingers_touch
        if support is None or not isinstance(end_effector, HasFingers):
            return [AllowCollisionForEndEffector(end_effector=end_effector)]
        object_bodies = self.grasp_candidate.graspable.bodies_with_collision
        hand_and_object = [*end_effector.bodies_with_collision, *object_bodies]
        return [
            AllowCollisionBetweenGroups(
                body_group_a=hand_and_object,
                body_group_b=[
                    body
                    for body in support._world.bodies_with_collision
                    if body is not support and body not in hand_and_object
                ],
            ),
            AllowCollisionBetweenGroups(
                body_group_a=[
                    body
                    for finger in end_effector.fingers
                    for body in finger.bodies_with_collision
                ],
                body_group_b=[support],
            ),
            AllowCollisionBetweenGroups(
                body_group_a=end_effector.bodies_with_collision,
                body_group_b=object_bodies,
            ),
            AllowCollisionBetweenGroups(
                body_group_a=object_bodies, body_group_b=[support]
            ),
        ]


@dataclass(eq=False, repr=False, kw_only=True)
class ReattachesBranches(Action, ABC):
    """
    An action that moves a branch of the kinematic structure under a new parent in the
    world model, such as an object it picks up or a robot it carries along.
    """

    reattaches_in_world_model: bool = field(default=True, init=False)
    """
    Whether the world model is told that a branch moved under its new parent, rather than
    contact carrying it there.
    """

    def reattach(
        self,
        *,
        branch_root: KinematicStructureEntity,
        new_parent: KinematicStructureEntity,
    ) -> list[StatechartNode]:
        """
        :param branch_root: The root of the branch to move.
        :param new_parent: The entity the branch is moved under.
        :return: The node moving `branch_root` under `new_parent`, none unless this
            action :attr:`reattaches_in_world_model`. Giskard moves it, since a change
            of the world from another process ends the motion it runs.
        """
        if not self.reattaches_in_world_model:
            return []
        return [
            MoveBranch(
                branch_root=branch_root,
                new_parent=new_parent,
                ticking_framework=Framework.GISKARDPY,
            )
        ]


@dataclass(eq=False, repr=False, kw_only=True)
class HasVariablePoses(Action, ABC):
    """
    An action with poses whose values are known only once it runs, such as goals that
    depend on how an object is held then. The poses are over float variables of the
    statechart, which the action sets.
    """

    @property
    @abstractmethod
    def variable_poses(self) -> list[Pose3Dimensional]:
        """
        :return: The poses of this action made by :meth:`create_variable_pose`.
        """

    @property
    def written_variables(self) -> list[FloatVariable]:
        """
        The variables of :attr:`variable_poses`, see
        :attr:`~cramph.node.StatechartNode.written_variables`.
        """
        return [
            variable
            for pose in self.variable_poses
            for variable in pose.free_variables()
        ]

    def create_variable_pose(
        self, *, name: str, reference_frame: CartesianFrame3Dimensional
    ) -> Pose3Dimensional:
        """
        :param name: Names the variables of the pose, unique among the variable poses of
            this action.
        :param reference_frame: The frame the pose is in.
        :return: A new pose over float variables of its own, which
            :meth:`set_variable_pose` sets.
        """
        reference_T_pose = (
            HomogeneousTransformationMatrix3Dimensional.create_with_variables(
                name=f"{self.name}/{name}"
            )
        )
        reference_T_pose.reference_frame = reference_frame
        return reference_T_pose.pose

    def set_up(self) -> None:
        """
        Differs from :meth:`~cramph.node.StatechartNode.set_up` in registering the float
        variables of :attr:`variable_poses`.
        """
        super().set_up()
        for pose in self.variable_poses:
            self.context.float_variable_data.register_expression(expression=pose)

    def set_variable_pose(
        self, *, variable_pose: Pose3Dimensional, value: Pose3Dimensional
    ) -> None:
        """
        :param variable_pose: One of :attr:`variable_poses`.
        :param value: The pose `variable_pose` takes, in any frame.
        """
        reference_T_pose = self.world.transform(
            spatial_object=value, target_frame=variable_pose.reference_frame
        )
        self.context.float_variable_data.set_value(
            expression=variable_pose,
            value=reference_T_pose.to_np()[:3, :4].T.flatten(),
        )
