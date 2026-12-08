"""
Moving the PR2 between its stands in the laboratory, tucking its arm in, and moving
hinged parts such as a door or a lid while the gripper holds them.

What keeps the base where it stands while the arm works is the base hold of each step:
CRAM's tool goals hold it, and the tucking, the gripper steps, the opening of the gripper
before a grasp and the door and lid motions here hold it too, so collision avoidance
cannot push it away. A drive alone moves the base, and lets it come up to the edge of
the bench.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import List

from coraplex.robot_plans.actions.base import GoalAction, ParallelAction
from coraplex.robot_plans.actions.core.pick_up import GraspingAction, ReachAction
from coraplex.robot_plans.actions.core.robot_body import ParkArmsAction
from coraplex.robot_plans.mixins import OperatesGripper
from cramph.composites import Parallel
from cramph.node import StatechartNode
from giskardpy.motion_statechart.tasks.cartesian_tasks import CartesianPose
from giskardpy.motion_statechart.tasks.grasped_mechanism import (
    ArticulateGraspedMechanism,
)
from giskardpy.motion_statechart.tasks.joint_tasks import JointPositionList
from giskardpy.motion_statechart.weights import DefaultWeights
from semantic_digital_twin.collision_checking.collision_matrix import CollisionRule
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionBetweenGroups,
    AllowCollisionForEndEffector,
)
from semantic_digital_twin.datastructures.definitions import GripperState
from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.robots.robot_parts import Arm
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain
from semantic_digital_twin.world_description.world_entity import Body

DRIVE_VELOCITY = 0.25
"""
How fast the base drives, in metres per second.
"""

DRIVE_POSITION_TOLERANCE = 0.002
"""
How far the base may stop from its stand, in metres.
"""

DRIVE_ORIENTATION_TOLERANCE = 0.005
"""
How far the base may stop turned from its stand's heading, in radians.
"""

# %% driving


@dataclass(eq=False, repr=False, kw_only=True)
class DriveAction(GoalAction):
    """
    Drives the base straight to a stand, up to furniture's edge if the stand is there.

    The base's own clearance is not kept from the environment while driving; the arms,
    the torso and the head still keep theirs.
    """

    target: Pose3Dimensional
    """
    Where the base stands at the end, facing along the pose's x axis.
    """

    cruise_linear_velocity: float = DRIVE_VELOCITY
    """
    How fast the base drives, in metres per second.
    """

    def base_bodies(self) -> List[Body]:
        """
        :return: The robot's colliding bodies that do not move with its torso.
        """
        lift = self.robot.torso.active_connections[0].child
        return [
            body
            for body in self.robot.bodies
            if body.has_collision() and not self.rides_on(body, lift)
        ]

    def rides_on(self, body: Body, carrier: Body) -> bool:
        """
        :param body: A body of the robot.
        :param carrier: Another body of the robot.
        :return: Whether the body hangs below the carrier in the robot's kinematic tree.
        """
        entity = body
        while entity is not self.robot.root:
            if entity is carrier:
                return True
            entity = entity.parent_connection.parent
        return False

    def create_temporary_collision_rules(self) -> List[CollisionRule]:
        """
        :return: An allowance for the base to come up to the furniture.
        """
        environment = [
            body
            for body in self.world.bodies
            if body not in self.robot.bodies and body.has_collision()
        ]
        return [
            AllowCollisionBetweenGroups(
                body_group_a=self.base_bodies(), body_group_b=environment
            )
        ]

    def create_goal(self) -> StatechartNode:
        return CartesianPose(
            name=type(self).__name__,
            kinematic_chain=KinematicChain(root=self.world.root, tip=self.robot.root),
            goal_pose=self.target,
            cruise_linear_velocity=self.cruise_linear_velocity,
            position_threshold=DRIVE_POSITION_TOLERANCE,
            orientation_threshold=DRIVE_ORIENTATION_TOLERANCE,
            weight=DefaultWeights.WEIGHT_ABOVE_COLLISION_AVOIDANCE,
        )


# %% mechanisms


@dataclass(eq=False, repr=False, kw_only=True)
class MechanismAction(ParallelAction):
    """
    Moves a door, a lid or another part on a joint of one degree of freedom to a
    position, while the gripper keeps its hold on the part and the base stands still.
    """

    part: Body
    """
    The part the gripper holds; its joint is the first joint of one degree of freedom
    above it.
    """

    arm: Arm
    """
    The arm whose gripper holds the part.
    """

    position: float
    """
    Where the joint ends, in its own unit.
    """

    @property
    def joint(self) -> ActiveConnection1DOF:
        """
        The joint the part moves on.
        """
        return self.part.get_first_parent_connection_of_type(
            connection_type=ActiveConnection1DOF
        )

    def create_steps(self) -> List[StatechartNode]:
        return [
            ArticulateGraspedMechanism(
                name=type(self).__name__,
                tip_link=self.arm.end_effector.tool_frame,
                environment_link=self.part,
                goal_position=self.position,
                holding_end_effector=self.arm.end_effector,
                mechanism_weight=DefaultWeights.WEIGHT_BELOW_COLLISION_AVOIDANCE,
            ),
            *self.keep_base_still(),
        ]


# %% grippers


@dataclass(eq=False, repr=False, kw_only=True)
class HeldBaseGripperAction(OperatesGripper, ParallelAction):
    """
    Opens or closes a gripper, with the base held where it stands; the gripper may touch
    what it is around.
    """

    arm: Arm
    """
    The arm whose gripper moves.
    """

    state: GripperState
    """
    Whether the gripper opens or closes.
    """

    def create_temporary_collision_rules(self) -> List[CollisionRule]:
        return [AllowCollisionForEndEffector(end_effector=self.arm.end_effector)]

    def create_steps(self) -> List[StatechartNode]:
        return [
            self.gripper_goal_type.create_gripper_goal(
                configuration=self.arm.end_effector.default_configuration(
                    state_type=self.state
                )
            ),
            *self.keep_base_still(),
        ]


@dataclass(eq=False, repr=False, kw_only=True)
class HeldBaseReachAction(ReachAction):
    """
    CRAM's reach, with the base held while the gripper opens at the pre-pose too: CRAM's
    tool goals hold the base, its opening of the gripper does not.
    """

    def create_steps(self) -> List[StatechartNode]:
        return [
            (
                Parallel(nodes=[step, *self.keep_base_still()])
                if isinstance(step, self.gripper_goal_type)
                else step
            )
            for step in super().create_steps()
        ]


@dataclass(eq=False, repr=False, kw_only=True)
class HeldBaseGraspingAction(GraspingAction):
    """
    CRAM's grasp, reaching as :class:`HeldBaseReachAction` does, so the base stays held
    while the gripper opens before the final approach.
    """

    def create_steps(self) -> List[StatechartNode]:
        return [
            (
                HeldBaseReachAction(**step.designator_parameter)
                if type(step) is ReachAction
                else step
            )
            for step in super().create_steps()
        ]


# %% arms


@dataclass(eq=False, repr=False, kw_only=True)
class HeldBaseJointsAction(ParallelAction):
    """
    Moves named joints to positions, with the base held where it stands so that
    collision avoidance cannot move it.
    """

    goal_state: JointState
    """
    The joints and where they end.
    """

    def create_steps(self) -> List[StatechartNode]:
        return [JointPositionList(goal_state=self.goal_state), *self.keep_base_still()]


@dataclass(eq=False, repr=False, kw_only=True)
class TuckArmsAction(ParkArmsAction):
    """
    CRAM's parking of the arms, with the base held where it stands.
    """

    raise_torso: bool = False
    """
    Whether the torso is raised to the top of its travel as well.

    The controller moves the torso along with the arms to reach their goals, so it
    drifts over a long task; raising it where nothing is in the way gives the next
    station the same start.
    """

    def park_joint_state(self) -> JointState:
        """
        :return: The arms' park positions, with the torso at its top if it is raised.
        """
        state = super().park_joint_state()
        if not self.raise_torso:
            return state
        torso = self.robot.torso.active_connections
        return JointState(
            connections=[*state.connections, *torso],
            target_values=[
                *state.target_values,
                *(connection.dof.limits.upper.position for connection in torso),
            ],
        )

    def create_steps(self) -> List[StatechartNode]:
        return [*super().create_steps(), *self.keep_base_still()]
