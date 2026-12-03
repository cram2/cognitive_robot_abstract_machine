"""
A goal that moves a mechanism, such as a door or a drawer, by the handle the robot
holds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from krrood_spatial_math.spatial_types import Pose
from semantic_digital_twin.robots.robot_parts import EndEffector
from semantic_digital_twin.world_description.connections import ActiveConnection1DOF
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)
from cramph.node import EndedByOwner
from giskardpy.motion_statechart.weights import DefaultWeights
from giskardpy.motion_statechart.mixins import HasTipLinkParameter
from cramph.node import CompositeNode, NodeArtifacts
from giskardpy.motion_statechart.tasks.collision_avoidance import (
    UpdateTemporaryCollisionRules,
)
from giskardpy.motion_statechart.tasks.cartesian_tasks import (
    CartesianPose,
    RigidCoupling,
)
from giskardpy.motion_statechart.tasks.joint_tasks import JointPositionList, JointState
from semantic_digital_twin.world_description.kinematic_chain import KinematicChain


@dataclass(eq=False, repr=False, kw_only=True)
class ArticulateGraspedMechanism(EndedByOwner, CompositeNode, HasTipLinkParameter):
    """
    Drive the degree of freedom of a 1-dof mechanism in an environment to a position
    while keeping the end effector fixed relative to the grasped part. The mechanism
    moves only as fast as the end effector can move with it.

    :attr:`tip_link` is the end effector grasping the part.

    Assumes that the grasped part (e.g. a handle or a bottle cap) has already been
    grasped. Works with any mechanism whose grasped part hangs below an
    :class:`ActiveConnection1DOF`, e.g. drawers, doors, or screw caps.

    While it runs, :attr:`holding_end_effector`, if given, may touch its surroundings.
    """

    environment_link: KinematicStructureEntity
    """
    Name of the handle that was grasped.
    """

    goal_position: float
    """
    The position the degree of freedom is driven to, in rad or m; clamped to its limits
    once this goal expands.
    """

    holding_end_effector: EndEffector | None = None
    """
    The end effector holding the grasped part, which is let off collision avoidance
    while this goal runs, or None to keep every collision check.
    """

    mechanism_tolerance: float = 0.1
    """
    How far, in rad or m, the degree of freedom may stay from :attr:`goal_position` for
    the mechanism to count as in position, since the real mechanism can stop short of
    where the model puts it.
    """

    mechanism_weight: float = DefaultWeights.WEIGHT_BELOW_COLLISION_AVOIDANCE
    """
    Weight of the goal driving the degree of freedom of the mechanism.

    Below collision avoidance, because following a mechanism contorts the arm against
    whatever is around it, and at a higher weight the solver buys the trajectory by
    pushing the arm through what is in its way.
    """

    grasp_weight: float = DefaultWeights.WEIGHT_ABOVE_COLLISION_AVOIDANCE
    """
    Weight of the tasks keeping the end effector fixed relative to the grasped part.

    .. warning:: Unlike most goals, this one is weighted above collision avoidance on
        purpose. Holding on to the grasped part has to matter more than both moving the
        mechanism and keeping clear of collisions: at a lower weight the solver buys
        clearance by letting the end effector drift off the grasped part, and moves the
        mechanism without the end effector holding on to it.
    """

    def expand(self) -> None:
        """
        Create the goal that turns the joint of the mechanism to :attr:`goal_position`,
        clipped to the joint's limits, while the tip keeps holding the handle.
        """
        self.connection = self.environment_link.get_first_parent_connection_of_type(
            ActiveConnection1DOF
        )
        limits = self.connection.dof.limits
        self.goal_position = float(
            np.clip(self.goal_position, limits.lower.position, limits.upper.position)
        )

        allowances = []
        if self.holding_end_effector is not None:
            allowances.append(
                UpdateTemporaryCollisionRules.for_end_effector(
                    end_effector=self.holding_end_effector
                )
            )
        self._add_children_to_statechart(
            nodes=[
                *allowances,
                JointPositionList(
                    name="hinge goal",
                    goal_state=JointState.from_mapping(
                        {self.connection: self.goal_position}
                    ),
                    weight=self.mechanism_weight,
                    threshold=self.mechanism_tolerance,
                ),
                CartesianPose(
                    name="hold handle",
                    kinematic_chain=KinematicChain(
                        root=self.environment_link, tip=self.tip_link
                    ),
                    goal_pose=Pose(reference_frame=self.tip_link),
                    weight=self.grasp_weight,
                ),
                RigidCoupling(
                    name="move with handle",
                    kinematic_chain=KinematicChain(
                        root=self.environment_link, tip=self.tip_link
                    ),
                    weight=self.grasp_weight,
                ),
            ]
        )

    def build_artifacts(self) -> NodeArtifacts:
        """
        Observe True while the degree of freedom is at its goal, whatever the grip does,
        because the real mechanism may hold the end effector a little off the grasped
        part of the model.
        """
        [mechanism_goal] = [
            node for node in self.nodes if isinstance(node, JointPositionList)
        ]
        return NodeArtifacts(observation=mechanism_goal.observation_variable)
