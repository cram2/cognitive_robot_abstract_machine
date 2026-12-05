"""
The vertical plane the Toyota HSR's arm swings its hand in: how far ahead of the HSR's
root its arm puts the tool frame at a height and tilt, and with which joint positions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    RotationMatrix,
    Vector3Dimensional,
)

from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.robots.exceptions import (
    HSRBToolFrameHeightUnreachableError,
)
from semantic_digital_twin.robots.hsrb import HSRB, HSRBJoint
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

# %% where the hand and the wrist stand


@dataclass(kw_only=True)
class HSRBHandTilt:
    """
    How far the HSR's hand is tilted in its arm's plane, and where that puts the tool
    frame relative to the wrist.
    """

    flex_sum: float
    """
    The sum of the arm flex and wrist flex positions the hand is tilted by.
    """

    wrist_to_tool: Vector3Dimensional
    """
    The vector from the wrist flex joint to the tool frame, in the frame of the HSR's
    root.
    """


@dataclass(kw_only=True)
class HSRBWristPlacement:
    """
    A position of the HSR's arm flex and lift that puts its wrist at a height.
    """

    arm_flex: float
    """
    The arm flex joint's position.
    """

    arm_lift: float
    """
    The arm lift joint's position.
    """

    wrist_distance_ahead: float
    """
    How far ahead of the HSR's root the wrist flex joint stands.
    """


# %% how far ahead the arm reaches


@dataclass(kw_only=True)
class HSRBArmReach:
    """
    How far ahead of the HSR's root its arm puts the tool frame, at one height and tilt.
    """

    distances_ahead: list[float]
    """
    The distances ahead the arm puts the tool frame at, one per arm flex position the
    search tries that puts it at the height, in ascending order.
    """

    resolution: float
    """
    How near a distance has to come to one of :attr:`distances_ahead` to be reached.
    """

    def reaches(self, *, distance_ahead: float) -> bool:
        """
        :param distance_ahead: How far ahead of the HSR's root the tool frame is to be.
        :return: Whether the arm puts the tool frame that far ahead.
        """
        return any(
            abs(reached - distance_ahead) <= self.resolution
            for reached in self.distances_ahead
        )


# %% the arm's plane


@dataclass(kw_only=True)
class HSRBArmPlane:
    """
    The vertical plane the HSR's arm swings its hand in while its arm roll joint stands
    at zero.

    In that plane the hand's tilt depends on the sum of arm and wrist flex alone, and
    the wrist's place on arm flex and lift alone.
    """

    search_step_count: int = 600
    """
    How many positions each search tries within a joint's limits.
    """

    reach_resolution: float = 0.005
    """
    How near, in metres, a goal has to come to a distance the arm reaches for the arm
    to count as reaching it: about how far apart the searches' positions put the tool
    frame.
    """

    robot: HSRB = field(init=False)
    """
    An HSR in a world of its own, whose joints the searches set, so that no other HSR
    moves.
    """

    world: World = field(init=False)
    """
    The world holding nothing but :attr:`robot`.
    """

    def __post_init__(self) -> None:
        """
        Read the HSR from its description into a world of its own.
        """
        self.robot = HSRB.from_description()
        self.world = self.robot._world

    def joint_state_reaching(
        self, *, root_T_tool: HomogeneousTransformationMatrix3Dimensional
    ) -> JointState:
        """
        :param root_T_tool: Where the tool frame is to be, relative to an HSR's root, in
            whichever world; it has to lie in the arm's plane.
        :return: The arm's joint state that puts the tool frame there, as near as the
            searches get, in :attr:`world`.
        :raises HSRBToolFrameHeightUnreachableError: If the arm does not put the tool
            frame at the pose's height, tilted as near to the pose as it allows.
        """
        root_T_tool = HomogeneousTransformationMatrix3Dimensional(
            data=root_T_tool, reference_frame=self.robot.root
        )
        hand_tilt = self._closest_hand_tilt(root_R_tool=root_T_tool.rotation_matrix)
        root_P_wrist = root_T_tool.position - hand_tilt.wrist_to_tool
        placements = self._wrist_placements(
            flex_sum=hand_tilt.flex_sum, wrist_height=float(root_P_wrist.z)
        )
        if not placements:
            raise HSRBToolFrameHeightUnreachableError(
                tool_height=float(root_T_tool.position.z)
            )
        placement = min(
            placements,
            key=lambda candidate: abs(
                float(root_P_wrist.x) - candidate.wrist_distance_ahead
            ),
        )
        positions = {
            HSRBJoint.ARM_LIFT: placement.arm_lift,
            HSRBJoint.ARM_FLEX: placement.arm_flex,
            HSRBJoint.ARM_ROLL: 0.0,
            HSRBJoint.WRIST_FLEX: hand_tilt.flex_sum - placement.arm_flex,
            HSRBJoint.WRIST_ROLL: 0.0,
        }
        self._set_joint_positions(positions=positions)
        positions[HSRBJoint.WRIST_ROLL] = self._wrist_roll(
            root_R_tool=root_T_tool.rotation_matrix
        )
        return JointState.from_str_dict(mapping=positions, world=self.world)

    def compute_reach(
        self, *, tool_height: float, root_R_tool: RotationMatrix
    ) -> HSRBArmReach:
        """
        :param tool_height: How high above the HSR's root the tool frame is to be.
        :param root_R_tool: How the tool frame is to be turned, relative to an HSR's
            root, in whichever world.
        :return: How far ahead the arm puts the tool frame at that height, tilted as
            near to that turn as the arm allows.
        """
        hand_tilt = self._closest_hand_tilt(
            root_R_tool=RotationMatrix(
                data=root_R_tool, reference_frame=self.robot.root
            )
        )
        placements = self._wrist_placements(
            flex_sum=hand_tilt.flex_sum,
            wrist_height=tool_height - float(hand_tilt.wrist_to_tool.z),
        )
        return HSRBArmReach(
            distances_ahead=sorted(
                placement.wrist_distance_ahead + float(hand_tilt.wrist_to_tool.x)
                for placement in placements
            ),
            resolution=self.reach_resolution,
        )

    def _closest_hand_tilt(self, *, root_R_tool: RotationMatrix) -> HSRBHandTilt:
        """
        Tilt the hand, its arm and wrist roll joints at zero, as near to ``root_R_tool``
        as the arm allows.

        :param root_R_tool: How the tool frame is to be turned, relative to the root of
            :attr:`robot`.
        :return: The tilt, and where it puts the tool frame relative to the wrist.
        """
        end_effector = self.robot.end_effector
        root_T_wanted_tool = HomogeneousTransformationMatrix3Dimensional(
            data=root_R_tool,
            reference_frame=self.robot.root,
            child_frame=end_effector.tool_frame,
        )
        wanted_approach = root_T_wanted_tool @ end_effector.approach_axis
        self._set_joint_positions(
            positions={HSRBJoint.ARM_ROLL: 0.0, HSRBJoint.WRIST_ROLL: 0.0}
        )
        flex_sum = max(
            self._possible_flex_sums(),
            key=lambda candidate: float(
                self._approach_direction(flex_sum=candidate) @ wanted_approach
            ),
        )
        self._tilt_hand(flex_sum=flex_sum)
        return HSRBHandTilt(
            flex_sum=float(flex_sum),
            wrist_to_tool=self._pose_relative_to_root(
                entity=end_effector.tool_frame
            ).position
            - self._wrist_position(),
        )

    def _wrist_placements(
        self, *, flex_sum: float, wrist_height: float
    ) -> list[HSRBWristPlacement]:
        """
        :param flex_sum: The sum of arm and wrist flex the hand is tilted by.
        :param wrist_height: How high above the HSR's root the wrist is to be.
        :return: For each arm flex position the search tries that leaves the wrist
            flex within its limits, the lift that puts the wrist at ``wrist_height``,
            where that lies within the lift's limits.
        """
        lowest_lift, highest_lift = self._position_limits(joint=HSRBJoint.ARM_LIFT)
        lowest_wrist_flex, highest_wrist_flex = self._position_limits(
            joint=HSRBJoint.WRIST_FLEX
        )
        placements = []
        for arm_flex in np.linspace(
            *self._position_limits(joint=HSRBJoint.ARM_FLEX), self.search_step_count
        ):
            if not lowest_wrist_flex <= flex_sum - arm_flex <= highest_wrist_flex:
                continue
            self._set_joint_positions(
                positions={
                    HSRBJoint.ARM_LIFT: lowest_lift,
                    HSRBJoint.ARM_FLEX: arm_flex,
                }
            )
            root_P_wrist = self._wrist_position()
            arm_lift = lowest_lift + wrist_height - float(root_P_wrist.z)
            if lowest_lift <= arm_lift <= highest_lift:
                placements.append(
                    HSRBWristPlacement(
                        arm_flex=float(arm_flex),
                        arm_lift=arm_lift,
                        wrist_distance_ahead=float(root_P_wrist.x),
                    )
                )
        return placements

    def _wrist_roll(self, *, root_R_tool: RotationMatrix) -> float:
        """
        :param root_R_tool: How the tool frame is to be turned, relative to the root of
            :attr:`robot`.
        :return: The wrist roll that turns the tool frame, from where the arm now puts
            it unrolled, about the hand's approach as far as ``root_R_tool`` is turned.
        """
        tool_frame = self.robot.end_effector.tool_frame
        unrolled_T_tool = (
            self._pose_relative_to_root(entity=tool_frame).inverse()
            @ root_R_tool.to_coordinate_change()
        )
        *_, angle = unrolled_T_tool.rotation_matrix.rpy
        return min(
            [float(angle), -float(angle)],
            key=lambda roll: self._orientation_error(
                wrist_roll=roll, root_R_tool=root_R_tool
            ),
        )

    def _orientation_error(
        self, *, wrist_roll: float, root_R_tool: RotationMatrix
    ) -> float:
        """
        :param wrist_roll: The wrist roll to try.
        :param root_R_tool: How the tool frame is to be turned, relative to the root of
            :attr:`robot`.
        :return: The angle the tool frame is turned away from ``root_R_tool`` with the
            wrist rolled by ``wrist_roll``.
        """
        self._set_joint_positions(positions={HSRBJoint.WRIST_ROLL: wrist_roll})
        tool_frame = self.robot.end_effector.tool_frame
        return float(
            self._pose_relative_to_root(
                entity=tool_frame
            ).rotation_matrix.rotational_distance(other=root_R_tool)
        )

    def _possible_flex_sums(self) -> np.ndarray:
        """
        :return: The sums of arm and wrist flex the search tries within the joints'
            limits.
        """
        lowest_arm_flex, highest_arm_flex = self._position_limits(
            joint=HSRBJoint.ARM_FLEX
        )
        lowest_wrist_flex, highest_wrist_flex = self._position_limits(
            joint=HSRBJoint.WRIST_FLEX
        )
        return np.linspace(
            lowest_arm_flex + lowest_wrist_flex,
            highest_arm_flex + highest_wrist_flex,
            self.search_step_count,
        )

    def _tilt_hand(self, *, flex_sum: float) -> None:
        """
        Tilt the hand by ``flex_sum``, the sum of arm and wrist flex, with the arm
        flexed by as much of it as the arm flex's limits allow.
        """
        arm_flex = float(
            np.clip(flex_sum, *self._position_limits(joint=HSRBJoint.ARM_FLEX))
        )
        self._set_joint_positions(
            positions={
                HSRBJoint.ARM_FLEX: arm_flex,
                HSRBJoint.WRIST_FLEX: flex_sum - arm_flex,
            }
        )

    def _approach_direction(self, *, flex_sum: float) -> Vector3Dimensional:
        """
        :param flex_sum: The sum of arm and wrist flex to tilt the hand by.
        :return: The direction the hand approaches along when tilted by ``flex_sum``,
            relative to the HSR's root.
        """
        self._tilt_hand(flex_sum=flex_sum)
        end_effector = self.robot.end_effector
        return (
            self._pose_relative_to_root(entity=end_effector.tool_frame)
            @ end_effector.approach_axis
        )

    def _wrist_position(self) -> Point3Dimensional:
        """
        :return: Where the wrist flex joint stands, relative to the HSR's root.
        """
        wrist = self.world.get_connection_by_name(name=HSRBJoint.WRIST_FLEX).child
        return self._pose_relative_to_root(entity=wrist).position

    def _pose_relative_to_root(
        self, *, entity: KinematicStructureEntity
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        :return: The pose of ``entity`` relative to the HSR's root.
        """
        return self.world.compute_forward_kinematics(root=self.robot.root, tip=entity)

    def _position_limits(self, *, joint: HSRBJoint) -> tuple[float, float]:
        """
        :return: The lower and upper position limit of ``joint``.
        """
        limits = self.world.get_connection_by_name(name=joint).dof.limits
        return limits.lower.position, limits.upper.position

    def _set_joint_positions(self, *, positions: dict[HSRBJoint, float]) -> None:
        """
        Set the joints of :attr:`robot` to ``positions``.
        """
        JointState.from_str_dict(mapping=positions, world=self.world).apply_to(
            world=self.world
        )
