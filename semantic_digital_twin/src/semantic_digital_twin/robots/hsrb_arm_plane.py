"""
The vertical plane the Toyota HSR's arm swings its hand in: how far ahead of the HSR's
root its arm puts the tool frame at a height and tilt, and with which joint positions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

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

    wrist_to_tool: np.ndarray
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

    def joint_state_reaching(self, *, base_T_tool: np.ndarray) -> JointState:
        """
        :param base_T_tool: Where the tool frame is to be, relative to the HSR's root;
            it has to lie in the arm's plane.
        :return: The arm's joint state that puts the tool frame there, as near as the
            searches get, in :attr:`world`.
        :raises HSRBToolFrameHeightUnreachableError: If the arm does not put the tool
            frame at the pose's height, tilted as near to the pose as it allows.
        """
        hand_tilt = self._closest_hand_tilt(base_R_tool=base_T_tool[:3, :3])
        base_P_wrist = base_T_tool[:3, 3] - hand_tilt.wrist_to_tool
        placements = self._wrist_placements(
            flex_sum=hand_tilt.flex_sum, wrist_height=base_P_wrist[2]
        )
        if not placements:
            raise HSRBToolFrameHeightUnreachableError(tool_height=base_T_tool[2, 3])
        placement = min(
            placements,
            key=lambda candidate: abs(base_P_wrist[0] - candidate.wrist_distance_ahead),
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
            base_R_tool=base_T_tool[:3, :3]
        )
        return JointState.from_str_dict(positions, self.world)

    def compute_reach(
        self, *, tool_height: float, base_R_tool: np.ndarray
    ) -> HSRBArmReach:
        """
        :param tool_height: How high above the HSR's root the tool frame is to be.
        :param base_R_tool: How the tool frame is to be turned, relative to the HSR's
            root.
        :return: How far ahead the arm puts the tool frame at that height, tilted as
            near to that turn as the arm allows.
        """
        hand_tilt = self._closest_hand_tilt(base_R_tool=base_R_tool)
        placements = self._wrist_placements(
            flex_sum=hand_tilt.flex_sum,
            wrist_height=tool_height - hand_tilt.wrist_to_tool[2],
        )
        return HSRBArmReach(
            distances_ahead=sorted(
                placement.wrist_distance_ahead + float(hand_tilt.wrist_to_tool[0])
                for placement in placements
            ),
            resolution=self.reach_resolution,
        )

    def _closest_hand_tilt(self, *, base_R_tool: np.ndarray) -> HSRBHandTilt:
        """
        Tilt the hand, its arm and wrist roll joints at zero, as near to ``base_R_tool``
        as the arm allows.

        :param base_R_tool: How the tool frame is to be turned, relative to the HSR's
            root.
        :return: The tilt, and where it puts the tool frame relative to the wrist.
        """
        end_effector = self.robot.end_effector
        wanted_approach = base_R_tool @ end_effector.approach_axis.to_np()[:3]
        self._set_joint_positions(
            positions={HSRBJoint.ARM_ROLL: 0.0, HSRBJoint.WRIST_ROLL: 0.0}
        )
        flex_sum = max(
            self._possible_flex_sums(),
            key=lambda candidate: (
                self._approach_direction(flex_sum=candidate) @ wanted_approach
            ),
        )
        self._tilt_hand(flex_sum=flex_sum)
        return HSRBHandTilt(
            flex_sum=float(flex_sum),
            wrist_to_tool=self._pose_relative_to_root(entity=end_effector.tool_frame)[
                :3, 3
            ]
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
            base_P_wrist = self._wrist_position()
            arm_lift = lowest_lift + wrist_height - base_P_wrist[2]
            if lowest_lift <= arm_lift <= highest_lift:
                placements.append(
                    HSRBWristPlacement(
                        arm_flex=float(arm_flex),
                        arm_lift=float(arm_lift),
                        wrist_distance_ahead=float(base_P_wrist[0]),
                    )
                )
        return placements

    def _wrist_roll(self, *, base_R_tool: np.ndarray) -> float:
        """
        :param base_R_tool: How the tool frame is to be turned, relative to the HSR's
            root.
        :return: The wrist roll that turns the tool frame, from where the arm now puts
            it unrolled, about the hand's approach as far as ``base_R_tool`` is turned.
        """
        tool_frame = self.robot.end_effector.tool_frame
        unrolled_R_tool = (
            self._pose_relative_to_root(entity=tool_frame)[:3, :3].T @ base_R_tool
        )
        angle = math.atan2(unrolled_R_tool[1, 0], unrolled_R_tool[0, 0])
        return min(
            [angle, -angle],
            key=lambda roll: self._orientation_error(
                wrist_roll=roll, base_R_tool=base_R_tool
            ),
        )

    def _orientation_error(
        self, *, wrist_roll: float, base_R_tool: np.ndarray
    ) -> float:
        """
        :param wrist_roll: The wrist roll to try.
        :param base_R_tool: How the tool frame is to be turned, relative to the HSR's
            root.
        :return: How far the tool frame is turned from ``base_R_tool`` with the wrist
            rolled by ``wrist_roll``, as the norm of the two rotations' difference.
        """
        self._set_joint_positions(positions={HSRBJoint.WRIST_ROLL: wrist_roll})
        tool_frame = self.robot.end_effector.tool_frame
        return float(
            np.linalg.norm(
                self._pose_relative_to_root(entity=tool_frame)[:3, :3] - base_R_tool
            )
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

    def _approach_direction(self, *, flex_sum: float) -> np.ndarray:
        """
        :param flex_sum: The sum of arm and wrist flex to tilt the hand by.
        :return: The direction the hand approaches along when tilted by ``flex_sum``,
            relative to the HSR's root.
        """
        self._tilt_hand(flex_sum=flex_sum)
        end_effector = self.robot.end_effector
        return (
            self._pose_relative_to_root(entity=end_effector.tool_frame)[:3, :3]
            @ end_effector.approach_axis.to_np()[:3]
        )

    def _wrist_position(self) -> np.ndarray:
        """
        :return: Where the wrist flex joint stands, relative to the HSR's root.
        """
        wrist = self.world.get_connection_by_name(HSRBJoint.WRIST_FLEX).child
        return self._pose_relative_to_root(entity=wrist)[:3, 3]

    def _pose_relative_to_root(self, *, entity: KinematicStructureEntity) -> np.ndarray:
        """
        :return: The pose of ``entity`` relative to the HSR's root.
        """
        return self.world.compute_forward_kinematics_np(self.robot.root, entity)

    def _position_limits(self, *, joint: HSRBJoint) -> tuple[float, float]:
        """
        :return: The lower and upper position limit of ``joint``.
        """
        limits = self.world.get_connection_by_name(joint).dof.limits
        return limits.lower.position, limits.upper.position

    def _set_joint_positions(self, *, positions: dict[HSRBJoint, float]) -> None:
        """
        Set the joints of :attr:`robot` to ``positions``.
        """
        JointState.from_str_dict(positions, self.world).apply_to(self.world)
