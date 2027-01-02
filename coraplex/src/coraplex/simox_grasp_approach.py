"""
Rank carton grasps for the requested approach from the robot's standing position.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import NDArray
from typing_extensions import TYPE_CHECKING

if TYPE_CHECKING:
    from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
    from semantic_digital_twin.semantic_annotations.mixins import IsGraspable
    from semantic_digital_twin.world_description.world_entity import Body

# %% Approach relative to the standing position


class GraspApproach(StrEnum):
    """
    Which direction is tried first when picking up a carton.
    """

    AUTO = "auto"
    FRONT = "front"
    TOP = "top"
    LEFT = "left"
    RIGHT = "right"
    BACK = "back"
    ANY = "any"

    def direction(self, *, toward_carton: NDArray[np.float64]) -> NDArray[np.float64]:
        """
        :param toward_carton: Unit horizontal heading from the robot to the carton.
        :return: Preferred inward approach in world coordinates.
        """
        if self is GraspApproach.TOP:
            return np.array([0.0, 0.0, -1.0])
        forward = np.r_[toward_carton, 0.0]
        left = np.array([-forward[1], forward[0], 0.0])
        return {
            GraspApproach.BACK: -forward,
            GraspApproach.LEFT: -left,
            GraspApproach.RIGHT: left,
        }.get(self, forward)


# %% Geometry of a candidate on a carton


@dataclass(frozen=True, order=True, kw_only=True)
class CartonGraspScore:
    """
    How well a carton grasp fits the approach and the face it enters.
    """

    from_below: bool
    """
    Whether the approach is predominantly upward from under the carton.
    """

    outside_preferred_direction: bool
    """
    Whether the approach is closer to the perpendicular plane than to the requested
    axis.
    """

    face_error: float
    """
    Combined angular and normalized position error from the center of the face.
    """

    direction_error: float
    """
    Cosine distance to the preferred approach.
    """


@dataclass(kw_only=True)
class CartonGraspOrder:
    """
    Geometry shared by the candidates offered in one planning request.
    """

    world_R_carton: NDArray[np.float64]
    """
    Rotation that expresses the carton's vectors in the world frame.
    """

    carton_bounds: NDArray[np.float64]
    """
    Lower and upper corners of the grasp surface in its own frame.
    """

    world_approach: NDArray[np.float64]
    """
    Preferred inward unit vector, or zero when no horizontal bearing can be defined.
    """

    @classmethod
    def from_scene(
        cls, *, graspable: IsGraspable, robot_root: Body, approach: GraspApproach
    ) -> CartonGraspOrder:
        """
        Capture the relevant geometry while the carton and robot are in place.
        """
        world_T_carton = graspable.root.global_transform.to_np()
        world_T_robot = robot_root.global_transform.to_np()
        bounds = graspable.grasp_surface().bounds
        world_P_carton = world_T_carton @ np.r_[bounds.mean(axis=0), 1.0]
        forward = world_P_carton[:2] - world_T_robot[:2, 3]
        if np.linalg.norm(forward) == 0:
            forward = world_T_robot[:2, 0]
        distance = np.linalg.norm(forward)
        heading = forward / distance if distance > 0 else forward
        return cls(
            world_R_carton=world_T_carton[:3, :3],
            carton_bounds=bounds,
            world_approach=approach.direction(toward_carton=heading),
        )

    def score(self, *, candidate: GraspCandidate) -> CartonGraspScore:
        """
        Score the original grasp pose so its calibrated contact geometry is retained.
        """
        carton_T_grasp = candidate.grasp_pose.to_np()
        carton_V_approach = carton_T_grasp[:3, 0]
        world_V_approach = self.world_R_carton @ carton_V_approach
        alignment = float(np.dot(world_V_approach, self.world_approach))
        perpendicular = float(
            np.linalg.norm(np.cross(world_V_approach, self.world_approach))
        )
        return CartonGraspScore(
            from_below=bool(world_V_approach[2] > np.linalg.norm(world_V_approach[:2])),
            outside_preferred_direction=alignment <= 0 or alignment < perpendicular,
            face_error=self.face_error(carton_T_grasp=carton_T_grasp),
            direction_error=1.0 - alignment,
        )

    def face_error(self, *, carton_T_grasp: NDArray[np.float64]) -> float:
        """
        Measure skew and edge proximity at the face crossed by the grasp axis.
        """
        approach, position = carton_T_grasp[:3, 0], carton_T_grasp[:3, 3]
        face_axis = int(np.argmax(np.abs(approach)))
        across_face = np.arange(len(approach)) != face_axis
        entry_plane = self.carton_bounds[int(approach[face_axis] < 0), face_axis]
        entry = position + approach * (
            (entry_plane - position[face_axis]) / approach[face_axis]
        )
        face_center = self.carton_bounds.mean(axis=0)[across_face]
        face_half_width = np.ptp(self.carton_bounds, axis=0)[across_face] / 2
        center_offset = np.abs(entry[across_face] - face_center)
        relative_offset = np.divide(
            center_offset,
            face_half_width,
            out=np.zeros_like(center_offset),
            where=face_half_width > 0,
        )
        return float(
            np.hypot(np.linalg.norm(approach[across_face]), relative_offset.max())
        )
