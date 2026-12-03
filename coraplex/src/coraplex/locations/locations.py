"""
Where the robot can stand to reach or to see a target, sampled from costmaps of the
world as it is when they are sampled.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from typing_extensions import Iterator

from coraplex.datastructures.enums import ReachFraction
from coraplex.locations.base import Location
from coraplex.locations.costmaps import (
    Costmap,
    OccupancyCostmap,
    RingCostmap,
    VisibilityCostmap,
)
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from cramph.context import StatechartContext
from semantic_digital_twin.robots.robot_parts import AbstractRobot, Arm
from krrood_spatial_math.spatial_types import Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional


@dataclass(kw_only=True)
class CostmapLocation(Location, ABC):
    """
    A location whose candidates are sampled from a costmap of the world as it is when
    they are sampled.
    """

    context: StatechartContext = field(kw_only=True)
    """
    The context of the plan the location is sampled for, whose robot is the one to stand
    and whose world the costmap is built from.
    """

    map_resolution: float = field(default=0.02, kw_only=True)
    """
    Edge length, in meters, of a cell of the costmap the candidates are sampled from.
    """

    map_cells: int = field(default=200, kw_only=True)
    """
    Number of cells along each side of that costmap.
    """

    @property
    def robot(self) -> AbstractRobot:
        """
        :return: The robot to stand.
        """
        return self.context.require_extension(extension_type=RobotAccess).robot

    @property
    def sampling_seed(self) -> int | None:
        """
        :return: The seed of the plan the location is sampled for, so a run can be
            repeated; ``None`` samples afresh each time.
        """
        return self.context.require_extension(
            extension_type=StatementGrounding
        ).sampling_seed

    @abstractmethod
    def costmap(self) -> Costmap:
        """
        :return: The costmap the candidates are sampled from, built from the world as it
            is now.
        """

    def candidates(self) -> Iterator[Pose2Dimensional]:
        return self.costmap().sample(
            number_of_samples=self.number_of_samples, seed=self.sampling_seed
        )

    def _in_world(self, *, pose: Pose3Dimensional) -> Pose3Dimensional:
        """
        :param pose: A pose in any frame of the world.
        :return: Where `pose` is in the world frame now, so a pose given relative to a
            body follows that body.
        """
        world = self.context.world
        return world.transform(spatial_object=pose, target_frame=world.root)


@dataclass(kw_only=True)
class ReachabilityLocation(CostmapLocation):
    """
    Where the robot can stand to reach a target with one arm.
    """

    target_pose: Pose3Dimensional
    """
    The pose the arm is to reach.

    Given relative to a body, it is where that body is when the candidates are sampled.
    """

    arm: Arm
    """
    The arm with which to reach the target.
    """

    reach_fraction: float = ReachFraction.GRASPING
    """
    The fraction of the arm's length the robot stands off the target by.
    """

    ring_standard_deviation: int = field(default=15, kw_only=True)
    """
    How far, in cells, the standing poses spread around the stand-off distance.
    """

    def costmap(self) -> Costmap:
        """
        :return: Standing poses clear of the surroundings, at the arm's reach distance
            around the target.
        """
        target_pose = self._in_world(pose=self.target_pose)
        occupancy = OccupancyCostmap.default_map(
            robot=self.robot,
            target=target_pose,
            resolution=self.map_resolution,
            cells=self.map_cells,
        )
        ring = RingCostmap.from_arm_reach_distance(
            arm=self.arm,
            origin=target_pose,
            reach_fraction=self.reach_fraction,
            resolution=self.map_resolution,
            cells=self.map_cells,
            standard_deviation=self.ring_standard_deviation,
        )
        return occupancy & ring

    def candidates(self) -> Iterator[Pose2Dimensional]:
        """
        :return: The poses sampled from the costmap, in the order they were sampled,
            leaving out those farther from the target along the floor than the arm is
            long, since the target cannot be reached from there.
        """
        target = self._in_world(pose=self.target_pose).position
        arm_length = float(self.arm.approximate_length())
        for candidate in super().candidates():
            offset = candidate.position.to_np()[:2] - target.to_np()[:2]
            if np.linalg.norm(offset) <= arm_length:
                yield candidate


@dataclass(kw_only=True)
class VisibilityLocation(CostmapLocation):
    """
    Where the robot can stand to see a target with its camera.
    """

    target_pose: Pose3Dimensional
    """
    The pose that should be visible.

    Given relative to a body, it is where that body is when the candidates are sampled.
    """

    def costmap(self) -> Costmap:
        """
        :return: Standing poses clear of the surroundings from which the target is in
            view.
        """
        target_pose = self._in_world(pose=self.target_pose)
        camera = self.robot.get_default_camera()
        occupancy = OccupancyCostmap.default_map(
            robot=self.robot,
            target=target_pose,
            resolution=self.map_resolution,
            cells=self.map_cells,
        )
        visibility = VisibilityCostmap(
            minimum_height=camera.minimal_height,
            maximum_height=camera.maximal_height,
            world=self.context.world,
            width=self.map_cells,
            height=self.map_cells,
            resolution=self.map_resolution,
            origin=target_pose,
        )
        return occupancy & visibility
