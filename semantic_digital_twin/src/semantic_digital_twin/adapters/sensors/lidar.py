"""
Lidars a robot carries and the sources their readings come from.
"""

# %% Imports
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from typing_extensions import Self, TYPE_CHECKING

from semantic_digital_twin.datastructures.joint_state import JointState
from semantic_digital_twin.datastructures.lidar_reading import LidarReading
from semantic_digital_twin.datastructures.scan_pattern import ScanPattern
from semantic_digital_twin.robots.exceptions import MissingInputSourceError
from semantic_digital_twin.robots.input_source import InputSource
from semantic_digital_twin.robots.robot_part_mixins import (
    HasInputSource,
    TGenericInputSource,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobotPart, Sensor
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.world_entity import (
    KinematicStructureEntity,
)

if TYPE_CHECKING:
    from rclpy.node import Node

    from semantic_digital_twin.datastructures.camera_rendering import RayIntersections


# %% where readings come from


@dataclass(kw_only=True)
class LidarSource(InputSource, ABC):
    """
    Where the readings of a lidar come from, either the world or a real scanner.
    """

    @abstractmethod
    def get_lidar_reading(self, *, lidar: Lidar) -> LidarReading:
        """
        :param lidar: The lidar whose beams are read.
        :return: The most recent sweep of that lidar.
        """

    @property
    @abstractmethod
    def has_reading(self) -> bool:
        """
        :return: Whether :meth:`get_lidar_reading` has a sweep to hand back.
        """


@dataclass(kw_only=True)
class SimulatedLidarSource(LidarSource):
    """
    A source that measures the world's collision geometry by casting a ray along every
    beam of the lidar's scan pattern.

    The lidar's :attr:`Lidar.mounting_bodies` are invisible to it, as a real scanner is
    built not to see the body it is mounted on.
    """

    @property
    def has_reading(self) -> bool:
        return True

    def get_lidar_reading(self, *, lidar: Lidar) -> LidarReading:
        world_T_lidar = lidar.root.global_transform.to_np()
        world_V_beams = lidar.scan_pattern.beam_directions @ world_T_lidar[:3, :3].T
        world_P_lidar = np.tile(
            world_T_lidar[:3, 3], (lidar.scan_pattern.beam_count, 1)
        )

        ray_intersections = lidar.root._world.ray_tracer.ray_test(
            origin_points=world_P_lidar,
            target_points=world_P_lidar
            + world_V_beams * lidar.scan_pattern.maximum_range,
            multiple_hits=True,
            min_distance=lidar.scan_pattern.minimum_range,
            max_distance=lidar.scan_pattern.maximum_range,
        )
        seen = self._hits_beside_mounting(
            lidar=lidar, ray_intersections=ray_intersections
        )

        return LidarReading(
            reference_frame=lidar.root,
            scan_pattern=lidar.scan_pattern,
            ranges=self._nearest_hit_per_beam(
                points=ray_intersections.hit_points[seen],
                index_ray=ray_intersections.ray_indices[seen],
                world_P_lidar=world_P_lidar,
                beam_count=lidar.scan_pattern.beam_count,
            ),
        )

    def _hits_beside_mounting(
        self, *, lidar: Lidar, ray_intersections: RayIntersections
    ) -> npt.NDArray[np.bool_]:
        """
        :param lidar: The lidar whose beams were cast.
        :param ray_intersections: Every surface the beams met.
        :return: For every intersection, whether it lies on something other than the
            lidar's :attr:`Lidar.mounting_bodies`.
        """
        mounting_bodies = lidar.mounting_bodies
        return np.array(
            [body not in mounting_bodies for body in ray_intersections.bodies],
            dtype=bool,
        )

    def _nearest_hit_per_beam(
        self,
        *,
        points: npt.NDArray[np.float64],
        index_ray: npt.NDArray[np.int_],
        world_P_lidar: npt.NDArray[np.float64],
        beam_count: int,
    ) -> npt.NDArray[np.float64]:
        """
        Reduces the hits of a ray test to the one distance each beam measures.

        :param points: The positions where the beams met a surface.
        :param index_ray: The beam each of those positions belongs to.
        :param world_P_lidar: The origin of every beam.
        :param beam_count: How many beams were cast.
        :return: The distance of the closest hit per beam, and ``numpy.inf`` for beams
            that hit nothing.

        .. note:: A beam can meet several surfaces, and the ray test does not order its
            hits, so the closest one is picked explicitly.
        """
        distances = np.full(beam_count, np.inf)
        hit_distances = np.linalg.norm(points - world_P_lidar[index_ray], axis=1)
        np.minimum.at(distances, index_ray, hit_distances)
        return distances


# %% the lidar a robot carries


@dataclass(eq=False, kw_only=True)
class Lidar(Sensor, AbstractRobotPart, HasInputSource[LidarSource], ABC):
    """
    A lidar is a sensor that measures the distance to the surfaces around it along a fan
    of beams.

    Subclasses state where they are mounted, and a source decides whether the readings
    are measured in the world or received from a real scanner.
    """

    scan_pattern: ScanPattern = field(kw_only=True)
    """
    The directions this lidar sweeps and the distances it can measure.
    """

    source: TGenericInputSource = field(
        default_factory=SimulatedLidarSource, kw_only=True
    )
    """
    Where the readings of this lidar come from.
    """

    @property
    def mounting_bodies(self) -> set[KinematicStructureEntity]:
        """
        :return: The mount of this lidar and the bodies it hangs from through fixed
            connections, up to the root of its robot and below the world root; empty for
            a lidar no robot carries.

        .. note:: Bodies beside the mount, and bodies behind a movable connection such
            as an arm and what it holds, are not mounting bodies.
        """
        robot = self._robot
        if robot is None:
            return set()
        world_root = self.root._world.root
        body = self.root
        mounting_bodies = {body}
        while (
            body is not robot.root
            and isinstance(body.parent_connection, FixedConnection)
            and body.parent_connection.parent is not world_root
        ):
            body = body.parent_connection.parent
            mounting_bodies.add(body)
        return mounting_bodies

    def get_lidar_reading(self) -> LidarReading:
        """
        :return: The most recent sweep of this lidar.
        :raises MissingInputSourceError: If nothing says where the readings come from.
        """
        if self.source is None:
            raise MissingInputSourceError(robot_part=self)
        return self.source.get_lidar_reading(lidar=self)

    def setup_hardware_interfaces(self):
        pass

    def setup_joint_states(self) -> list[JointState]:
        return []

    @classmethod
    def simulated_source(cls) -> LidarSource:
        return SimulatedLidarSource()

    def real_source(self, *, node: Node) -> LidarSource:
        from semantic_digital_twin.adapters.ros.lidar import SubscribedLidarSource

        return SubscribedLidarSource(node=node, topic_name=self.topic_name)

    @classmethod
    @abstractmethod
    def from_source(
        cls, *, robot_root: KinematicStructureEntity, source: LidarSource
    ) -> Self:
        """
        :param robot_root: The root of the robot carrying this lidar.
        :param source: Where the readings come from, such as a real scanner on a topic.
        :return: This lidar, mounted on the body and sweeping the pattern its robot
            description declares.
        """

    @classmethod
    def from_simulated_source(cls, *, robot_root: KinematicStructureEntity) -> Self:
        """
        :param robot_root: The root of the robot carrying this lidar.
        :return: This lidar, measuring the world it stands in.
        """
        return cls.from_source(robot_root=robot_root, source=cls.simulated_source())

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> Self:
        return cls.from_simulated_source(robot_root=robot_root)
