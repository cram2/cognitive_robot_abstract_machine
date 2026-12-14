"""
How near and far a robot's camera sees, for the world model camera and the robot camera
of the 3D view, and which of a robot's cameras are one device, such as the color, depth
and infrared images of one RealSense.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy
import trimesh
from typing_extensions import TYPE_CHECKING, Sequence

from cramera_bridge.geometry import NumericPose
from cramera_bridge.mesh_files import existing_mesh_file
from semantic_digital_twin.robots.robot_parts import Camera, RobotCamera
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Mesh

if TYPE_CHECKING:
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.geometry import Shape
    from semantic_digital_twin.world_description.world_entity import (
        KinematicStructureEntity,
    )

logger = logging.getLogger(__name__)

# %% distances a camera sees


@dataclass(kw_only=True)
class SeenDistances:
    """
    The distances from a camera between which a surface counts as seen, and from which
    the 3D view's robot camera draws.
    """

    world: World
    """
    The world holding the camera.
    """

    camera: Camera
    """
    The camera the distances are measured from.
    """

    default_nearest_surface: float = 0.2
    """
    How close to a camera that names no usable range of its own, in metres, a surface
    may be and still count as seen, as CRAM's check whether a camera sees a body has it.
    """

    least_nearest_drawn: float = 0.02
    """
    The smallest near distance of the 3D view's robot camera, in metres.
    """

    housing_margin: float = 0.005
    """
    How far past the camera's housing, in metres, the robot camera starts to draw.
    """

    housing_samples: int = 20000
    """
    How many surface points of each housing shape are tested, with a fixed seed.
    """

    farthest_traced: float = 10.0
    """
    How far from the camera, in metres, a rendered ray reaches at most.
    """

    def nearest_surface(self) -> float:
        """
        :return: How close to the camera, in metres, a surface may be and still count as
            seen: the nearest distance the camera names as usable, else
            :attr:`default_nearest_surface`.
        """
        if self.camera.camera_range.minimum_distance > 0:
            return self.camera.camera_range.minimum_distance
        return self.default_nearest_surface

    def farthest_surface(self) -> float:
        """
        :return: How far from the camera, in metres, a surface may be and still count as
            seen: the farthest distance the camera names as usable, but no farther than
            :attr:`farthest_traced`.
        """
        return min(self.camera.camera_range.maximum_distance, self.farthest_traced)

    def nearest_drawn(self) -> float:
        """
        :return: The near distance of the 3D view's robot camera: :attr:`housing_margin`
            past the camera's housing, between :attr:`least_nearest_drawn` and
            :attr:`default_nearest_surface`.
        """
        reach = self.housing_reach() + self.housing_margin
        return min(self.default_nearest_surface, max(self.least_nearest_drawn, reach))

    def housing_reach(self) -> float:
        """
        :return: How far ahead of the lens, in metres, the camera's housing reaches into
            its view, up to :attr:`default_nearest_surface`; 0 if it does not.
        """
        return max(
            (self.reach_into_view(shape=shape) for shape in self.housing_shapes()),
            default=0.0,
        )

    def housing_shapes(self) -> list[Shape]:
        """
        :return: The visual shapes on the camera's rigid part, which no joint moves; what a
            joint moves, such as a gripper and what it holds, is no part of the housing.
        """
        devices = CameraDevices(world=self.world)
        rigid_part = devices.rigid_part_of(entity=self.camera.root)
        return [
            shape
            for body in self.world.bodies
            if body.visual.shapes and devices.rigid_part_of(entity=body) is rigid_part
            for shape in body.visual.shapes
        ]

    def reach_into_view(self, *, shape: Shape) -> float:
        """
        :param shape: A visual shape of the camera's housing.
        :return: How far ahead of the lens, in metres, the shape reaches into the camera's
            view, up to :attr:`default_nearest_surface`; 0 if it does not, or if its mesh
            cannot be read.
        """
        if isinstance(shape, Mesh) and existing_mesh_file(shape) is None:
            # the 3D view cannot draw it either; the bundle lists it as missing
            logger.warning(
                "%s is not found on this machine; the housing of %s is measured "
                "without it",
                shape.filename,
                self.camera.name,
            )
            return 0.0
        try:
            camera_mesh = shape.mesh_in_frame(target_frame=self.camera.root)
        except (OSError, ValueError):
            # a mesh file found here that cannot be read
            return 0.0
        if len(camera_mesh.faces) == 0:
            return 0.0
        camera_P_surface, _ = trimesh.sample.sample_surface(
            camera_mesh, self.housing_samples, seed=0
        )
        x, y, z = camera_P_surface.T
        across = math.tan(float(self.camera.field_of_view.horizontal_angle) / 2)
        up = math.tan(float(self.camera.field_of_view.vertical_angle) / 2)
        seen = (
            (z > 0)
            & (z < self.default_nearest_surface)
            & (numpy.abs(x) < across * z)
            & (numpy.abs(y) < up * z)
        )
        return float(z[seen].max()) if seen.any() else 0.0


# %% camera devices


@dataclass(kw_only=True)
class CameraMount:
    """
    Where a camera sits on its robot.
    """

    rigid_part: KinematicStructureEntity
    """
    The topmost entity the camera is fixed to with no joint between.
    """

    world_P_optical_frame: tuple[float, float, float]
    """
    The position of the camera's optical frame in the world.
    """


@dataclass(kw_only=True)
class CameraDevices:
    """
    A robot's cameras grouped into devices: cameras on one rigid part whose optical
    frames lie within :attr:`reach` of each other, directly or through another camera of
    the device.
    """

    world: World
    """
    The world holding the cameras.
    """

    reach: float = 0.1
    """
    How far apart, in metres, the optical frames of two linked cameras of one device may
    be.
    """

    def one_per_device(self, *, cameras: Sequence[RobotCamera]) -> list[RobotCamera]:
        """
        :param cameras: A robot's cameras.
        :return: One camera of each device, in the given order: its default camera, else
            its first.
        """
        mounts = [self.mount_of(camera=camera) for camera in cameras]
        kept = [
            next(
                (cameras[index] for index in device if cameras[index].default_camera),
                cameras[device[0]],
            )
            for device in self.devices_of(mounts=mounts)
        ]
        return sorted(kept, key=cameras.index)

    def mount_of(self, *, camera: Camera) -> CameraMount:
        """
        :param camera: A camera of the world.
        :return: Where it sits.
        """
        return CameraMount(
            rigid_part=self.rigid_part_of(entity=camera.root),
            world_P_optical_frame=NumericPose.of_entity(
                self.world, camera.root
            ).position,
        )

    def rigid_part_of(
        self, *, entity: KinematicStructureEntity
    ) -> KinematicStructureEntity:
        """
        :param entity: A body or region of the world.
        :return: The topmost entity it is fixed to with no joint between: the rigid part
            of the robot it sits on.
        """
        while entity is not self.world.root:
            connection = entity.parent_connection
            if not isinstance(connection, FixedConnection):
                break
            entity = connection.parent
        return entity

    def devices_of(self, *, mounts: Sequence[CameraMount]) -> list[list[int]]:
        """
        :param mounts: Where each camera sits.
        :return: The camera indices of each device, ordered by their first camera.
        """
        linked_to = list(range(len(mounts)))

        def device_index(camera_index: int) -> int:
            """
            :param camera_index: A camera's index.
            :return: The index the camera's device is known by so far.
            """
            while linked_to[camera_index] != camera_index:
                camera_index = linked_to[camera_index]
            return camera_index

        for first, first_mount in enumerate(mounts):
            for second in range(first + 1, len(mounts)):
                second_mount = mounts[second]
                distance = math.dist(
                    first_mount.world_P_optical_frame,
                    second_mount.world_P_optical_frame,
                )
                if (
                    first_mount.rigid_part is second_mount.rigid_part
                    and distance <= self.reach
                ):
                    linked_to[device_index(second)] = device_index(first)
        devices: dict[int, list[int]] = {}
        for camera_index in range(len(mounts)):
            devices.setdefault(device_index(camera_index), []).append(camera_index)
        return list(devices.values())
