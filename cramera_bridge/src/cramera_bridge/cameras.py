"""
How near and far a robot's camera sees, for the world model camera and the robot camera
of the 3D view, and which of a robot's cameras are one device, such as the color, depth
and infrared images of one RealSense.
"""

from __future__ import annotations

import logging
import math

import numpy
import trimesh
from typing_extensions import TYPE_CHECKING, Dict, Hashable, List, Sequence, Tuple

from cramera_bridge.geometry import NumericPose
from cramera_bridge.mesh_files import existing_mesh_file
from semantic_digital_twin.robots.robot_parts import Camera, RobotCamera
from semantic_digital_twin.world_description.connections import FixedConnection
from semantic_digital_twin.world_description.geometry import Mesh

if TYPE_CHECKING:
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.world_entity import (
        KinematicStructureEntity,
    )

logger = logging.getLogger(__name__)

NEAREST_SURFACE = 0.2
"""
How close to a camera that names no usable range of its own, in metres, a surface may be
and still count as seen, as CRAM's check whether a camera sees a body has it.

Nearer surfaces belong to the robot's own camera housing, such as the head mount that
wraps a PR2's kinect up to 7 cm ahead of its lens.
"""

NEAREST_DRAWN = 0.02
"""
The smallest near distance of the 3D view's robot camera, in metres.

The visual meshes of most housings, such as the PR2's head mount, reach about 1 cm ahead
of the lens; what a gripper holds lies 5 cm ahead or more and stays visible.
"""

HOUSING_MARGIN = 0.005
"""
How far past its housing, in metres, the robot camera starts to draw when the housing
reaches past :data:`NEAREST_DRAWN`, such as GARMI's head shell, 11 cm ahead of the lens.
"""

HOUSING_SAMPLES = 20000
"""
How many surface points of each housing shape are tested, with a fixed seed.
"""

FARTHEST_SURFACE = 10.0
"""
How far from a camera, in metres, a rendered ray reaches at most; a camera that names a
nearer end of its usable range is traced only that far.
"""

DEVICE_REACH = 0.1
"""
How far apart, in metres, the optical frames of cameras on one rigid part may be to
count as one device.

A RealSense's images lie within 7 cm of each other, as do a stereo pair and the camera
between them; the HSR's Xtion is 18 cm above its stereo cameras.
"""


class SeenDistances:
    """
    The distances from a camera between which a surface counts as seen.
    """

    @staticmethod
    def nearest_surface(camera: Camera) -> float:
        """
        :param camera: A camera.
        :return: How close to it, in metres, a surface may be and still count as seen:
            the nearest distance the camera names as usable, or :data:`NEAREST_SURFACE`
            for one that names none.
        """
        if camera.camera_range.minimum_distance > 0:
            return camera.camera_range.minimum_distance
        return NEAREST_SURFACE

    @staticmethod
    def farthest_surface(camera: Camera) -> float:
        """
        :param camera: A camera.
        :return: How far from it, in metres, a surface may be and still count as seen:
            the farthest distance the camera names as usable, but no farther than
            :data:`FARTHEST_SURFACE`.
        """
        return min(camera.camera_range.maximum_distance, FARTHEST_SURFACE)

    @staticmethod
    def nearest_drawn(world: World, camera: Camera) -> float:
        """
        :param world: The world holding the camera.
        :param camera: A camera.
        :return: The near distance of the 3D view's robot camera: just past the camera's
            housing, between :data:`NEAREST_DRAWN` and :data:`NEAREST_SURFACE`.
        """
        reach = SeenDistances.housing_reach(world, camera) + HOUSING_MARGIN
        return min(NEAREST_SURFACE, max(NEAREST_DRAWN, reach))

    @staticmethod
    def housing_reach(world: World, camera: Camera) -> float:
        """
        :param world: The world holding the camera.
        :param camera: A camera.
        :return: How far ahead of the lens, in metres, the camera's housing reaches into
            its view, up to :data:`NEAREST_SURFACE`; 0 if it does not. The housing is
            every visual shape on the camera's rigid part; what a joint moves, such as a
            gripper, is not part of it.
        """
        base = CameraDevices.rigid_base(world, camera.root)
        across = math.tan(float(camera.field_of_view.horizontal_angle) / 2)
        up = math.tan(float(camera.field_of_view.vertical_angle) / 2)
        reach = 0.0
        for body in world.bodies:
            if (
                not body.visual.shapes
                or CameraDevices.rigid_base(world, body) is not base
            ):
                continue
            camera_T_body = world.compute_forward_kinematics_np(
                root=camera.root, tip=body
            )
            for shape in body.visual.shapes:
                if isinstance(shape, Mesh) and existing_mesh_file(shape) is None:
                    # the 3D view cannot draw it either; the bundle lists it as missing
                    logger.warning(
                        "%s is not found on this machine; the housing of %s is measured "
                        "without it",
                        shape.filename,
                        camera.name,
                    )
                    continue
                try:
                    mesh = shape.mesh.copy()
                except (OSError, ValueError):
                    # a mesh file found here that cannot be read
                    continue
                if len(mesh.faces) == 0:
                    continue
                mesh.apply_transform(camera_T_body @ shape.origin.to_np())
                points, _ = trimesh.sample.sample_surface(mesh, HOUSING_SAMPLES, seed=0)
                x, y, z = points.T
                seen = (
                    (z > 0)
                    & (z < NEAREST_SURFACE)
                    & (numpy.abs(x) < across * z)
                    & (numpy.abs(y) < up * z)
                )
                if seen.any():
                    reach = max(reach, float(z[seen].max()))
        return reach


class CameraDevices:
    """
    A robot's cameras grouped into devices: cameras on one rigid part whose optical
    frames lie within :data:`DEVICE_REACH` of each other, directly or through another
    camera of the group.
    """

    @classmethod
    def one_per_device(
        cls, world: World, cameras: Sequence[RobotCamera]
    ) -> List[RobotCamera]:
        """
        :param world: The world holding the cameras.
        :param cameras: A robot's cameras.
        :return: One camera of each device, in the given order: its default camera, else
            its first.
        """
        mounts = [
            (
                cls.rigid_base(world, camera.root),
                NumericPose.of_entity(world, camera.root).position,
            )
            for camera in cameras
        ]
        kept = [
            next(
                (cameras[index] for index in group if cameras[index].default_camera),
                cameras[group[0]],
            )
            for group in cls.groups(mounts)
        ]
        return sorted(kept, key=cameras.index)

    @staticmethod
    def rigid_base(
        world: World, entity: KinematicStructureEntity
    ) -> KinematicStructureEntity:
        """
        :param world: The world holding the entity.
        :param entity: A body or region of the world.
        :return: The topmost entity it is fixed to with no joint between: the rigid part
            of the robot it sits on.
        """
        while entity is not world.root:
            connection = entity.parent_connection
            if not isinstance(connection, FixedConnection):
                break
            entity = connection.parent
        return entity

    @staticmethod
    def groups(
        mounts: Sequence[Tuple[Hashable, Tuple[float, float, float]]],
        reach: float = DEVICE_REACH,
    ) -> List[List[int]]:
        """
        :param mounts: The rigid part of each camera and the position of its optical
            frame.
        :param reach: The largest distance between two linked cameras of one device.
        :return: The camera indices of each device, ordered by their first camera.
        """
        device = list(range(len(mounts)))

        def root(index: int) -> int:
            while device[index] != index:
                index = device[index]
            return index

        for first, (base, position) in enumerate(mounts):
            for second in range(first + 1, len(mounts)):
                other_base, other_position = mounts[second]
                if base is other_base and math.dist(position, other_position) <= reach:
                    device[root(second)] = root(first)
        groups: Dict[int, List[int]] = {}
        for index in range(len(mounts)):
            groups.setdefault(root(index), []).append(index)
        return list(groups.values())
