"""
Converters of ROS 2 messages into spatial types and shapes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing_extensions import Any

import geometry_msgs.msg as geometry_msgs
import numpy as np
from sensor_msgs.msg import LaserScan
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker

from semantic_digital_twin.adapters.package_resolver import PackageUriResolver
from semantic_digital_twin.adapters.ros.exceptions import LaserScanBeamCountMismatch
from semantic_digital_twin.adapters.ros.msg_converter import (
    Ros2ToSemDTConverter,
    InputType,
    OutputType,
)
from semantic_digital_twin.datastructures.lidar_reading import LidarReading
from semantic_digital_twin.datastructures.scan_pattern import ScanPattern
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Vector3Dimensional,
    Quaternion,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.geometry import (
    Color,
    Box,
    Scale,
    Cylinder,
    Sphere,
    Mesh,
)


@dataclass(kw_only=True)
class TransformToSemDTConverter(
    Ros2ToSemDTConverter[
        geometry_msgs.Transform, HomogeneousTransformationMatrix3Dimensional
    ]
):
    """
    Converts a transform that names no frames into a transformation matrix without
    reference and child frame.
    """

    @classmethod
    def convert(
        cls, *, data: geometry_msgs.Transform, world: World
    ) -> HomogeneousTransformationMatrix3Dimensional:
        return HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
            pos_x=data.translation.x,
            pos_y=data.translation.y,
            pos_z=data.translation.z,
            quat_x=data.rotation.x,
            quat_y=data.rotation.y,
            quat_z=data.rotation.z,
            quat_w=data.rotation.w,
        )


@dataclass(kw_only=True)
class TransformStampedToSemDTConverter(
    Ros2ToSemDTConverter[
        geometry_msgs.TransformStamped, HomogeneousTransformationMatrix3Dimensional
    ]
):
    """
    Converts a transform into a transformation matrix between the bodies of the world
    that its header and child frame name; a frame left empty stays unset.
    """

    @classmethod
    def convert(
        cls, *, data: geometry_msgs.TransformStamped, world: World
    ) -> HomogeneousTransformationMatrix3Dimensional:
        result = TransformToSemDTConverter.convert(data=data.transform, world=world)
        if data.header.frame_id != "":
            result.reference_frame = world.get_kinematic_structure_entity_by_name(
                name=data.header.frame_id
            )
        if data.child_frame_id != "":
            result.child_frame = world.get_kinematic_structure_entity_by_name(
                name=data.child_frame_id
            )
        return result


@dataclass(kw_only=True)
class PoseStampedToSemDTConverter(
    Ros2ToSemDTConverter[geometry_msgs.PoseStamped, Pose3Dimensional]
):
    """
    Converts a stamped ROS pose into a pose given in the world body its header names.
    """

    @classmethod
    def convert(
        cls, *, data: geometry_msgs.PoseStamped, world: World
    ) -> Pose3Dimensional:
        result = Pose3Dimensional.from_xyz_quaternion(
            pos_x=data.pose.position.x,
            pos_y=data.pose.position.y,
            pos_z=data.pose.position.z,
            quat_x=data.pose.orientation.x,
            quat_y=data.pose.orientation.y,
            quat_z=data.pose.orientation.z,
            quat_w=data.pose.orientation.w,
        )
        if data.header.frame_id != "":
            result.reference_frame = world.get_kinematic_structure_entity_by_name(
                name=data.header.frame_id
            )
        return result


@dataclass(kw_only=True)
class PoseToSemDTConverter(Ros2ToSemDTConverter[geometry_msgs.Pose, Pose3Dimensional]):
    """
    Converts a ROS pose into a pose given in no frame.
    """

    @classmethod
    def convert(cls, *, data: geometry_msgs.Pose, world: World) -> Pose3Dimensional:
        result = Pose3Dimensional.from_xyz_quaternion(
            pos_x=data.position.x,
            pos_y=data.position.y,
            pos_z=data.position.z,
            quat_x=data.orientation.x,
            quat_y=data.orientation.y,
            quat_z=data.orientation.z,
            quat_w=data.orientation.w,
        )
        return result


@dataclass(kw_only=True)
class PointStampedToSemDTConverter(
    Ros2ToSemDTConverter[geometry_msgs.PointStamped, Point3Dimensional]
):
    """
    Converts a stamped ROS point into a point given in the world body its header names.
    """

    @classmethod
    def convert(cls, *, data: OutputType, world: World) -> InputType:
        result = Point3Dimensional(
            data.point.x,
            data.point.y,
            data.point.z,
        )
        if data.header.frame_id != "":
            result.reference_frame = world.get_kinematic_structure_entity_by_name(
                name=data.header.frame_id
            )
        return result


@dataclass(kw_only=True)
class Vector3StampedToSemDTConverter(
    Ros2ToSemDTConverter[geometry_msgs.Vector3Stamped, Vector3Dimensional]
):
    """
    Converts a stamped ROS vector into a vector given in the world body its header
    names.
    """

    @classmethod
    def convert(
        cls, *, data: geometry_msgs.Vector3Stamped, world: World
    ) -> Vector3Dimensional:
        result = Vector3Dimensional(
            data.vector.x,
            data.vector.y,
            data.vector.z,
        )
        if data.header.frame_id != "":
            result.reference_frame = world.get_kinematic_structure_entity_by_name(
                name=data.header.frame_id
            )
        return result


@dataclass(kw_only=True)
class QuaternionToSemDTConverter(
    Ros2ToSemDTConverter[geometry_msgs.QuaternionStamped, Quaternion]
):
    @classmethod
    def convert(
        cls, *, data: geometry_msgs.QuaternionStamped, world: World
    ) -> Quaternion:
        result = Quaternion(
            data.quaternion.x,
            data.quaternion.y,
            data.quaternion.z,
            data.quaternion.w,
        )
        if data.header.frame_id != "":
            result.reference_frame = world.get_kinematic_structure_entity_by_name(
                name=data.header.frame_id
            )
        return result


@dataclass(kw_only=True)
class ColorToSemDTConverter(Ros2ToSemDTConverter[ColorRGBA, Color]):
    @classmethod
    def convert(cls, *, data: OutputType, world: World) -> InputType:
        return Color.from_rgba(red=data.r, green=data.g, blue=data.b, opacity=data.a)


@dataclass(kw_only=True)
class CubeMarkerToSemDTConverter(Ros2ToSemDTConverter[Marker, Box]):
    """
    Converts a ROS cube marker into a box.
    """

    @classmethod
    def can_convert(cls, *, data: Any) -> bool:
        return super().can_convert(data=data) and data.type == Marker.CUBE

    @classmethod
    def convert(cls, *, data: Marker, world: World) -> Box:
        result = Box(
            origin=PoseToSemDTConverter.convert(
                data=data.pose, world=world
            ).to_coordinate_change(),
            color=ColorToSemDTConverter.convert(data=data.color, world=world),
            scale=Scale(x=data.scale.x, y=data.scale.y, z=data.scale.z),
        )
        result.origin.reference_frame = world.get_kinematic_structure_entity_by_name(
            name=data.header.frame_id
        )
        return result


@dataclass(kw_only=True)
class CylinderMarkerToSemDTConverter(Ros2ToSemDTConverter[Marker, Cylinder]):
    """
    Converts a ROS cylinder marker into a cylinder.
    """

    @classmethod
    def can_convert(cls, *, data: Any) -> bool:
        return super().can_convert(data=data) and data.type == Marker.CYLINDER

    @classmethod
    def convert(cls, *, data: Marker, world: World) -> Cylinder:
        result = Cylinder(
            origin=PoseToSemDTConverter.convert(
                data=data.pose, world=world
            ).to_coordinate_change(),
            color=ColorToSemDTConverter.convert(data=data.color, world=world),
            width=data.scale.x,
            height=data.scale.z,
        )
        result.origin.reference_frame = world.get_kinematic_structure_entity_by_name(
            name=data.header.frame_id
        )
        return result


@dataclass(kw_only=True)
class SphereMarkerToSemDTConverter(Ros2ToSemDTConverter[Marker, Sphere]):
    """
    Converts a ROS sphere marker into a sphere.
    """

    @classmethod
    def can_convert(cls, *, data: Any) -> bool:
        return super().can_convert(data=data) and data.type == Marker.SPHERE

    @classmethod
    def convert(cls, *, data: Marker, world: World) -> Sphere:
        result = Sphere(
            origin=PoseToSemDTConverter.convert(
                data=data.pose, world=world
            ).to_coordinate_change(),
            color=ColorToSemDTConverter.convert(data=data.color, world=world),
            radius=data.scale.x / 2,
        )
        result.origin.reference_frame = world.get_kinematic_structure_entity_by_name(
            name=data.header.frame_id
        )
        return result


@dataclass(kw_only=True)
class MeshMarkerToSemDTConverter(Ros2ToSemDTConverter[Marker, Mesh]):
    """
    Converts a ROS mesh marker into a mesh read from the file it names.
    """

    @classmethod
    def can_convert(cls, *, data: Any) -> bool:
        return super().can_convert(data=data) and data.type == Marker.MESH_RESOURCE

    @classmethod
    def local_filename_of(cls, *, mesh_resource: str) -> str:
        """
        :return: The path of the marker's mesh on this machine: ``package://`` URIs are
            resolved in the local install, a ``file://`` prefix is dropped.
        """
        if mesh_resource.startswith("package://"):
            return PackageUriResolver().resolve(uri=mesh_resource)
        return mesh_resource.removeprefix("file://")

    @classmethod
    def convert(cls, *, data: Marker, world: World) -> Mesh:
        result = Mesh(
            origin=PoseToSemDTConverter.convert(
                data=data.pose, world=world
            ).to_coordinate_change(),
            color=ColorToSemDTConverter.convert(data=data.color, world=world),
            scale=Scale(x=data.scale.x, y=data.scale.y, z=data.scale.z),
            filename=cls.local_filename_of(mesh_resource=data.mesh_resource),
        )
        result.origin.reference_frame = world.get_kinematic_structure_entity_by_name(
            name=data.header.frame_id
        )
        return result


@dataclass(kw_only=True)
class LaserScanToSemDTConverter(Ros2ToSemDTConverter[LaserScan, LidarReading]):
    @classmethod
    def convert(cls, *, data: LaserScan, world: World) -> LidarReading:
        root = world.get_kinematic_structure_entity_by_name(name=data.header.frame_id)
        scan_pattern = ScanPattern(
            minimum_angle=data.angle_min,
            maximum_angle=data.angle_max,
            angle_increment=data.angle_increment,
            minimum_range=data.range_min,
            maximum_range=data.range_max,
        )
        if scan_pattern.beam_count != len(data.ranges):
            raise LaserScanBeamCountMismatch(
                beam_count=scan_pattern.beam_count,
                range_count=len(data.ranges),
            )
        return LidarReading(
            reference_frame=root,
            scan_pattern=scan_pattern,
            ranges=np.asarray(data.ranges, dtype=float),
        )
