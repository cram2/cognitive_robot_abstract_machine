"""
Converters from spatial types and shapes of the world to ROS 2 messages.
"""

from __future__ import annotations

from dataclasses import dataclass

import geometry_msgs.msg as geometry_msgs
import std_msgs.msg as std_msgs
import visualization_msgs.msg as visualization_msgs
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker

from semantic_digital_twin.adapters.ros.msg_converter import (
    SemDTToRos2Converter,
    InputType,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Vector3Dimensional,
    Quaternion,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.world_description.geometry import (
    Box,
    Cylinder,
    Sphere,
    Mesh,
)
from krrood_image.color import Color


@dataclass(kw_only=True)
class HomogeneousTransformationMatrix3DimensionalToRos2Converter(
    SemDTToRos2Converter[
        HomogeneousTransformationMatrix3Dimensional, geometry_msgs.TransformStamped
    ]
):
    """
    Converts a transformation into a ROS transform between the names of its frames.
    """

    @classmethod
    def convert(
        cls, *, data: HomogeneousTransformationMatrix3Dimensional
    ) -> geometry_msgs.TransformStamped:
        """
        Like :meth:`SemDTToRos2Converter.convert`; the names of the reference and the
        child frame, where set, become ``frame_id`` and ``child_frame_id``.
        """
        result = geometry_msgs.TransformStamped()
        if data.reference_frame is not None:
            result.header.frame_id = str(data.reference_frame.name)
        if data.child_frame is not None:
            result.child_frame_id = str(data.child_frame.name)
        position = data.position.to_np()
        orientation = data.rotation_matrix.quaternion.to_np()
        result.transform.translation = geometry_msgs.Vector3(
            x=position[0], y=position[1], z=position[2]
        )
        result.transform.rotation = geometry_msgs.Quaternion(
            x=orientation[0],
            y=orientation[1],
            z=orientation[2],
            w=orientation[3],
        )
        return result


@dataclass(kw_only=True)
class PoseToRos2StampedConverter(
    SemDTToRos2Converter[Pose3Dimensional, geometry_msgs.PoseStamped]
):
    """
    Converts a pose into a stamped ROS pose, stamped with its frame's name.
    """

    @classmethod
    def convert(cls, *, data: Pose3Dimensional) -> geometry_msgs.PoseStamped:
        """
        Like :meth:`SemDTToRos2Converter.convert`; the name of the reference frame,
        where set, becomes ``frame_id``.
        """
        result = geometry_msgs.PoseStamped()
        if data.reference_frame is not None:
            result.header.frame_id = str(data.reference_frame.name)
        position = data.position.to_np()
        orientation = data.rotation_matrix.quaternion.to_np()
        result.pose.position = geometry_msgs.Point(
            x=position[0], y=position[1], z=position[2]
        )
        result.pose.orientation = geometry_msgs.Quaternion(
            x=orientation[0],
            y=orientation[1],
            z=orientation[2],
            w=orientation[3],
        )
        return result


@dataclass(kw_only=True)
class PoseToRos2Converter(SemDTToRos2Converter[Pose3Dimensional, geometry_msgs.Pose]):
    """
    Converts a pose into a ROS pose, dropping its frame.
    """

    @classmethod
    def convert(cls, *, data: Pose3Dimensional) -> geometry_msgs.Pose:
        """
        Like :meth:`SemDTToRos2Converter.convert`; the reference frame is dropped.
        """
        result = geometry_msgs.Pose()
        position = data.position.to_np()
        orientation = data.rotation_matrix.quaternion.to_np()
        result.position = geometry_msgs.Point(
            x=position[0], y=position[1], z=position[2]
        )
        result.orientation = geometry_msgs.Quaternion(
            x=orientation[0],
            y=orientation[1],
            z=orientation[2],
            w=orientation[3],
        )
        return result


@dataclass(kw_only=True)
class Point3DimensionalToRos2Converter(
    SemDTToRos2Converter[Point3Dimensional, geometry_msgs.PointStamped]
):
    """
    Converts a point into a stamped ROS point, stamped with its frame's name.
    """

    @classmethod
    def convert(cls, *, data: Point3Dimensional) -> geometry_msgs.PointStamped:
        """
        Like :meth:`SemDTToRos2Converter.convert`; the name of the reference frame,
        where set, becomes ``frame_id``.
        """
        point_stamped = geometry_msgs.PointStamped()
        if data.reference_frame is not None:
            point_stamped.header.frame_id = str(data.reference_frame.name)
        position = data.evaluate()
        point_stamped.point = geometry_msgs.Point(
            x=position[0], y=position[1], z=position[2]
        )
        return point_stamped


@dataclass(kw_only=True)
class Vector3ToRos2Converter(
    SemDTToRos2Converter[Vector3Dimensional, geometry_msgs.Vector3Stamped]
):
    """
    Converts a vector into a stamped ROS vector, stamped with its frame's name.
    """

    @classmethod
    def convert(cls, *, data: Vector3Dimensional) -> geometry_msgs.Vector3Stamped:
        """
        Like :meth:`SemDTToRos2Converter.convert`; the name of the reference frame,
        where set, becomes ``frame_id``.
        """
        vector_stamped = geometry_msgs.Vector3Stamped()
        if data.reference_frame is not None:
            vector_stamped.header.frame_id = str(data.reference_frame.name)
        vector = data.evaluate()
        vector_stamped.vector = geometry_msgs.Vector3(
            x=vector[0], y=vector[1], z=vector[2]
        )
        return vector_stamped


@dataclass(kw_only=True)
class QuaternionToRos2Converter(
    SemDTToRos2Converter[Quaternion, geometry_msgs.QuaternionStamped]
):
    """
    Converts a quaternion into a ROS stamped quaternion.
    """

    @classmethod
    def convert(cls, *, data: Quaternion) -> geometry_msgs.QuaternionStamped:
        """
        Like :meth:`SemDTToRos2Converter.convert`; the name of the reference frame,
        where set, becomes ``frame_id``.
        """
        vector_stamped = geometry_msgs.QuaternionStamped()
        if data.reference_frame is not None:
            vector_stamped.header.frame_id = str(data.reference_frame.name)
        vector = data.evaluate()
        vector_stamped.quaternion = geometry_msgs.Quaternion(
            x=vector[0], y=vector[1], z=vector[2], w=vector[3]
        )
        return vector_stamped


@dataclass(kw_only=True)
class ColorToRos2Converter(SemDTToRos2Converter[Color, ColorRGBA]):
    """
    Converts a color into a ROS color by its red, green and blue channels and opacity.
    """

    @classmethod
    def convert(cls, *, data: Color) -> ColorRGBA:
        """
        Like :meth:`SemDTToRos2Converter.convert`.
        """
        return std_msgs.ColorRGBA(r=data.red, g=data.green, b=data.blue, a=data.opacity)


@dataclass(kw_only=True)
class ShapeToRos2Converter(SemDTToRos2Converter[InputType, Marker]):
    """
    Base of the converters that turn a shape into a ROS marker drawing it.
    """

    @classmethod
    def convert(cls, *, data: InputType) -> Marker:
        """
        Like :meth:`SemDTToRos2Converter.convert`; the marker carries the shape's color
        and origin, framed in the shape's reference frame, and is left for a subclass to
        give a type and a scale.
        """
        marker = visualization_msgs.Marker()
        reference_frame = data.origin.reference_frame
        marker.header.frame_id = str(reference_frame.name)
        marker.color = ColorToRos2Converter.convert(data=data.color)
        marker.pose = PoseToRos2Converter.convert(data=data.origin.pose)
        return marker


@dataclass(kw_only=True)
class BoxToRos2Converter(ShapeToRos2Converter[Box]):
    """
    Converts a box into a ROS cube marker.
    """

    @classmethod
    def convert(cls, *, data: Box) -> Marker:
        """
        :meth:`ShapeToRos2Converter.convert`, as a cube of the box's scale.
        """
        marker = super().convert(data=data)
        marker.type = visualization_msgs.Marker.CUBE
        marker.scale.x = data.scale.x
        marker.scale.y = data.scale.y
        marker.scale.z = data.scale.z
        return marker


@dataclass(kw_only=True)
class CylinderToRos2Converter(ShapeToRos2Converter[Cylinder]):
    """
    Converts a cylinder into a ROS cylinder marker.
    """

    @classmethod
    def convert(cls, *, data: Cylinder) -> Marker:
        """
        :meth:`ShapeToRos2Converter.convert`, as a cylinder of the cylinder's width and
        height.
        """
        marker = super().convert(data=data)
        marker.type = visualization_msgs.Marker.CYLINDER
        marker.scale.x = data.width
        marker.scale.y = data.width
        marker.scale.z = data.height
        return marker


@dataclass(kw_only=True)
class SphereToRos2Converter(ShapeToRos2Converter[Sphere]):
    """
    Converts a sphere into a ROS sphere marker.
    """

    @classmethod
    def convert(cls, *, data: Sphere) -> Marker:
        """
        :meth:`ShapeToRos2Converter.convert`, as a sphere of the sphere's diameter.
        """
        marker = super().convert(data=data)
        marker.type = visualization_msgs.Marker.SPHERE
        marker.scale.x = data.radius * 2
        marker.scale.y = data.radius * 2
        marker.scale.z = data.radius * 2
        return marker


@dataclass(kw_only=True)
class FileMeshToRos2Converter(ShapeToRos2Converter[Mesh]):
    """
    Converts a mesh to a marker that draws its file, placed at the mesh's file origin.
    """

    @classmethod
    def mesh_resource_of(cls, *, mesh: Mesh) -> str:
        """
        :return: A ``package://`` URI when the mesh file lies in a package's share
            directory, so the receiving machine resolves it in its own install;
            otherwise a ``file://`` URI.
        """
        package_uri = mesh.package_uri
        if package_uri is None:
            return "file://" + str(mesh.local_file)
        return package_uri

    @classmethod
    def convert(cls, *, data: Mesh) -> Marker:
        """
        :meth:`ShapeToRos2Converter.convert`, as a mesh resource marker at the mesh's
        file origin.

        A textured mesh is drawn with its embedded materials instead of its color.
        """
        marker = super().convert(data=data)
        marker.pose = PoseToRos2Converter.convert(data=data.file_origin.pose)
        marker.type = visualization_msgs.Marker.MESH_RESOURCE
        marker.mesh_resource = cls.mesh_resource_of(mesh=data)
        marker.scale.x = data.scale.x
        marker.scale.y = data.scale.y
        marker.scale.z = data.scale.z
        if data.is_textured:
            marker.mesh_use_embedded_materials = True
            marker.color = ColorRGBA(r=0.0, g=0.0, b=0.0, a=0.0)
        else:
            marker.mesh_use_embedded_materials = False
        return marker
