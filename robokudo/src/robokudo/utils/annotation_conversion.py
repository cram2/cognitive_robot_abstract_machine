"""
This module provides conversion methods from Annotations to other types, such as ROS
Message types.

It's mainly used to in the result generation to fill the query result from the available
annotations, hence it requires a target ObjectDesignator to act on.
"""

from __future__ import annotations

# %% Imports
import logging
from abc import ABC, abstractmethod

from builtin_interfaces.msg import Time
from geometry_msgs.msg import Vector3, PoseStamped
from typing_extensions import TYPE_CHECKING, TypeVar, Generic

from robokudo_msgs.msg import ShapeSize
from robokudo.utils.annotator_helper import transform_pose_from_camera_to_world
from robokudo.types.annotation import (
    PoseAnnotation,
    StampedPoseAnnotation,
    Classification,
    PositionAnnotation,
    SemanticColor,
    LocationAnnotation,
    Sphere,
    Cuboid,
    Cylinder,
    Shape,
    StampedPositionAnnotation,
)
from robokudo.types.cv import BoundingBox3D
from robokudo.types.core import Annotation

if TYPE_CHECKING:
    from robokudo_msgs.msg import ObjectDesignator
    from robokudo.common_analysis_structure import CommonAnalysisStructure

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=Annotation)
S = TypeVar("S", bound=Shape)


class Annotation2AnnotationConverter(ABC, Generic[T]):
    """
    An abstract converter class for converting annotations to other annotations.
    """

    @abstractmethod
    def can_convert(
        self, *, annotation: Annotation, target_annotation_type: type
    ) -> bool:
        """
        Checks whether the converter can convert the given annotation to the given
        target annotation type.

        :param annotation: The annotation to check for conversion.
        :param target_annotation_type: The target annotation type to convert
            `annotation` to.
        :returns: Whether the converter can convert `annotation` to
            `target_annotation_type`.
        """
        pass

    @abstractmethod
    def convert(
        self,
        *,
        annotation: T,
        common_analysis_structure: CommonAnalysisStructure | None = None,
    ) -> Annotation:
        """
        Converts the given annotation to the given target annotation type.

        Use `self.can_convert` to check whether the converter is able to convert the
        given annotation to the desired type.

        :param annotation: The annotation to convert.
        :param common_analysis_structure: The CAS to use for conversion.
        :returns: The converted annotation.
        """
        pass


class Annotation2ODConverter(ABC, Generic[T]):
    """
    An abstract converter class for converting annotations to object designators.
    """

    @abstractmethod
    def can_convert(self, *, annotation: Annotation) -> bool:
        """
        Checks whether the converter can convert the given annotation to an object
        designator.

        :param annotation: The annotation to check for conversion.
        :returns: Whether the converter can convert `annotation` to `ObjectDesignator`.
        """
        pass

    @abstractmethod
    def convert(
        self,
        *,
        annotation: T,
        common_analysis_structure: CommonAnalysisStructure,
        object_designator: ObjectDesignator,
    ) -> None:
        """
        Converts the data of the given annotation to data in the given object
        designator, modifying it in place.

        Use :meth:`can_convert` to check whether the converter can convert it.

        :param annotation: The annotation to convert.
        :param common_analysis_structure: The CAS to use for conversion.
        :param object_designator: The object designator to fill with the data of
            `annotation`
        """
        pass


########################################
# Annotation 2 Annotation Converters
########################################


class PoseAnnotationToStampedPoseAnnotationConverter(
    Annotation2AnnotationConverter[PoseAnnotation]
):
    """
    Extended `Annotation2AnnotationConverter` that converts a `PoseAnnotation` to a
    `StampedPoseAnnotation`.
    """

    def can_convert(
        self, *, annotation: Annotation, target_annotation_type: type
    ) -> bool:
        return (
            isinstance(annotation, PoseAnnotation)
            and target_annotation_type == StampedPoseAnnotation
        )

    def convert(
        self,
        *,
        annotation: PoseAnnotation,
        common_analysis_structure: CommonAnalysisStructure | None = None,
    ) -> StampedPoseAnnotation:
        spa = StampedPoseAnnotation()
        spa.source = annotation.source
        spa.translation = annotation.translation
        spa.rotation = annotation.rotation
        spa.source = annotation.source
        return spa


class PositionAnnotationToStampedPoseAnnotationConverter(
    Annotation2AnnotationConverter[PositionAnnotation]
):
    """
    Extended `Annotation2AnnotationConverter` that converts a `Positionnnotation` to a
    `StampedPoseAnnotation`.
    """

    def can_convert(
        self, *, annotation: Annotation, target_annotation_type: type
    ) -> bool:
        return (
            isinstance(annotation, PositionAnnotation)
            and target_annotation_type == StampedPoseAnnotation
        )

    def convert(
        self,
        *,
        annotation: PositionAnnotation,
        common_analysis_structure: CommonAnalysisStructure | None = None,
    ) -> StampedPoseAnnotation:
        spa = StampedPoseAnnotation()
        spa.source = annotation.source
        spa.translation = annotation.translation
        spa.rotation = [0, 0, 0, 1]
        return spa


########################################
# Annotation 2 ObjectDesignator Converters
########################################


class SemanticColor2ODConverter(Annotation2ODConverter[SemanticColor]):
    """
    Extended `Annotation2AnnotationConverter` that converts a `SemanticColor` annotation
    to `ObjectDesignator` data.
    """

    def can_convert(self, *, annotation: Annotation) -> bool:
        return isinstance(annotation, SemanticColor)

    def convert(
        self,
        *,
        annotation: SemanticColor,
        common_analysis_structure: CommonAnalysisStructure,
        object_designator: ObjectDesignator,
    ) -> None:
        object_designator.color.append(annotation.color)


class Classification2ODConverter(Annotation2ODConverter[Classification]):
    """
    Extended `Annotation2AnnotationConverter` that converts a `Classification`
    annotation to `ObjectDesignator` data.
    """

    def can_convert(self, *, annotation: Annotation) -> bool:
        return isinstance(annotation, Classification)

    def convert(
        self,
        *,
        annotation: Classification,
        common_analysis_structure: CommonAnalysisStructure,
        object_designator: ObjectDesignator,
    ) -> None:
        object_designator.type = annotation.classname


# class PoseBase2ODConverter(Annotation2ODConverter):
#    def transform_camera_pose_to_world_pose(self, annotation: Annotation, cas: CAS) -> PoseAnnotation:
#        return transform_pose_from_camera_to_world(cas, annotation)
#
#    def pose_stamped_from_pose_annotation(self, pose_annotation: PoseAnnotation) -> PoseStamped:
#        """
#        Convert a RoboKudo Pose Annotation to a ROS-style PoseStamped.
#        Be warned though, that we don't know anything about the header/frame, because the normal annotation
#        doesn't carry this information.
#
#        :param pose_annotation:
#        :return: geometry_msgs.msg.PoseStamped with only the position and rotation information from pose_annotation
#        """
#
#        ps = PoseStamped()
#        ps.pose.position.x = pose_annotation.translation[0]
#        ps.pose.position.y = pose_annotation.translation[1]
#        ps.pose.position.z = pose_annotation.translation[2]
#
#        ps.pose.orientation.x = pose_annotation.rotation[0]
#        ps.pose.orientation.y = pose_annotation.rotation[1]
#        ps.pose.orientation.z = pose_annotation.rotation[2]
#        ps.pose.orientation.w = pose_annotation.rotation[3]
#        return ps


class StampedPose2ODConverter(Annotation2ODConverter[StampedPoseAnnotation]):
    """
    Extended `Annotation2AnnotationConverter` that converts a `StampedPoseAnnotation` to
    `ObjectDesignator` data.
    """

    def can_convert(self, *, annotation: Annotation) -> bool:
        return isinstance(annotation, StampedPoseAnnotation)

    def convert(
        self,
        *,
        annotation: StampedPoseAnnotation,
        common_analysis_structure: CommonAnalysisStructure,
        object_designator: ObjectDesignator,
    ) -> None:
        ps = PoseStamped()
        ps.pose.position.x = annotation.translation[0]
        ps.pose.position.y = annotation.translation[1]
        ps.pose.position.z = annotation.translation[2]

        ps.pose.orientation.x = annotation.rotation[0]
        ps.pose.orientation.y = annotation.rotation[1]
        ps.pose.orientation.z = annotation.rotation[2]
        ps.pose.orientation.w = annotation.rotation[3]

        ps.header.frame_id = annotation.frame
        ps.header.stamp = annotation.timestamp

        object_designator.pose.append(ps)
        object_designator.pose_source.append(annotation.source)


class Pose2ODConverter(Annotation2ODConverter[PoseAnnotation]):
    """
    Extended `StampedPose2ODConverter` that converts a `PoseAnnotation` to
    `ObjectDesignator` data.
    """

    def __init__(self) -> None:
        self.pose_converter = PoseAnnotationToStampedPoseAnnotationConverter()
        self.stamped_pose_converter = StampedPose2ODConverter()

    def can_convert(self, *, annotation: Annotation) -> bool:
        return isinstance(annotation, PoseAnnotation)

    def convert(
        self,
        *,
        annotation: PoseAnnotation,
        common_analysis_structure: CommonAnalysisStructure,
        object_designator: ObjectDesignator,
    ) -> None:
        """
        Converts the data of the given annotation to data in the given object
        designator, which requires a valid camera to world transform in the given CAS.

        Use :meth:`can_convert` to check whether the converter can convert it.

        :param annotation: The annotation to convert.
        :param common_analysis_structure: The CAS to use for conversion.
        :param object_designator: The object designator to fill with the data of
            `annotation`
        """
        observation = common_analysis_structure.require_camera_observation()
        use_camera_coords = observation.world_T_camera is None
        if use_camera_coords:
            pose_annotation = annotation
        else:
            pose_annotation = transform_pose_from_camera_to_world(
                common_analysis_structure, annotation
            )

        # First, convert the PoseAnnotation to a StampedPose
        spa = self.pose_converter.convert(annotation=pose_annotation)
        # Fill the missing header information
        spa.timestamp = Time(
            sec=int(observation.timestamp_nanoseconds // 1_000_000_000),
            nanosec=int(observation.timestamp_nanoseconds % 1_000_000_000),
        )

        # For the frame, check if we should return camera or world coordinates based on the previous check
        if use_camera_coords:
            spa.frame = str(observation.camera.root.name)
        else:
            world_T_camera = observation.world_T_camera_or_raise()
            if world_T_camera.reference_frame is not None:
                spa.frame = str(world_T_camera.reference_frame.name)

        # Second, do the actual conversion and place info in ObjectDesignator
        self.stamped_pose_converter.convert(
            annotation=spa,
            common_analysis_structure=common_analysis_structure,
            object_designator=object_designator,
        )


class Position2ODConverter(Annotation2ODConverter[PositionAnnotation]):
    """
    Extended `Annotation2AnnotationConverter` that converts a `PositionAnnotation` to
    `ObjectDesignator` data.
    """

    def can_convert(self, *, annotation: Annotation) -> bool:
        return isinstance(annotation, PositionAnnotation)

    def convert(
        self,
        *,
        annotation: PositionAnnotation,
        common_analysis_structure: CommonAnalysisStructure,
        object_designator: ObjectDesignator,
    ) -> None:
        """
        Converts the data of the given annotation to data in the given object
        designator, which requires a valid camera to world transform in the given CAS.

        Use :meth:`can_convert` to check whether the converter can convert it.

        :param annotation: The annotation to convert.
        :param common_analysis_structure: The CAS to use for conversion.
        :param object_designator: The object designator to fill with the data of
            `annotation`
        """
        pos = PoseAnnotation()
        pos.source = annotation.source
        pos.translation.insert(0, annotation.translation[0])
        pos.translation.insert(1, annotation.translation[1])
        pos.translation.insert(2, annotation.translation[2])

        pos.rotation.insert(0, 0)
        pos.rotation.insert(1, 0)
        pos.rotation.insert(2, 0)
        pos.rotation.insert(3, 1)

        pose_map = transform_pose_from_camera_to_world(common_analysis_structure, pos)

        # Must be a PoseStamped due to type specification in ros message
        ps = PoseStamped()
        ps.pose.position.x = pose_map.translation[0]
        ps.pose.position.y = pose_map.translation[1]
        ps.pose.position.z = pose_map.translation[2]

        ps.pose.orientation.x = pose_map.rotation[0]
        ps.pose.orientation.y = pose_map.rotation[1]
        ps.pose.orientation.z = pose_map.rotation[2]
        ps.pose.orientation.w = pose_map.rotation[3]

        # We assume that the pose annotation is in CAMERA coordinates
        observation = common_analysis_structure.require_camera_observation()
        timestamp_nanoseconds = observation.timestamp_nanoseconds
        ps.header.stamp = Time(
            sec=int(timestamp_nanoseconds // 1_000_000_000),
            nanosec=int(timestamp_nanoseconds % 1_000_000_000),
        )
        world_T_camera = observation.world_T_camera_or_raise()
        if world_T_camera.reference_frame is not None:
            ps.header.frame_id = str(world_T_camera.reference_frame.name)
        object_designator.pose.append(ps)

        object_designator.pose_source.append(annotation.source)


class StampedPosition2ODConverter(Annotation2ODConverter[StampedPositionAnnotation]):
    """
    Extended `Annotation2AnnotationConverter` that converts a
    `StampedPositionAnnotation` to `ObjectDesignator` data.
    """

    def can_convert(self, *, annotation: Annotation) -> bool:
        return isinstance(annotation, StampedPositionAnnotation)

    def convert(
        self,
        *,
        annotation: StampedPositionAnnotation,
        common_analysis_structure: CommonAnalysisStructure,
        object_designator: ObjectDesignator,
    ) -> None:
        """
        Converts the data of the given annotation to data in the given object
        designator, which requires a valid camera to world transform in the given CAS.

        Use :meth:`can_convert` to check whether the converter can convert it.

        :param annotation: The annotation to convert.
        :param common_analysis_structure: The CAS to use for conversion.
        :param object_designator: The object designator to fill with the data of
            `annotation`
        """
        # Create pose from position
        pos = PoseAnnotation()
        pos.source = annotation.source
        pos.translation.insert(0, annotation.translation[0])
        pos.translation.insert(1, annotation.translation[1])
        pos.translation.insert(2, annotation.translation[2])

        pos.rotation.insert(0, 0)
        pos.rotation.insert(1, 0)
        pos.rotation.insert(2, 0)
        pos.rotation.insert(3, 1)

        pose_map = transform_pose_from_camera_to_world(common_analysis_structure, pos)

        # Must be a PoseStamped due to type specification in ros message
        ps = PoseStamped()
        ps.pose.position.x = pose_map.translation[0]
        ps.pose.position.y = pose_map.translation[1]
        ps.pose.position.z = pose_map.translation[2]

        ps.pose.orientation.x = pose_map.rotation[0]
        ps.pose.orientation.y = pose_map.rotation[1]
        ps.pose.orientation.z = pose_map.rotation[2]
        ps.pose.orientation.w = pose_map.rotation[3]

        # Keep stamp data
        ps.header.frame_id = annotation.frame
        ps.header.stamp = annotation.timestamp

        object_designator.pose.append(ps)
        object_designator.pose_source.append(annotation.source)


class BoundingBox3DForShapeSizeConverter(Annotation2ODConverter[BoundingBox3D]):
    """
    Extended `Annotation2AnnotationConverter` that converts a
    `robokudo.types.cv.BoundingBox3D` to `ObjectDesignator` data.
    """

    def can_convert(self, *, annotation: Annotation) -> bool:
        return isinstance(annotation, BoundingBox3D)

    def convert(
        self,
        *,
        annotation: BoundingBox3D,
        common_analysis_structure: CommonAnalysisStructure,
        object_designator: ObjectDesignator,
    ) -> None:
        # TODO A (new!) Annotator should infer semantic size.
        #  Find a good decision criteria for size. This should be a semantic label! (small, large etc.)
        object_designator.size = ""
        vector = Vector3()
        vector.x = float(annotation.x_length)
        vector.y = float(annotation.y_length)
        vector.z = float(annotation.z_length)
        size = ShapeSize()
        size.dimensions = vector
        size.radius = float(0.0)
        object_designator.shape_size.append(size)


class Shape2ODConverter(Annotation2ODConverter[Shape]):
    """
    Extended `Annotation2AnnotationConverter` that converts a `Shape` annotation to
    `ObjectDesignator` data.
    """

    def can_convert(self, *, annotation: Annotation) -> bool:
        return isinstance(annotation, Shape)

    def convert(
        self,
        *,
        annotation: Shape,
        common_analysis_structure: CommonAnalysisStructure,
        object_designator: ObjectDesignator,
    ) -> None:
        object_designator.shape.append(annotation.shape_name)


class Cuboid2ODConverter(Annotation2ODConverter[Cuboid]):
    """
    Extended `Shape2ODConverter` that converts a `Cuboid` annotation to
    `ObjectDesignator` data.
    """

    def __init__(self) -> None:
        self.shape_converter = Shape2ODConverter()

    def can_convert(self, *, annotation: Annotation) -> bool:
        return isinstance(annotation, Cuboid)

    def convert(
        self,
        *,
        annotation: Cuboid,
        common_analysis_structure: CommonAnalysisStructure,
        object_designator: ObjectDesignator,
    ) -> None:
        self.shape_converter.convert(
            annotation=annotation,
            common_analysis_structure=common_analysis_structure,
            object_designator=object_designator,
        )


class Cylinder2ODConverter(Annotation2ODConverter[Cylinder]):
    """
    Extended `Shape2ODConverter` that converts a `Cylinder` annotation to
    `ObjectDesignator` data.
    """

    def __init__(self) -> None:
        self.shape_converter = Shape2ODConverter()

    def can_convert(self, *, annotation: Annotation) -> bool:
        return isinstance(annotation, Cylinder)

    def convert(
        self,
        *,
        annotation: Cylinder,
        common_analysis_structure: CommonAnalysisStructure,
        object_designator: ObjectDesignator,
    ) -> None:
        self.shape_converter.convert(
            annotation=annotation,
            common_analysis_structure=common_analysis_structure,
            object_designator=object_designator,
        )


class Sphere2ODConverter(Annotation2ODConverter[Sphere]):
    """
    Extended `Shape2ODConverter` that converts a `Sphere` annotation to
    `ObjectDesignator` data.
    """

    def __init__(self) -> None:
        self.shape_converter = Shape2ODConverter()

    def can_convert(self, *, annotation: Annotation) -> bool:
        return isinstance(annotation, Sphere)

    def convert(
        self,
        *,
        annotation: Sphere,
        common_analysis_structure: CommonAnalysisStructure,
        object_designator: ObjectDesignator,
    ) -> None:
        size = ShapeSize(radius=annotation.geometry.radius)

        logger.info(
            "The center point of the Sphere annotation is currently not converted to the object designator."
        )

        object_designator.shape_size.append(size)
        self.shape_converter.convert(
            annotation=annotation,
            common_analysis_structure=common_analysis_structure,
            object_designator=object_designator,
        )


class Location2ODConverter(Annotation2ODConverter[LocationAnnotation]):
    """
    Extended `Shape2ODConverter` that converts a `LocationAnnotation` to
    `ObjectDesignator` data.
    """

    def can_convert(self, *, annotation: Annotation) -> bool:
        return isinstance(annotation, LocationAnnotation)

    def convert(
        self,
        *,
        annotation: LocationAnnotation,
        common_analysis_structure: CommonAnalysisStructure,
        object_designator: ObjectDesignator,
    ) -> None:
        if annotation.region is not None:
            object_designator.location = str(annotation.region.name)
            return
        object_designator.location = annotation.name
