"""
RoboKudo-specific exception types.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from enum import StrEnum
from typing_extensions import Any

from krrood.exceptions import DataclassException


@dataclass(kw_only=True)
class RoboKudoError(DataclassException, ABC):
    """
    Base class for RoboKudo-specific errors.
    """


@dataclass(kw_only=True)
class ColorToDepthRatioMissing(RoboKudoError, RuntimeError):
    """
    Raised when an operation needs the color-to-depth ratio, but the common analysis
    structure holds none.
    """

    operation: str = "continue"
    """
    The operation that needs the color-to-depth ratio.
    """

    def error_message(self) -> str:
        return (
            "The color-to-depth ratio is missing from the common analysis structure. "
            f"Can't {self.operation}."
        )

    def suggest_correction(self) -> str:
        return (
            "make sure the camera driver or reader stores the color-to-depth ratio in "
            "the common analysis structure before this operation."
        )


@dataclass(kw_only=True)
class UnknownMode(RoboKudoError, ValueError):
    """
    Raised when a configured mode value is not supported.
    """

    mode: Any
    context: str = "RoboKudo component"

    def error_message(self) -> str:
        return f"{self.context} received an unknown mode: {self.mode!r}."

    def suggest_correction(self) -> str:
        return "use one of the modes supported by this component."


# %% ROS frame identifiers


@dataclass(kw_only=True)
class InvalidROSFrameId(RoboKudoError, ValueError):
    """
    Raised when a ROS frame identifier is empty after normalization.
    """

    frame_id: str
    """
    Supplied ROS frame identifier.
    """

    def error_message(self) -> str:
        return f"Invalid ROS frame identifier: {self.frame_id!r}."

    def suggest_correction(self) -> str:
        return "provide a nonempty ROS frame identifier containing more than leading slashes."


# %% Camera observations


@dataclass(kw_only=True)
class InvalidCameraObservation(RoboKudoError, TypeError):
    """
    Raised when camera metadata contains incompatible values.
    """

    reason: str
    """
    Reason the persisted observation is invalid.
    """

    def error_message(self) -> str:
        return f"Invalid camera observation: {self.reason}."

    def suggest_correction(self) -> str:
        return "use compatible camera, pose-frame, and projection-model data."


@dataclass(kw_only=True)
class CameraObservationMissing(RoboKudoError):
    """
    Raised when processing requires camera metadata for the current frame.
    """

    def error_message(self) -> str:
        """
        Describe the missing frame metadata.
        """
        return "The common analysis structure contains no camera observation."

    def suggest_correction(self) -> str:
        """
        Describe how to provide frame metadata.
        """
        return "run a camera interface before camera-dependent annotators."


@dataclass(kw_only=True)
class CameraPoseMissing(RoboKudoError):
    """
    Raised when camera metadata has no sampled world pose.
    """

    def error_message(self) -> str:
        """
        Describe the missing sampled pose.
        """
        return "The camera observation contains no camera pose in the world frame."

    def suggest_correction(self) -> str:
        """
        Describe how to provide the sampled pose.
        """
        return "configure camera TF or a static camera transform."


@dataclass(kw_only=True)
class CameraDataMissing(RoboKudoError):
    """
    Raised when a camera callback requires a message that was not provided.
    """

    data_name: str
    context: str

    def error_message(self) -> str:
        return f"{self.data_name} is required for {self.context}, but was not provided."

    def suggest_correction(self) -> str:
        return "check the camera subscriptions and synchronization setup."


@dataclass(kw_only=True)
class CVBridgeImageConversionError(RoboKudoError, ValueError):
    """
    Raised when image conversion through the cv_bridge workaround fails.
    """

    source_encoding: str
    """
    Source ROS image encoding.
    """

    target_encoding: str
    """
    Requested target image encoding.
    """

    reason: str
    """
    Reason why the image conversion cannot be performed.
    """

    def error_message(self) -> str:
        return (
            f"Cannot convert ROS image encoding '{self.source_encoding}' to "
            f"'{self.target_encoding}': {self.reason}."
        )

    def suggest_correction(self) -> str:
        return "request a compatible target encoding or provide an image with matching channels."


@dataclass(kw_only=True)
class CVBridgeImageShapeError(RoboKudoError, ValueError):
    """
    Raised when an image array shape cannot represent a ROS image.
    """

    shape: tuple[int, ...]
    """
    Image array shape.
    """

    dimensions: int
    """
    Number of image array dimensions.
    """

    def error_message(self) -> str:
        return (
            f"Expected 2D or 3D image array, got shape {self.shape} "
            f"with ndim={self.dimensions}."
        )

    def suggest_correction(self) -> str:
        return "provide a single-channel or multi-channel image array."


@dataclass(kw_only=True)
class CVBridgeROSImageShapeError(RoboKudoError, ValueError):
    """
    Raised when a ROS image message has invalid dimensions.
    """

    height: int
    """
    ROS image height.
    """

    width: int
    """
    ROS image width.
    """

    def error_message(self) -> str:
        return f"Invalid ROS image shape height={self.height}, width={self.width}."

    def suggest_correction(self) -> str:
        return "provide a ROS image with positive height and width."


@dataclass(kw_only=True)
class CVBridgeROSImageStepError(RoboKudoError, ValueError):
    """
    Raised when a ROS image row step cannot contain one pixel row.
    """

    row_bytes: int
    """
    Configured ROS image row size in bytes.
    """

    pixel_row_bytes: int
    """
    Minimum row size required by width, channels, and dtype.
    """

    def error_message(self) -> str:
        return (
            f"ROS image step ({self.row_bytes}) is smaller than pixel row bytes "
            f"({self.pixel_row_bytes})."
        )

    def suggest_correction(self) -> str:
        return "provide a ROS image step that can contain one full pixel row."


@dataclass(kw_only=True)
class CVBridgeROSImagePayloadError(RoboKudoError, ValueError):
    """
    Raised when a ROS image payload is too small for its metadata.
    """

    actual_bytes: int
    """
    Number of bytes available in the ROS image payload.
    """

    required_bytes: int
    """
    Minimum number of bytes required by height and row step.
    """

    def error_message(self) -> str:
        return (
            f"ROS image payload too small: got {self.actual_bytes} bytes, "
            f"expected at least {self.required_bytes}."
        )

    def suggest_correction(self) -> str:
        return "provide image data that matches the ROS image height and step."


@dataclass(kw_only=True)
class CVBridgeUnsupportedImageData(RoboKudoError, ValueError):
    """
    Raised when image data cannot be mapped to a ROS image encoding.
    """

    dtype: str
    """
    Image array data type.
    """

    channel_count: int
    """
    Number of image channels.
    """

    def error_message(self) -> str:
        return (
            f"Unsupported dtype for ROS image conversion: dtype={self.dtype}, "
            f"channels={self.channel_count}."
        )

    def suggest_correction(self) -> str:
        return (
            "provide an image dtype and channel count supported by ROS image encodings."
        )


@dataclass(kw_only=True)
class CVBridgeUnsupportedEncoding(RoboKudoError, ValueError):
    """
    Raised when the cv_bridge workaround receives an unknown encoding.
    """

    encoding: str
    """
    Unsupported ROS image encoding.
    """

    def error_message(self) -> str:
        return f"Unsupported ROS image encoding '{self.encoding}'."

    def suggest_correction(self) -> str:
        return "use one of the ROS image encodings supported by CVBridgeWorkaround."


@dataclass(kw_only=True)
class CVBridgeUnsupportedTargetEncoding(RoboKudoError, ValueError):
    """
    Raised when the cv_bridge workaround cannot produce an encoding.
    """

    target_encoding: str
    """
    Requested target image encoding.
    """

    def error_message(self) -> str:
        return f"Unsupported desired encoding '{self.target_encoding}'."

    def suggest_correction(self) -> str:
        return "request passthrough, bgr8, 32FC1, or add support for the desired conversion."


@dataclass(kw_only=True)
class AnalysisPreconditionError(RoboKudoError, ABC):
    """
    Base class for unmet analysis preconditions.
    """


@dataclass(kw_only=True)
class CommonAnalysisStructureCheckConfigurationError(
    AnalysisPreconditionError, ValueError
):
    """
    Raised when a common analysis structure check annotator is not configured correctly.
    """

    component_name: str

    def error_message(self) -> str:
        return (
            f"{self.component_name} needs a check function to work properly, "
            "but no function was provided."
        )

    def suggest_correction(self) -> str:
        return "pass a callable via the 'func' parameter."


@dataclass(kw_only=True)
class CommonAnalysisStructureCheckFailed(AnalysisPreconditionError):
    """
    Raised when a configured common analysis structure check condition fails.
    """

    reason: str

    def error_message(self) -> str:
        return f"Common analysis structure check failed: {self.reason}"

    def suggest_correction(self) -> str:
        return (
            "inspect the common analysis structure contents and the condition "
            "configured for this check."
        )


class PointCloudThresholdRelation(StrEnum):
    """
    Relative position of a point cloud size to a configured threshold.
    """

    BELOW = "below"
    ABOVE = "above"


@dataclass(kw_only=True)
class PointCloudThresholdError(AnalysisPreconditionError):
    """
    Raised when point cloud size violates a configured threshold.
    """

    point_count: int
    threshold: int
    relation: PointCloudThresholdRelation

    def error_message(self) -> str:
        return (
            f"Scene point cloud size ({self.point_count}) is {self.relation.value} "
            f"the configured threshold ({self.threshold})."
        )

    def suggest_correction(self) -> str:
        return (
            "adjust the threshold or verify that the expected point cloud was written "
            "to the common analysis structure."
        )


@dataclass(kw_only=True)
class PlaneModelMissing(AnalysisPreconditionError):
    """
    Raised when an algorithm requires a plane model in the common analysis structure.
    """

    context: str

    def error_message(self) -> str:
        return (
            f"{self.context} requires a plane model in the common analysis structure, "
            "but none was found."
        )

    def suggest_correction(self) -> str:
        return (
            "run a plane annotator before this algorithm or provide a plane annotation."
        )


@dataclass(kw_only=True)
class PointCloudCameraModelMissing(AnalysisPreconditionError):
    """
    Raised when the common analysis structure lacks the projection model for its point
    cloud.
    """

    def error_message(self) -> str:
        return "The common analysis structure contains no point cloud camera model."

    def suggest_correction(self) -> str:
        return "provide the camera model used to create the point cloud."


@dataclass(kw_only=True)
class PointCloudTooSmallForClustering(AnalysisPreconditionError):
    """
    Raised when too few points are available for point-cloud clustering.
    """

    point_count: int
    minimum_point_count: int
    context: str = "point cloud clustering"

    def error_message(self) -> str:
        return (
            f"{self.context} requires at least {self.minimum_point_count} points, "
            f"but only {self.point_count} points are available."
        )

    def suggest_correction(self) -> str:
        return "adjust the clustering setup or provide a denser segmented point cloud."


@dataclass(kw_only=True)
class EmptyPointCloud(AnalysisPreconditionError):
    """
    Raised when an algorithm requires a non-empty point cloud.
    """

    context: str

    def error_message(self) -> str:
        return f"{self.context} requires a non-empty point cloud."

    def suggest_correction(self) -> str:
        return (
            "verify that the upstream point cloud producer wrote points to the common "
            "analysis structure."
        )


@dataclass(kw_only=True)
class ImageContourMissing(AnalysisPreconditionError):
    """
    Raised when an algorithm requires an image contour but none was found.
    """

    context: str

    def error_message(self) -> str:
        return (
            f"{self.context} requires at least one image contour, but none was found."
        )

    def suggest_correction(self) -> str:
        return "check the image input and contour extraction thresholds."


@dataclass(kw_only=True)
class RoboKudoAlreadyRunningError(RoboKudoError, RuntimeError):
    """
    Raised when a RoboKudo starts in a process another RoboKudo already runs in.

    Both would share the one blackboard of the process, so each would read the
    perception world of the other.
    """

    def error_message(self) -> str:
        return "Another RoboKudo is already running in this process."

    def suggest_correction(self) -> str:
        return "close the running RoboKudo first, or run the second one in its own process."


@dataclass(kw_only=True)
class EngineRootIsNotAPipelineError(RoboKudoError, TypeError):
    """
    Raised when RoboKudo starts an analysis engine whose tree is not rooted at a
    pipeline.
    """

    analysis_engine_name: str
    """
    The name of the analysis engine.
    """

    root_type: type
    """
    The type of the root of the tree the analysis engine builds.
    """

    def error_message(self) -> str:
        return (
            f"The analysis engine '{self.analysis_engine_name}' builds a tree rooted at "
            f"a {self.root_type.__name__}, so RoboKudo has no pipeline whose passes it "
            f"could put into the world."
        )

    def suggest_correction(self) -> str:
        return "make a Pipeline the root of the tree the analysis engine builds."


@dataclass(kw_only=True)
class UnknownWorldFrameError(RoboKudoError, LookupError):
    """
    Raised when a camera pose is measured against a frame a world with bodies does not
    hold.
    """

    world_frame: str
    """
    The name of the frame the camera pose was measured against.
    """

    def error_message(self) -> str:
        return (
            f"The camera pose was measured against the frame '{self.world_frame}', "
            f"which the perception world does not hold. Perception adds a world frame "
            f"only to an empty world, since it cannot tell where the frame belongs."
        )

    def suggest_correction(self) -> str:
        return (
            "measure the camera pose against a frame of the perception world, such as "
            "its root, or make the camera frame a body of that world."
        )


@dataclass(kw_only=True)
class WorldDescriptorError(RoboKudoError, ABC):
    """
    Base class for world descriptor related errors.
    """


@dataclass(kw_only=True)
class WorldDescriptorLoadError(WorldDescriptorError, RuntimeError):
    """
    Raised when loading a world descriptor fails.
    """

    ros_package: str
    module_name: str

    def error_message(self) -> str:
        return (
            f"Failed to load world descriptor '{self.ros_package}.{self.module_name}'."
        )

    def suggest_correction(self) -> str:
        return (
            "check that the ROS package exists and that the descriptor module can be "
            "loaded by RoboKudo's ModuleLoader."
        )


@dataclass(kw_only=True)
class WorldDescriptorBootstrapError(WorldDescriptorError, RuntimeError):
    """
    Raised when merging or removing world descriptor content fails.
    """

    operation: str

    def error_message(self) -> str:
        return f"Failed to {self.operation}."

    def suggest_correction(self) -> str:
        return (
            "inspect the original chained exception for the underlying world model "
            "operation that failed."
        )


# %% Analysis data contracts


@dataclass(kw_only=True)
class ObjectGeometryMissing(WorldDescriptorError, ValueError):
    """
    A world object declares no supported geometry.
    """

    object_name: str
    """
    Name of the object without geometry.
    """

    def error_message(self) -> str:
        return f"Object {self.object_name!r} requires mesh, box or cylinder dimensions."

    def suggest_correction(self) -> str:
        return "Configure a mesh path, box dimensions or cylinder dimensions."


@dataclass(kw_only=True)
class RegionParentMissing(WorldDescriptorError, ValueError):
    """
    A world region references a missing parent body.
    """

    region_name: str
    """
    Name of the region being attached.
    """

    parent_name: str
    """
    Requested parent body name.
    """

    def error_message(self) -> str:
        return f"Region {self.region_name!r} references missing parent {self.parent_name!r}."

    def suggest_correction(self) -> str:
        return "Add the parent body or select an existing parent name."


# %% Bounding box projection
@dataclass(kw_only=True)
class BoundingBoxDepthMissing(RoboKudoError, ValueError):
    """
    A bounding box has a corner on the camera plane.
    """

    def error_message(self) -> str:
        return "A bounding box corner has zero optical depth and cannot be projected."

    def suggest_correction(self) -> str:
        return "Provide a bounding box whose corners have nonzero optical depth."


@dataclass(kw_only=True)
class DetectionModelNotConfigured(RoboKudoError, ValueError):
    """
    Raised when an annotator is given no model to load.
    """

    annotator_name: str
    """
    Name of the annotator that has no model configured.
    """

    def error_message(self) -> str:
        return (
            f"{self.annotator_name} has neither a pretrained model nor weights inside "
            f"a ROS package configured."
        )

    def suggest_correction(self) -> str:
        return (
            "set 'pretrained_model', or set both 'ros_package_name' and "
            "'weights_path' in the annotator's parameters."
        )


@dataclass(kw_only=True)
class ParentPipelineMissing(RoboKudoError, RuntimeError):
    """
    Raised when a behaviour that operates on its pipeline is not part of one.
    """

    behaviour_name: str
    """
    Name of the behaviour without a parent pipeline.
    """

    def error_message(self) -> str:
        return f"{self.behaviour_name} is not part of a Pipeline."

    def suggest_correction(self) -> str:
        return "add the behaviour as a descendant of a Pipeline."
