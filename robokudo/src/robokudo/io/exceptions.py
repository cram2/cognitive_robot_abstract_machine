"""
Errors raised by RoboKudo camera interfaces.
"""

from __future__ import annotations

# %% Imports
from dataclasses import dataclass, field

from semantic_digital_twin.datastructures.camera_model import CameraDistortionModel

from robokudo.datastructures.ros_image_encoding import ROSImageEncoding
from robokudo.exceptions import InvalidCameraObservation, RoboKudoError
from robokudo.types.image import ImageRotation

# %% Video capture


@dataclass(kw_only=True)
class VideoCaptureOpenError(RoboKudoError, OSError):
    """
    The configured capture backend could not open the video source.
    """

    device: int | str
    """
    Camera index or video source requested from OpenCV.
    """

    def error_message(self) -> str:
        return f"Could not open video stream/file:<{self.device}>."

    def suggest_correction(self) -> str:
        return "Check the device or file and the selected OpenCV capture backend."


# %% Compressed depth


@dataclass(kw_only=True)
class UnsupportedDepthCompression(RoboKudoError, ValueError):
    """
    A depth message declares a transport other than compressed depth.
    """

    compression: str
    """
    Transport description supplied by the message.
    """

    def error_message(self) -> str:
        return f"Unsupported depth compression: {self.compression!r}."

    def suggest_correction(self) -> str:
        return "Subscribe to a compressedDepth image topic."


@dataclass(kw_only=True)
class CompressedDepthDecodingFailed(RoboKudoError, ValueError):
    """
    A compressed-depth image payload cannot be decoded.
    """

    def error_message(self) -> str:
        return "Could not decode the compressed depth image."

    def suggest_correction(self) -> str:
        return (
            "Provide a valid compressedDepth header followed by an encoded depth image."
        )


@dataclass(kw_only=True)
class UnsupportedDepthEncoding(RoboKudoError, ValueError):
    """
    A compressed depth message declares an unsupported sample representation.
    """

    encoding: str
    """
    Depth representation declared by the message.
    """

    def error_message(self) -> str:
        return f"Unsupported compressed depth encoding: {self.encoding!r}."

    def suggest_correction(self) -> str:
        return (
            f"Use {ROSImageEncoding.UINT16_SINGLE_CHANNEL} or "
            f"{ROSImageEncoding.FLOAT32_SINGLE_CHANNEL} depth."
        )


# %% Stereo configuration
@dataclass(kw_only=True)
class InvalidStereoCameraConfiguration(RoboKudoError, ValueError):
    """
    Base for stereo settings that contradict the camera input contract.
    """


# %% Image rotation
@dataclass(kw_only=True)
class UnsupportedImageRotation(RoboKudoError, ValueError):
    """
    A requested image rotation is outside the supported orientations.
    """

    rotation: str | None
    """
    Unsupported rotation supplied to the camera interface.
    """

    def error_message(self) -> str:
        """
        Identify the unsupported rotation.
        """
        return f"Unsupported image rotation: {self.rotation!r}."

    def suggest_correction(self) -> str:
        """
        List the supported rotation choices.
        """
        choices = ", ".join(rotation.value for rotation in ImageRotation)
        return f"Use one of the supported image rotations: {choices}."


# %% Camera distortion metadata
@dataclass(kw_only=True)
class CameraDistortionModelMissing(InvalidCameraObservation):
    """
    Nonzero distortion coefficients have no declared distortion model.
    """

    reason: str = field(init=False)
    """
    Description of the missing model and its coefficients.
    """

    coefficients: tuple[float, ...]
    """
    Distortion coefficients supplied without a model.
    """

    def __post_init__(self) -> None:
        """
        Describe the coefficients that require a distortion model.
        """
        self.reason = f"nonzero distortion coefficients {self.coefficients!r} have no distortion model"

    def suggest_correction(self) -> str:
        """
        Identify the missing calibration metadata.
        """
        return "Declare the distortion model matching the supplied camera coefficients."


@dataclass(kw_only=True)
class UnsupportedCameraDistortionModel(InvalidCameraObservation):
    """
    Camera calibration declares a distortion model the adapter cannot interpret.
    """

    reason: str = field(init=False)
    """
    Description of the unsupported model.
    """

    distortion_model: str
    """
    Unrecognized distortion model supplied by the camera.
    """

    def __post_init__(self) -> None:
        """
        Describe the unrecognized calibration model.
        """
        self.reason = f"unsupported camera distortion model: {self.distortion_model!r}"

    def suggest_correction(self) -> str:
        """
        List the models supported at the camera-info boundary.
        """
        choices = ", ".join(
            model.value
            for model in CameraDistortionModel
            if model is not CameraDistortionModel.NONE
        )
        return f"Supply calibration using one of the supported distortion models: {choices}."


# %% Camera frames


@dataclass(kw_only=True)
class CameraFrameIsReferenceFrame(InvalidCameraObservation):
    """
    A camera pose is measured against the frame of the camera itself.
    """

    reason: str = field(init=False)
    """
    Description of the frame measured against itself.
    """

    frame: str
    """
    The name of the camera frame and of the frame its pose is measured against.
    """

    def __post_init__(self) -> None:
        """
        Name the camera frame the pose is measured against.
        """
        self.reason = (
            f"the camera pose is measured against its own frame '{self.frame}'"
        )

    def suggest_correction(self) -> str:
        """
        Point to the frames of the world to measure the camera pose against.
        """
        return "Measure the camera pose against a frame of the world, such as its root."


@dataclass(kw_only=True)
class FrameNamesSeveralBodies(InvalidCameraObservation):
    """
    A frame of a camera pose names more than one body of the world.
    """

    reason: str = field(init=False)
    """
    Description of the ambiguous frame.
    """

    frame: str
    """
    The name of the frame.
    """

    body_names: tuple[str, ...]
    """
    The names of the bodies the frame names.
    """

    def __post_init__(self) -> None:
        """
        Name the ambiguous frame and the bodies it names.
        """
        self.reason = f"the frame '{self.frame}' names the bodies {self.body_names}"

    def suggest_correction(self) -> str:
        """
        Ask for unique or full body names.
        """
        return "Give the bodies of the world unique names, or use their full names."


# %% Semantic robot selection


@dataclass(kw_only=True)
class RobotAnnotationMissing(RoboKudoError):
    """
    Raised when no semantic robot matches the runtime-world selection.
    """

    robot_name: str | None = None
    """
    Requested robot name, or ``None`` when no name was configured.
    """

    def error_message(self) -> str:
        """
        Describe the missing robot selection.
        """
        if self.robot_name is None:
            return (
                "The runtime Semantic Digital Twin world contains no robot annotation."
            )
        return f"No robot annotation named '{self.robot_name}' exists in the runtime world."

    def suggest_correction(self) -> str:
        """
        Describe how to make a runtime robot selectable.
        """
        return "synchronize a robot into the runtime world or select an existing robot."


@dataclass(kw_only=True)
class RobotAnnotationAmbiguous(RoboKudoError):
    """
    Raised when runtime-world robot selection has multiple valid results.
    """

    robot_names: tuple[str, ...]
    """
    Names of robot annotations that satisfy the selection.
    """

    def error_message(self) -> str:
        """
        Describe the ambiguous robot selection.
        """
        return f"Robot selection is ambiguous between {self.robot_names}."

    def suggest_correction(self) -> str:
        """
        Describe how to select one runtime robot.
        """
        return "configure the name of the robot whose default camera should be used."


# %% Semantic camera selection


@dataclass(kw_only=True)
class CameraAnnotationMissing(RoboKudoError):
    """
    Raised when no semantic camera matches the configured selection.
    """

    camera_name: str | None = None
    """
    Requested camera name, or ``None`` when no name was configured.
    """

    def error_message(self) -> str:
        if self.camera_name is None:
            return "The Semantic Digital Twin world contains no camera annotation."
        return f"No camera annotation named '{self.camera_name}' exists in the world."

    def suggest_correction(self) -> str:
        return "add a Camera annotation to the world or select an existing camera."


@dataclass(kw_only=True)
class CameraAnnotationAmbiguous(RoboKudoError):
    """
    Raised when camera selection has more than one valid result.
    """

    camera_names: tuple[str, ...]
    """
    Names of camera annotations that satisfy the selection.
    """

    def error_message(self) -> str:
        return f"Camera selection is ambiguous between {self.camera_names}."

    def suggest_correction(self) -> str:
        return "configure the name of the camera that should provide perception data."


@dataclass(kw_only=True)
class CameraPoseOverrideUnavailable(RoboKudoError):
    """
    Raised when the selected camera attachment cannot accept a pose override.
    """

    camera_name: str
    """
    Name of the semantic camera whose pose cannot be changed.
    """

    connection_type: str | None
    """
    Camera-root connection type, or ``None`` when the camera is the world root.
    """

    def error_message(self) -> str:
        """
        Describe why the configured pose cannot be applied.
        """
        if self.connection_type is None:
            return f"Camera '{self.camera_name}' has no parent connection."
        return (
            f"Camera '{self.camera_name}' is attached through immutable connection "
            f"type '{self.connection_type}'."
        )

    def suggest_correction(self) -> str:
        """
        Describe the attachment required for configurable camera placement.
        """
        return "attach the camera root through a Connection6DoF or omit camera_pose."


# %% Recorded storage
@dataclass(kw_only=True)
class RecordedViewMissing(RoboKudoError):
    """
    A recorded CAS references a view absent from storage.
    """

    view_name: str
    """
    Name of the missing CAS view.
    """

    view_id: object
    """
    Identifier referenced by the recorded CAS.
    """

    def error_message(self) -> str:
        return f"Could not find view {self.view_name!r} with id={self.view_id}."

    def suggest_correction(self) -> str:
        return "Restore the referenced view or select a complete recording."


@dataclass(kw_only=True)
class ReplayWorldShared(RoboKudoError, RuntimeError):
    """
    A recording is replayed into a world other processes share.
    """

    def error_message(self) -> str:
        return (
            "A recording can only be replayed into a world of RoboKudo's own, but "
            "RoboKudo joined a world another process shares."
        )

    def suggest_correction(self) -> str:
        return "Stop the process serving the shared world before replaying a recording."


@dataclass(kw_only=True)
class CASViewCodecMissing(RoboKudoError, TypeError):
    """
    A CAS view has no registered codec.
    """

    view_name: str
    """
    Name of the view to encode.
    """

    value_type: type
    """
    Type of the view value.
    """

    def error_message(self) -> str:
        return f"No codec registered for view {self.view_name!r} with type {self.value_type}."

    def suggest_correction(self) -> str:
        return "Register a codec for this view type."


@dataclass(kw_only=True)
class UnknownViewSerializer(RoboKudoError, ValueError):
    """
    A recorded serializer identifier has no registered decoder.
    """

    serializer_id: str
    """
    Recorded serializer identifier.
    """

    def error_message(self) -> str:
        return f"Unknown CAS view serializer {self.serializer_id!r}."

    def suggest_correction(self) -> str:
        return "Register the recorded serializer before playback."


@dataclass(kw_only=True)
class ViewStorageFailed(RoboKudoError, RuntimeError):
    """
    Storage did not acknowledge a CAS view write.
    """

    view_name: str
    """
    Name of the view being stored.
    """

    def error_message(self) -> str:
        return f"Storage did not acknowledge view {self.view_name!r}."

    def suggest_correction(self) -> str:
        return "Check the storage connection and write acknowledgement settings."


@dataclass(kw_only=True)
class RecordedViewNameMismatch(RoboKudoError, RuntimeError):
    """
    A stored view has a different name than its reference.
    """

    expected_name: str
    """
    View name referenced by the CAS.
    """

    recorded_name: str
    """
    Name decoded from the stored view.
    """

    def error_message(self) -> str:
        return f"Decoded view {self.recorded_name!r} does not match {self.expected_name!r}."

    def suggest_correction(self) -> str:
        return "Select a recording with consistent CAS view references."


@dataclass(kw_only=True)
class InvalidFileSequence(RoboKudoError, ValueError):
    """
    File playback keys do not match its data.
    """

    sequence_length: int
    """
    Number of requested playback entries.
    """

    data_length: int
    """
    Number of available data entries.
    """

    def error_message(self) -> str:
        return (
            f"Playback has {self.sequence_length} keys for {self.data_length} entries."
        )

    def suggest_correction(self) -> str:
        return "Supply one playback key for each data entry."


@dataclass(kw_only=True)
class InvalidFileSource(RoboKudoError, ValueError):
    """
    The configured file source cannot be read.
    """

    reason: str
    """
    Problem with the configured source.
    """

    def error_message(self) -> str:
        return self.reason

    def suggest_correction(self) -> str:
        return "Configure an existing readable directory containing valid image files."
