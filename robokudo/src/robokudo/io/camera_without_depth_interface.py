"""
OpenCV camera interface for RGB-only devices in RoboKudo.

This module provides an interface for OpenCV-compatible cameras and video sources
that only provide RGB data without depth information. It supports:

* Live camera streams
* Video file playback
* Single image loading
* Contrast/brightness normalization
* Configurable looping behavior

The module is used for:

* USB webcams
* IP cameras
* Video file playback
* Image sequence processing
"""

from __future__ import annotations

# %% Imports
import logging
import time

from typing_extensions import TYPE_CHECKING, Any

from robokudo.io.camera_interface import CameraInterface
from robokudo.common_analysis_structure import CommonAnalysisStructureViews
from robokudo.annotator_parameters import AnnotatorPredefinedParameters
from robokudo.exceptions import CameraDataMissing, InvalidCameraObservation
from semantic_digital_twin.datastructures.camera_model import CameraModality
from robokudo.io.camera_model_adapters import RosCameraModelAdapter

import cv2

if TYPE_CHECKING:
    from semantic_digital_twin.world import World

    from robokudo.common_analysis_structure import CommonAnalysisStructure
    import numpy.typing as npt

logger = logging.getLogger(__name__)


TYPE_VIDEO: int = 0
TYPE_CAMERA: int = 1
TYPE_IMAGE: int = 2


class OpenCVCameraWithoutDepthInterface(CameraInterface):
    """
    An openCV camera without depth information.

    An OpenCV-based interface for RGB-only cameras and video sources.

    This class handles various types of RGB input sources through OpenCV:
    * Live camera feeds (USB webcams, IP cameras)
    * Video file playback
    * Single image or image sequence loading

    Supports features like:
    * Automatic input type detection
    * Configurable frame looping
    * Image normalization
    * Static camera calibration
    """

    def __init__(self, camera_config: Any) -> None:
        """
        Initialize the OpenCV camera interface.

        Opens the video capture device and configures stream parameters based on the
        input type (camera/video/image).

        :raises IOError: If video stream/file cannot be opened
        """
        super().__init__(camera_config)

        # open video stream
        device = camera_config.device

        self.video_capture: cv2.VideoCapture = cv2.VideoCapture(
            device, camera_config.api_preference
        )
        """
        OpenCV video capture object.
        """
        if self.video_capture is None or not self.video_capture.isOpened():
            raise IOError("Could not open video stream/file:<{}>.".format(device))

        self.device_driver_flag: int = camera_config.device_driver_flag
        """
        OpenCV-specific driver flags.
        """
        max_frames = self.video_capture.get(cv2.CAP_PROP_FRAME_COUNT)

        self.stream_type: int = (
            TYPE_VIDEO
            if max_frames >= 0.0
            else (TYPE_CAMERA if max_frames == -1.0 else TYPE_IMAGE)
        )
        """
        Type of input (video/camera/image)
        """
        self._loop_counter: int = (
            self.stream_type != TYPE_CAMERA and camera_config.loop_mode
        )
        """
        Number of remaining playback loops.

        Only works on video/image files.
        """
        self._backup_color: npt.NDArray | None = None
        """
        Backup of image for single-image file mode.
        """
        logger.info("OpenCVCameraWithoutDepthInterface initialized")

    def has_new_data(self) -> bool:
        """
        Check if new frame data is available.

        For video/camera streams, attempts to grab the next frame. For single images,
        checks if backup image is available.

        :return: True if new data is available, False otherwise
        """
        if not self._has_new_data:
            # try to grab next frame
            self._has_new_data = (
                self.video_capture.grab() or self._backup_color is not None
            )

        return self._has_new_data

    def set_data(
        self, *, common_analysis_structure: CommonAnalysisStructure, world: World
    ) -> None:
        """
        Put the next frame of the video, camera or images and its camera data into the
        common analysis structure, looping over videos and images and normalizing
        contrast and brightness if configured.

        :param common_analysis_structure: Common Analysis Structure to update
        :param world: The world perception perceives into; the camera is registered
            there without a pose, since its pose is unknown
        """
        if not self.has_new_data():
            # no new frame available
            return

        # read current frame
        if self._backup_color is None:
            # read ether current video/stream frame or first/only image
            retval, color = self.video_capture.retrieve(flag=self.device_driver_flag)
        else:
            # load last/only image
            color = self._backup_color
            retval = True
        timestamp_nanoseconds = time.time_ns()

        logger.debug(
            "loaded frame {} of {}".format(
                self.video_capture.get(cv2.CAP_PROP_POS_FRAMES),
                self.video_capture.get(cv2.CAP_PROP_FRAME_COUNT),
            )
        )

        self._has_new_data = False
        self._backup_color = None

        if not retval:
            # frame not available
            return
            # raise IOError("Could not retrieve frame from stream/file.")

        # handle loop behavior
        frame_index = self.video_capture.get(cv2.CAP_PROP_POS_FRAMES)

        if self._loop_counter and frame_index >= self.video_capture.get(
            cv2.CAP_PROP_FRAME_COUNT
        ):
            if self.stream_type == TYPE_IMAGE:
                # single image
                # store first/only image
                self._backup_color = color
            elif self.stream_type == TYPE_VIDEO:
                # video
                # reset frame position to loop the video
                self.video_capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            else:
                # camera
                # stream data cannot be looped
                pass

            if self._loop_counter > 0:
                # update number of remaining loops
                self._loop_counter = self._loop_counter - 1

        # stabilise contrast/brightness
        if self.camera_config.normalize_rgb:
            cv2.normalize(color, color, 0, 255, cv2.NORM_MINMAX)

        # update additional (fake) data
        depth = self.camera_config.depth
        camera_info = self.camera_config.camera_info
        color_to_depth_ratio = self.camera_config.color_to_depth_ratio
        if camera_info is None:
            raise CameraDataMissing(
                data_name="Camera calibration",
                context="OpenCV camera observation creation",
            )
        image_height, image_width = color.shape[:2]
        if camera_info.width != image_width or camera_info.height != image_height:
            raise InvalidCameraObservation(
                reason=(
                    f"the calibration resolution {camera_info.width}x"
                    f"{camera_info.height} does not match the delivered image "
                    f"{image_width}x{image_height}"
                )
            )
        if self.camera_config.update_global_with_depth_parameter:
            AnnotatorPredefinedParameters.global_with_depth = depth is not None

        common_analysis_structure.set(
            view_name=CommonAnalysisStructureViews.COLOR_IMAGE, value=color
        )
        common_analysis_structure.set(
            view_name=CommonAnalysisStructureViews.DEPTH_IMAGE, value=depth
        )
        common_analysis_structure.set(
            view_name=CommonAnalysisStructureViews.COLOR_TO_DEPTH_RATIO,
            value=color_to_depth_ratio,
        )
        camera_frame = camera_info.header.frame_id or self.camera_config.camera_frame
        modalities = (
            (CameraModality.COLOR, CameraModality.DEPTH)
            if depth is not None
            else (CameraModality.COLOR,)
        )
        self.store_camera_observation(
            common_analysis_structure=common_analysis_structure,
            world=world,
            camera_model=RosCameraModelAdapter.from_camera_info(
                camera_info=camera_info
            ),
            camera_frame=camera_frame,
            timestamp_nanoseconds=timestamp_nanoseconds,
            modalities=modalities,
            world_T_camera=None,
        )
