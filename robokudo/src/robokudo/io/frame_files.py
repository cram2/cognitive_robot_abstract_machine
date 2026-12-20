"""
Camera frames stored as files that :class:`~robokudo.io.file_reader_interface.RGBDFileReaderInterface`
plays back.
"""

from __future__ import annotations

# %% Imports
import json
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import cv2
from typing_extensions import Any

from krrood.adapters.json_serializer import to_json
from robokudo.cas import CAS, CASViews

# %% File names


class FrameFileExtension(StrEnum):
    """
    The extension of the file each part of a frame is stored in.
    """

    JPEG = "jpg"
    """
    A color image, stored lossy.
    """

    PNG = "png"
    """
    A depth image, or a color image stored lossless.
    """

    JSON = "json"
    """
    The camera observation.
    """


class CameraObservationFileKey(StrEnum):
    """
    The keys of the JSON file a camera observation is stored in.
    """

    CAMERA_FRAME = "camera_frame"
    """
    The name of the optical frame of the camera.
    """

    EFFECTIVE_CAMERA_MODEL = "effective_camera_model"
    """
    The calibration of the color image.
    """

    TIMESTAMP_NANOSECONDS = "timestamp_nanoseconds"
    """
    The acquisition time in nanoseconds since the Unix epoch.
    """

    COLOR_TO_DEPTH_RATIO = "color_to_depth_ratio"
    """
    The size of the depth image relative to the color image; absent if not recorded.
    """

    WORLD_FRAME = "world_frame"
    """
    The name of the frame :attr:`WORLD_T_CAMERA` is measured against; absent if no
    camera pose is recorded.
    """

    WORLD_T_CAMERA = "world_T_camera"
    """
    The pose of the optical frame in :attr:`WORLD_FRAME`, as the rows of a 4x4 matrix;
    absent if no camera pose is recorded.
    """


# %% Writing


@dataclass(kw_only=True)
class FrameFileWriter:
    """
    Writes the RGB-D frame of a CAS into a directory, one file per view, named
    ``<prefix><CAS timestamp>_<view>.<extension>``.
    """

    target_directory: Path
    """
    The existing directory the files are written into.
    """

    filename_prefix: str = "rk_"
    """
    The prefix of every file name; the reader has to be configured with the same one.
    """

    color_image_extension: FrameFileExtension = FrameFileExtension.JPEG
    """
    The format the color image is stored in.
    """

    records_camera_pose_and_color_to_depth_ratio: bool = False
    """
    Whether the camera observation file also holds the camera pose and the
    color-to-depth ratio of the frame, for those it has.
    """

    def write_frame(self, *, cas: CAS) -> None:
        """
        Write the color image, the depth image and the camera observation of ``cas``.

        :raises CameraObservationMissing: If ``cas`` holds no camera observation.
        """
        cv2.imwrite(
            str(
                self.frame_file_path(
                    cas=cas,
                    view=CASViews.COLOR_IMAGE,
                    extension=self.color_image_extension,
                )
            ),
            cas.color_image,
        )
        cv2.imwrite(
            str(
                self.frame_file_path(
                    cas=cas,
                    view=CASViews.DEPTH_IMAGE,
                    extension=FrameFileExtension.PNG,
                )
            ),
            cas.depth_image,
        )
        self.frame_file_path(
            cas=cas,
            view=CASViews.CAMERA_OBSERVATION,
            extension=FrameFileExtension.JSON,
        ).write_text(json.dumps(self.recorded_camera_observation(cas=cas)))

    def recorded_camera_observation(self, *, cas: CAS) -> dict[str, Any]:
        """
        :return: The content of the camera observation file of the frame in ``cas``.
        :raises CameraObservationMissing: If ``cas`` holds no camera observation.
        """
        observation = cas.require_camera_observation()
        recorded_observation = {
            CameraObservationFileKey.CAMERA_FRAME: observation.camera.root.name.name,
            CameraObservationFileKey.EFFECTIVE_CAMERA_MODEL: to_json(
                observation.effective_camera_model
            ),
            CameraObservationFileKey.TIMESTAMP_NANOSECONDS: (
                observation.timestamp_nanoseconds
            ),
        }
        if not self.records_camera_pose_and_color_to_depth_ratio:
            return recorded_observation
        color_to_depth_ratio = cas.views.get(CASViews.COLOR_TO_DEPTH_RATIO)
        if color_to_depth_ratio is not None:
            recorded_observation[CameraObservationFileKey.COLOR_TO_DEPTH_RATIO] = (
                to_json(color_to_depth_ratio)
            )
        if observation.world_T_camera is not None:
            recorded_observation[CameraObservationFileKey.WORLD_FRAME] = (
                observation.world_T_camera.reference_frame.name.name
            )
            recorded_observation[CameraObservationFileKey.WORLD_T_CAMERA] = (
                observation.world_T_camera.to_np().tolist()
            )
        return recorded_observation

    def frame_file_path(
        self, *, cas: CAS, view: CASViews, extension: FrameFileExtension
    ) -> Path:
        """
        :return: The file ``view`` of the frame in ``cas`` is stored in.
        """
        return self.target_directory / (
            f"{self.filename_prefix}{cas.timestamp}_{view}.{extension}"
        )
