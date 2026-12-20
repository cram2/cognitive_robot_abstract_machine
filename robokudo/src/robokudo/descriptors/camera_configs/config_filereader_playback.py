"""
The camera configuration that plays back recorded images read from files.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# %% Imports
from krrood.patterns.classproperty import classproperty

from robokudo.descriptors.camera_configs.base_camera_config import BaseCameraConfig
from robokudo.descriptors.camera_configs.components import (
    StaticCameraTransformComponent,
)
from robokudo.types.cv import ColorToDepthRatio


@dataclass(slots=True, kw_only=True)
class FileReaderCameraConfig(BaseCameraConfig, StaticCameraTransformComponent):
    """
    Configure playback of recorded camera images and calibration.

    .. note::
        Without :attr:`target_ros_package`, :attr:`target_directory` is a filesystem
        path; otherwise it is relative to that ROS package.
    """

    @classproperty
    def registry_name(cls) -> str:
        """
        Identifier selecting this camera configuration.
        """
        return "file_reader"

    interface_type: str = "FileReader"

    lookup_viewpoint: bool = False
    """
    File reader does not support live TF lookup; use static_camera_transform_enabled
    instead.
    """
    tf_from: str = "camera"
    """
    Camera frame name accepted for compatibility with transform-aware configs.
    """
    tf_to: str = "map"
    """
    World frame name accepted for compatibility with transform-aware configs.
    """
    loop: bool = True
    """
    Shall we loop after iterating over a directory?
    """
    target_ros_package: str | None = None
    """
    Files for the FileReaderInterface should be in a ROS package If you don't want that,
    leave target_ros_package to None and define target_directory either absolute or
    relative to your executable.
    """
    target_directory: str = "/tmp"
    """
    If target_ros_package is None, try to load target_directory directly.

    Otherwise, append target_directory to target_ros_package and load the files from
    there.
    """
    color_to_depth_ratio: ColorToDepthRatio | None = field(
        default_factory=lambda: ColorToDepthRatio(horizontal=0.5, vertical=0.5)
    )
    """
    Size of the recorded depth image relative to the recorded color image, or None
    without depth data; a frame that records its own ratio is played back with that.
    """
    filename_prefix: str = "rk_"
    """
    Define the prefix of all the files that shall be loaded into the
    FileReaderInterface.
    """
