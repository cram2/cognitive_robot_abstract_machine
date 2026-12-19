"""
Image preprocessing and point cloud generation.

This module provides an annotator for:

* Converting RGB-D camera data to point clouds
* Handling color and depth image synchronization
* Managing camera intrinsic parameters
* Providing visualization modes for debugging

.. note::
   Depth values are expected to be in millimeters.
"""

# %% Imports
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from timeit import default_timer

import cv2
import numpy
import open3d

from py_trees.common import Status
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.core import BaseAnnotator
from robokudo.cas import CASViews
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.io.camera_model_adapters import Open3DCameraModelAdapter
from robokudo.utils.cv_helper import get_scaled_color_image_for_depth_image

if TYPE_CHECKING:
    import numpy.typing as npt

    from robokudo.cas import CAS

logger = logging.getLogger(__name__)


# %% ImagePreprocessor parameters


@dataclass(kw_only=True)
class ImagePreprocessorParameters(AnnotatorParameters):
    """Parameters for configuring preprocessing."""

    depth_truncation: float = 9.0
    """Maximum depth distance in meters, points beyond are discarded from cloud creation"""


# %% ImagePreprocessor descriptor


@dataclass(kw_only=True)
class ImagePreprocessorDescriptor(AnnotatorDescriptor[ImagePreprocessorParameters]):
    """Declarative configuration of :class:`ImagePreprocessorAnnotator`."""

    parameters: ImagePreprocessorParameters = field(
        default_factory=ImagePreprocessorParameters.from_defaults
    )
    """Effective settings initialized from application and annotator defaults."""


# %% RGB-D reconstruction


@dataclass(kw_only=True)
class ReconstructedFrame:
    """The camera images and their calibrated point cloud."""

    color: npt.NDArray[numpy.uint8]
    """Original camera color in OpenCV channel order."""

    depth: npt.NDArray[numpy.generic]
    """Original depth in millimeters."""

    intrinsics: open3d.camera.PinholeCameraIntrinsic
    """Projection at the point cloud's resolution."""

    cloud: open3d.geometry.PointCloud
    """Colorized points in camera coordinates."""


@dataclass(kw_only=True)
class RGBDPointCloudBuilder:
    """Reconstruct camera-frame geometry from a calibrated RGB-D acquisition."""

    depth_truncation: float
    """Farthest depth in meters retained in the cloud."""

    def populate_cas(self, *, cas: CAS) -> ReconstructedFrame:
        """
        Store the cloud and its resolution-specific camera model in the CAS.

        :param cas: Calibrated RGB-D acquisition that receives the reconstructed cloud.
        """
        depth = cas.get(view_name=CASViews.DEPTH_IMAGE)
        color = cas.get(view_name=CASViews.COLOR_IMAGE)
        ratio = cas.color_to_depth_ratio
        camera_model = cas.require_camera_observation().effective_camera_model.scaled(
            scale_x=ratio.horizontal, scale_y=ratio.vertical
        )
        intrinsics = Open3DCameraModelAdapter.to_intrinsic(camera_model=camera_model)
        resized_color = get_scaled_color_image_for_depth_image(cas, color)
        color_rgb = cv2.cvtColor(resized_color, cv2.COLOR_BGR2RGB)
        native_depth = numpy.ascontiguousarray(
            depth, dtype=depth.dtype.newbyteorder("=")
        )
        rgbd_image = open3d.geometry.RGBDImage.create_from_color_and_depth(
            open3d.geometry.Image(color_rgb),
            open3d.geometry.Image(native_depth),
            convert_rgb_to_intensity=False,
            depth_trunc=self.depth_truncation,
        )
        cloud = open3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd_image, intrinsics
        )
        cas.pointcloud_camera_model = camera_model
        cas.cloud = cloud
        return ReconstructedFrame(
            color=color, depth=depth, intrinsics=intrinsics, cloud=cloud
        )


# %% ImagePreprocessor annotator


class ImageViewKey(IntEnum):
    """Keyboard controls for selecting the preprocessor's displayed image."""

    COLOR = ord("1")
    DEPTH = ord("2")


@dataclass(kw_only=True, eq=False)
class ImagePreprocessorAnnotator(BaseAnnotator[ImagePreprocessorDescriptor]):
    """
    RGB-D image preprocessor and point cloud generator.

    This annotator:

    * Converts RGB-D camera data to point clouds
    * Handles color/depth image synchronization
    * Manages camera intrinsic parameters
    * Provides visualization modes for debugging

    .. warning::
       Requires properly configured camera intrinsics and color-to-depth ratio.
    """

    color: npt.NDArray | None = field(default=None, init=False, repr=False)
    """Optional color image currently being worked with"""

    depth: npt.NDArray | None = field(default=None, init=False, repr=False)
    """Optional depth image currently being worked with"""

    display_mode: ImagePreprocessorAnnotator.ViewMode = field(init=False, repr=False)
    """The display mode to use (color or depth)"""

    class ViewMode(StrEnum):
        """
        Visualization mode enumeration.
        """

        COLOR = "color"
        DEPTH = "depth"

        def select_for_key(self, *, key: int) -> ImagePreprocessorAnnotator.ViewMode:
            """
            Select color with 1 or depth with 2, keeping the mode for other keys.

            :param key: Viewer key code requesting a display mode.
            """
            if key == ImageViewKey.COLOR:
                return self.COLOR
            if key == ImageViewKey.DEPTH:
                return self.DEPTH
            return self

    def __post_init__(self) -> None:
        """Initialize annotator resources after :meth:`robokudo.annotators.core.BaseAnnotator.__post_init__`."""
        super().__post_init__()
        self.rk_logger.debug("%s.__init__()" % self.__class__.__name__)

        self.display_mode: ImagePreprocessorAnnotator.ViewMode = self.ViewMode.COLOR

    def update(self) -> Status:
        """Generate the CAS point cloud and display the selected camera image."""
        start_timer = default_timer()
        frame = RGBDPointCloudBuilder(
            depth_truncation=self.descriptor.parameters.depth_truncation
        ).populate_cas(cas=self.get_cas())
        self.color = frame.color
        self.depth = frame.depth
        self.camera_intrinsics = frame.intrinsics
        output = self.get_annotator_output_struct()
        output.set_image(
            img=frame.depth if self.display_mode is self.ViewMode.DEPTH else frame.color
        )
        output.set_geometries(geometries=frame.cloud)
        self.feedback_message = (
            f"Processing took {(default_timer() - start_timer):.4f}s"
        )
        return Status.SUCCESS

    def key_callback(self, *, key: int) -> None:
        """
        Handle keyboard input for view mode switching.

        :param key: ASCII value of pressed key

        Available keys:

        * '1': Switch to color view mode
        * '2': Switch to depth view mode
        """
        self.display_mode = self.display_mode.select_for_key(key=key)
