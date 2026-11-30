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

from __future__ import annotations

# %% Imports
import logging
from enum import StrEnum
from timeit import default_timer

import cv2
import numpy
import open3d
from py_trees.common import Status
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.core import BaseAnnotator
from robokudo.common_analysis_structure import CommonAnalysisStructureViews
from robokudo.exceptions import ColorToDepthRatioMissing
from robokudo.io.camera_model_adapters import Open3DCameraModelAdapter
from robokudo.utils.cv_helper import get_scaled_color_image_for_depth_image

if TYPE_CHECKING:
    import numpy.typing as npt

logger = logging.getLogger(__name__)


class ImagePreprocessorAnnotator(BaseAnnotator):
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

    class ViewMode(StrEnum):
        """
        Visualization mode enumeration.
        """

        COLOR = "color"
        DEPTH = "depth"

    class Descriptor(BaseAnnotator.Descriptor):
        """
        Configuration descriptor for image preprocessing.
        """

        class Parameters:
            """
            Parameters for configuring preprocessing.
            """

            def __init__(self) -> None:
                self.depth_trunc: float = 9.0
                """
                Maximum depth distance in meters, points beyond are discarded from cloud creation
                """

        # Overwrite the parameters explicitly to enable auto-completion
        parameters = Parameters()

    def __init__(
        self,
        name: str = "ImagePreprocessor",
        descriptor: ImagePreprocessorAnnotator.Descriptor | None = None,
    ) -> None:
        """
        Initialize the image preprocessor.

        :param name: Name of this annotator instance
        :param descriptor: Configuration descriptor
        """
        super().__init__(name, descriptor)
        logger.debug("%s.__init__()" % self.__class__.__name__)

        self.color: npt.NDArray | None = None
        """
        Optional color image currently being worked with
        """

        self.depth: npt.NDArray | None = None
        """
        Optional depth image currently being worked with
        """

        self.display_mode: ImagePreprocessorAnnotator.ViewMode = self.ViewMode.COLOR
        """
        The display mode to use (color or depth)
        """

    def update(self) -> Status:
        """
        Process RGB-D images and generate point cloud.

        The method:

        * Loads color and depth images from CAS
        * Synchronizes and scales images
        * Converts to Open3D format
        * Generates point cloud
        * Updates visualization based on view mode

        :return: SUCCESS after processing
        :raises ColorToDepthRatioMissing: If color-to-depth ratio is not set
        """
        start_timer = default_timer()

        self.depth = self.get_common_analysis_structure().get(
            view_name=CommonAnalysisStructureViews.DEPTH_IMAGE
        )
        self.color = self.get_common_analysis_structure().get(
            view_name=CommonAnalysisStructureViews.COLOR_IMAGE
        )
        common_analysis_structure = self.get_common_analysis_structure()
        color_to_depth_ratio = common_analysis_structure.color_to_depth_ratio
        pointcloud_camera_model = common_analysis_structure.require_camera_observation().effective_camera_model.scaled(
            scale_x=color_to_depth_ratio.horizontal,
            scale_y=color_to_depth_ratio.vertical,
        )
        self.camera_intrinsics = Open3DCameraModelAdapter.to_intrinsic(
            camera_model=pointcloud_camera_model
        )

        if self.display_mode is self.ViewMode.DEPTH:
            self.get_annotator_output_struct().set_image(img=self.depth)
        else:
            self.get_annotator_output_struct().set_image(img=self.color)

        resized_color = None
        resized_color = get_scaled_color_image_for_depth_image(
            self.get_common_analysis_structure(), self.color
        )

        # open3d expects color images in RGB order
        color_rgb = cv2.cvtColor(resized_color, cv2.COLOR_BGR2RGB)
        open3d_color_image = open3d.geometry.Image(color_rgb)
        native_depth = numpy.ascontiguousarray(
            self.depth, dtype=self.depth.dtype.newbyteorder("=")
        )
        open3d_depth_image = open3d.geometry.Image(native_depth)
        rgbd_image = open3d.geometry.RGBDImage.create_from_color_and_depth(
            open3d_color_image,
            open3d_depth_image,
            convert_rgb_to_intensity=False,
            depth_trunc=self.descriptor.parameters.depth_trunc,
        )

        cloud = open3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd_image, self.camera_intrinsics
        )

        common_analysis_structure.pointcloud_camera_model = pointcloud_camera_model

        self.get_common_analysis_structure().set_ref(
            view_name=CommonAnalysisStructureViews.CLOUD, value=cloud
        )
        self.get_annotator_output_struct().set_geometries(
            geometries=cloud
        )  # the visualizer can only show non-NaN pointclouds

        end_timer = default_timer()
        self.feedback_message = f"Processing took {(end_timer - start_timer):.4f}s"
        return Status.SUCCESS

    def key_callback(self, *, key: int) -> None:
        """
        Handle keyboard input for view mode switching.

        :param key: ASCII value of pressed key

        Available keys:

        * '1': Switch to color view mode
        * '2': Switch to depth view mode
        """
        if key == ord("1"):
            self.display_mode = self.ViewMode.COLOR
        if key == ord("2"):
            self.display_mode = self.ViewMode.DEPTH
