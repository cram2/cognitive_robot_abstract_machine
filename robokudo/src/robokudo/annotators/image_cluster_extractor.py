"""Extract object clusters using hue, saturation, and value bounds and depth images."""

from __future__ import annotations

# %% Imports
import logging
from dataclasses import dataclass, field
from enum import StrEnum
from timeit import default_timer

import cv2
import numpy as np
import open3d
from py_trees.common import Status
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.core import BaseAnnotator
from robokudo.common_analysis_structure import CommonAnalysisStructureViews
from robokudo.exceptions import ImageContourMissing
from robokudo.io.camera_model_adapters import Open3DCameraModelAdapter
from semantic_digital_twin.world_description.geometry import Color
from robokudo.types.scene import ObjectHypothesis
from robokudo.utils.cv_helper import get_scaled_color_image_for_depth_image
from robokudo.utils.error_handling import catch_and_raise_to_blackboard

if TYPE_CHECKING:
    import numpy.typing as npt

logger = logging.getLogger(__name__)


# %% Color range bounds


class ColorName(StrEnum):
    """
    Names identifying configured color segmentation ranges.
    """

    BLUE = "blue"
    """
    Blue segmentation range.
    """

    RED = "red"
    """
    Red segmentation range.
    """


class ColorRangeBound(StrEnum):
    """Identify the lower and upper channel bounds of a color range."""

    LOWER = "minimum_hue_saturation_value"
    """Inclusive lower channel bounds."""

    UPPER = "maximum_hue_saturation_value"
    """Inclusive upper channel bounds."""


# %% Cluster extraction result
@dataclass(kw_only=True)
class ImageClusters:
    """Object hypotheses and visualization data extracted from an image."""

    object_hypotheses: list[ObjectHypothesis] = field(default_factory=list)
    """Objects whose point clouds meet the minimum size."""

    point_clouds: list[open3d.geometry.PointCloud] = field(default_factory=list)
    """Point clouds for all selected contours."""

    depth_mask: npt.NDArray | None = None
    """Color visualization of the last selected contour's depth mask."""


# %% Image cluster annotator


class ImageClusterExtractor(BaseAnnotator):
    """
    Extract object clusters from images using color segmentation.

    This annotator performs the following steps:

    * Converts RGB image to hue, saturation, and value color space
    * Applies hue, saturation, and value thresholding based on configured parameters
    * Detects and filters contours based on size
    * Generates point clouds from depth data for each contour
    * Creates ObjectHypothesis annotations with ROIs and masks
    * Provides visualization of detected clusters

    The hue, saturation, and value thresholds can be adjusted dynamically based on color queries.
    """

    class ViewMode:
        """
        Visualization modes for the annotator output.
        """

        masked_object: int = 1
        """
        Show masked RGB image of detected objects.
        """

        depth_mask: int = 2
        """
        Show depth mask of detected objects.
        """

    class Descriptor(BaseAnnotator.Descriptor):
        """
        Configuration descriptor for ImageClusterExtractor.

        Parameters:

        * hue, saturation, and value thresholding ranges
        * Contour filtering parameters
        * Point cloud generation settings
        * Color name to hue, saturation, and value range mappings
        * Outlier removal parameters
        """

        class Parameters:
            """
            Parameter class containing all configurable settings.
            """

            def __init__(self) -> None:
                """
                Initialize default parameter values.
                """
                self.minimum_hue_saturation_value: Color = (
                    Color.from_opencv_hue_saturation_value_full(
                        hue=150, saturation=130, value=85
                    )
                )
                """Lower normalized hue, saturation, and value bound for color segmentation."""
                self.maximum_hue_saturation_value: Color = (
                    Color.from_opencv_hue_saturation_value_full(
                        hue=200, saturation=255, value=255
                    )
                )
                """Upper normalized hue, saturation, and value bound for color segmentation."""
                self.erosion_iterations: int = 2

                # This parameter controls the filtering of the initial list of contours.
                # It is used to avoid very small contours when calculating 3d points etc.
                self.contour_min_size: int = 1000

                self.color_ranges: dict[ColorName, dict[ColorRangeBound, Color]] = (
                    dict()
                )
                self.color_ranges[ColorName.BLUE] = {
                    ColorRangeBound.LOWER: self.minimum_hue_saturation_value,
                    ColorRangeBound.UPPER: self.maximum_hue_saturation_value,
                }
                # A lower hue above the upper hue selects both sides of the hue seam.
                self.color_ranges[ColorName.RED] = {
                    ColorRangeBound.LOWER: Color.from_opencv_hue_saturation_value_full(
                        hue=245, saturation=150, value=95
                    ),
                    ColorRangeBound.UPPER: Color.from_opencv_hue_saturation_value_full(
                        hue=15, saturation=255, value=255
                    ),
                }

                self.outlier_removal: bool = True
                self.outlier_removal_nb_neighbors: int = 20
                self.outlier_removal_std_ratio: float = 2.0
                self.num_of_objects: int = 2

                # The minimal amount of 3D points of the object's pointcloud
                # This check is applied AFTER self.contour_min_size
                self.min_points_threshold: int = 62

        # Overwrite the parameters explicitly to enable auto-completion
        parameters = Parameters()

    def __init__(
        self,
        name: str = "ImageClusterExtractor",
        descriptor: ImageClusterExtractor.Descriptor | None = None,
    ) -> None:
        """
        Create the extractor without input images, showing masked objects.

        :param name: Name of the annotator instance
        :param descriptor: Configuration descriptor
        """
        super().__init__(name, descriptor)
        logger.debug("%s.__init__()" % self.__class__.__name__)
        self.color: npt.NDArray | None = None
        self.depth: npt.NDArray | None = None
        self.query = None
        self.camera_intrinsics = None

        self.display_mode = self.ViewMode.masked_object

    def adjust_color_bounds_to_query(self) -> None:
        """Select color bounds matching the first color in the current query."""
        if (
            CommonAnalysisStructureViews.QUERY
            not in self.get_common_analysis_structure().views
        ):
            return
        self.query = self.get_common_analysis_structure().get(
            view_name=CommonAnalysisStructureViews.QUERY
        )

        if not self.query:
            return

        if len(self.query.obj.color) == 0:
            return

        color = self.query.obj.color[0]
        if color not in self.descriptor.parameters.color_ranges:
            return

        self.descriptor.parameters.minimum_hue_saturation_value = (
            self.descriptor.parameters.color_ranges[color][ColorRangeBound.LOWER]
        )
        self.descriptor.parameters.maximum_hue_saturation_value = (
            self.descriptor.parameters.color_ranges[color][ColorRangeBound.UPPER]
        )

    def _threshold_color_image(
        self,
        *,
        minimum_hue_saturation_value: Color,
        maximum_hue_saturation_value: Color,
    ) -> npt.NDArray:
        """Select pixels within normalized hue, saturation, and value bounds, including hue wraparound.

        :param minimum_hue_saturation_value: Lower channel bounds.
        :param maximum_hue_saturation_value: Upper channel bounds; a lower hue selects a wrapped range.
        :return: Binary mask with inclusive channel bounds.
        """
        minimum_channels = (
            minimum_hue_saturation_value.to_opencv_hue_saturation_value_full()
        )
        maximum_channels = (
            maximum_hue_saturation_value.to_opencv_hue_saturation_value_full()
        )
        if minimum_hue_saturation_value.hue <= maximum_hue_saturation_value.hue:
            return cv2.inRange(
                self.hue_saturation_value_image, minimum_channels, maximum_channels
            )

        _, minimum_saturation, minimum_value = minimum_channels
        _, maximum_saturation, maximum_value = maximum_channels
        low = cv2.inRange(
            self.hue_saturation_value_image,
            (0, minimum_saturation, minimum_value),
            maximum_channels,
        )
        high = cv2.inRange(
            self.hue_saturation_value_image,
            minimum_channels,
            (
                Color.opencv_maximum_channel_value,
                maximum_saturation,
                maximum_value,
            ),
        )
        return cv2.bitwise_or(low, high)

    @catch_and_raise_to_blackboard
    def update(self) -> Status:
        """Detect object clusters and publish their annotations and visualization.

        :raises ImageContourMissing: If the color threshold produces no contours.
        """
        start_timer = default_timer()
        resized_color = self._prepare_images()
        self.hue_saturation_value_image = cv2.cvtColor(
            resized_color, cv2.COLOR_BGR2HSV_FULL
        )
        self.adjust_color_bounds_to_query()
        color_mask = self._threshold_color_image(
            minimum_hue_saturation_value=self.descriptor.parameters.minimum_hue_saturation_value,
            maximum_hue_saturation_value=self.descriptor.parameters.maximum_hue_saturation_value,
        )
        contours = self._select_contours(color_mask=color_mask)
        clusters = self._extract_clusters(
            resized_color=resized_color, contours=contours
        )
        visualization_image = cv2.bitwise_and(
            resized_color, resized_color, mask=color_mask
        )
        if (
            self.display_mode == self.ViewMode.depth_mask
            and clusters.depth_mask is not None
        ):
            visualization_image = clusters.depth_mask
        visualization_image = self._draw_hypotheses(
            visualization_image=visualization_image,
            object_hypotheses=clusters.object_hypotheses,
        )
        self.get_annotator_output_struct().set_image(img=visualization_image)
        self.get_annotator_output_struct().set_geometries(
            geometries=clusters.point_clouds
        )
        self.feedback_message = (
            f"Processing took {(default_timer() - start_timer):.4f}s"
        )
        return Status.SUCCESS

    # %% Image preparation and contour selection
    def _prepare_images(self) -> npt.NDArray:
        """Load color and depth images and align the projection intrinsics.

        :return: BGR color image resized to the depth image resolution.
        """
        self.color = self.get_common_analysis_structure().get(
            view_name=CommonAnalysisStructureViews.COLOR_IMAGE
        )
        self.depth = self.get_common_analysis_structure().get(
            view_name=CommonAnalysisStructureViews.DEPTH_IMAGE
        )
        common_analysis_structure = self.get_common_analysis_structure()

        resized_color = get_scaled_color_image_for_depth_image(
            common_analysis_structure, self.color
        )
        color_to_depth_ratio = common_analysis_structure.color_to_depth_ratio
        pointcloud_camera_model = common_analysis_structure.require_camera_observation().effective_camera_model.scaled(
            scale_x=color_to_depth_ratio.horizontal,
            scale_y=color_to_depth_ratio.vertical,
        )
        self.camera_intrinsics = Open3DCameraModelAdapter.to_intrinsic(
            camera_model=pointcloud_camera_model
        )

        return resized_color

    def _select_contours(self, *, color_mask: npt.NDArray) -> list[npt.NDArray]:
        """Select the largest outer contours that exceed the configured minimum area.

        :param color_mask: Binary image marking pixels within the selected color range.
        :return: Outer contours passing the configured area and count limits.
        :raises ImageContourMissing: If the mask contains no contours.
        """
        contours, hierarchy = cv2.findContours(
            image=color_mask, mode=cv2.RETR_TREE, method=cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours) == 0:
            raise ImageContourMissing(context="image cluster extraction")

        contours = [
            contour
            for contour_index, contour in enumerate(contours)
            if hierarchy[0][contour_index][3] == -1
        ]
        contour_areas = np.asarray([cv2.contourArea(contour) for contour in contours])
        filtered_contour_areas = [
            area
            for area in contour_areas
            if area > self.descriptor.parameters.contour_min_size
        ]
        sorted_areas = sorted(filtered_contour_areas, reverse=True)
        largest_elements = sorted_areas[: self.descriptor.parameters.num_of_objects]
        filtered_contours = [
            contours[contour_index]
            for contour_index, area in enumerate(contour_areas)
            if area in largest_elements
        ]

        return filtered_contours

    # %% Point clouds and annotations
    def _create_point_cloud(
        self,
        *,
        resized_color: npt.NDArray,
        contour_mask: npt.NDArray,
        maximum_depth: float = 9.0,
    ) -> open3d.geometry.PointCloud:
        """Project the masked depth image and apply configured outlier removal.

        :param resized_color: BGR color image aligned with the depth image.
        :param contour_mask: Mask selecting contour pixels with a value of 255.
        :param maximum_depth: Depth truncation distance in meters.
        :return: Colored point cloud in the camera frame, filtered if configured.
        """
        color_rgb = cv2.cvtColor(resized_color, cv2.COLOR_BGR2RGB)
        masked_depth = np.where(contour_mask == 255, self.depth, 0)

        color_image = open3d.geometry.Image(color_rgb)
        depth_image = open3d.geometry.Image(masked_depth)
        rgbd_image = open3d.geometry.RGBDImage.create_from_color_and_depth(
            color_image,
            depth_image,
            convert_rgb_to_intensity=False,
            depth_trunc=maximum_depth,
        )

        cloud = open3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd_image, self.camera_intrinsics
        )

        if self.descriptor.parameters.outlier_removal:
            cloud, _ = cloud.remove_statistical_outlier(
                nb_neighbors=self.descriptor.parameters.outlier_removal_nb_neighbors,
                std_ratio=self.descriptor.parameters.outlier_removal_std_ratio,
            )
        return cloud

    def _extract_clusters(
        self,
        *,
        resized_color: npt.NDArray,
        contours: list[npt.NDArray],
        erosion_kernel_size: int = 5,
    ) -> ImageClusters:
        """Create contour point clouds and annotate those meeting the minimum size.

        :param resized_color: BGR color image aligned with the depth image.
        :param contours: Object contours in depth image pixel coordinates.
        :param erosion_kernel_size: Width and height of the erosion kernel in pixels.
        :return: Contour point clouds, accepted object hypotheses, and depth visualization.
        """
        clusters = ImageClusters()
        for contour_index, contour in enumerate(contours):
            contour_mask = np.zeros_like(self.depth, dtype=np.uint8)
            cv2.drawContours(
                image=contour_mask,
                contours=[contour],
                contourIdx=-1,
                color=255,
                thickness=cv2.FILLED,
            )

            # Erosion removes background near imperfectly aligned object boundaries.
            kernel = np.ones((erosion_kernel_size, erosion_kernel_size), np.uint8)
            contour_mask = cv2.erode(
                contour_mask,
                kernel,
                iterations=self.descriptor.parameters.erosion_iterations,
            )
            clusters.depth_mask = cv2.cvtColor(contour_mask, cv2.COLOR_GRAY2BGR)

            cloud = self._create_point_cloud(
                resized_color=resized_color, contour_mask=contour_mask
            )
            clusters.point_clouds.append(cloud)

            if len(cloud.points) < self.descriptor.parameters.min_points_threshold:
                continue

            object_hypothesis = ObjectHypothesis()
            object_hypothesis.id = str(contour_index)
            object_hypothesis.source = self.get_class_name()
            object_hypothesis.points = cloud

            left, top, width, height = cv2.boundingRect(contour)
            object_hypothesis.roi.roi.pos.x = left
            object_hypothesis.roi.roi.pos.y = top
            object_hypothesis.roi.roi.width = width
            object_hypothesis.roi.roi.height = height

            clusters.object_hypotheses.append(object_hypothesis)
            self.get_common_analysis_structure().annotations.append(object_hypothesis)

        return clusters

    # %% Visualization
    def _draw_hypotheses(
        self,
        *,
        visualization_image: npt.NDArray,
        object_hypotheses: list[ObjectHypothesis],
    ) -> npt.NDArray:
        """Draw object identifiers, point counts, and bounding rectangles.

        :param visualization_image: BGR image on which to draw the annotations.
        :param object_hypotheses: Objects supplying identifiers, point counts, and bounds.
        :return: Visualization image with the object annotations drawn on it.
        """
        for object_hypothesis in object_hypotheses:
            region_of_interest = object_hypothesis.roi.roi
            upper_left = (region_of_interest.pos.x, region_of_interest.pos.y)
            upper_left_text = (region_of_interest.pos.x, region_of_interest.pos.y - 5)

            font = cv2.FONT_HERSHEY_COMPLEX
            visualization_image = cv2.putText(
                visualization_image,
                f"ROI-{object_hypothesis.id}({len(object_hypothesis.points.points)})",
                upper_left_text,
                font,
                0.5,
                (0, 0, 255),
                1,
                2,
            )
            visualization_image = cv2.rectangle(
                visualization_image,
                upper_left,
                (
                    region_of_interest.pos.x + region_of_interest.width,
                    region_of_interest.pos.y + region_of_interest.height,
                ),
                (0, 0, 255),
                2,
            )

        return visualization_image

    def key_callback(self, *, key: int) -> None:
        """
        Handle keyboard input to change visualization mode.

        :param key: ASCII value of pressed key
        """
        if key == ord("1"):
            self.display_mode = self.ViewMode.masked_object
        if key == ord("2"):
            self.display_mode = self.ViewMode.depth_mask
