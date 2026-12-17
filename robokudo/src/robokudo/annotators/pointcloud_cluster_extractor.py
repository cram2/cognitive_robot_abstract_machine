"""
Point cloud clustering and object detection.

This module provides annotators for:

* Extracting object clusters from point clouds above detected planes
* Generating ROIs and masks for detected clusters
* Visualizing detected clusters with unique colors

The module uses DBSCAN clustering and oriented bounding boxes (OBB) for object detection.

.. note::
   The clustering process requires a plane annotation in the CAS to function.
"""

# %% Imports
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from enum import StrEnum
from timeit import default_timer

import cv2
import numpy as np
import open3d

from matplotlib import pyplot as plt
from py_trees.common import Status
from scipy.spatial.transform import Rotation as R
from semantic_digital_twin.datastructures.camera_model import PinholeCameraModel
from typing_extensions import TYPE_CHECKING

from robokudo.annotators.core import ThreadedAnnotator
from robokudo.annotators.exceptions import InvalidAnalysisData
from robokudo.cas import CASViews
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.exceptions import (
    EmptyPointCloud,
    PlaneModelMissing,
    PointCloudTooSmallForClustering,
)
from robokudo.types.annotation import Plane
from robokudo.types.cv import ImageROI
from robokudo.types.scene import ObjectHypothesis
from robokudo.utils.annotator_helper import draw_bounding_boxes_from_object_hypotheses
from robokudo.utils.error_handling import catch_and_raise_to_blackboard
from robokudo.utils.o3d_helper import concatenate_clouds, place_bounding_box_on_target
from robokudo.utils.transform import get_transform_matrix

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy.typing as npt

    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS
    from robokudo.types.cv import ColorToDepthRatio

logger = logging.getLogger(__name__)

DILATION_KERNEL = np.ones((3, 3), np.uint8)


def generate_roi_with_mask_from_points(
    image_height: int,
    image_width: int,
    pointcloud_camera_model: PinholeCameraModel,
    cloud: open3d.geometry.PointCloud,
    color_to_depth_ratio: ColorToDepthRatio,
) -> tuple[ImageROI, npt.NDArray]:
    """
    Generate ROI and mask from projected point cloud points.

    Projects 3D points to image plane and creates:

    * ROI bounding the projected points
    * Binary mask of projected points
    * Dilated mask to account for point sparsity

    :param image_height: Height of the target image
    :param image_width: Width of the target image
    :param pointcloud_camera_model: Projection model used to create the point cloud.
    :param cloud: Point cloud to project
    :param color_to_depth_ratio: Size of the depth image relative to the color image.
    :return: Tuple of (ROI with mask, full image mask)
    """
    # TODO: Use robokudo.utils.o3d_helper.get_mask_from_pointcloud

    # Project 3D points to image plane for ROI generation
    # This will project the matched points into the full-size input image
    k = pointcloud_camera_model.intrinsic_matrix
    cropped_3d_points = np.asarray(cloud.points)
    uvd = cropped_3d_points @ k.T
    x = (uvd[:, 0] / uvd[:, 2]).astype(int)
    y = (uvd[:, 1] / uvd[:, 2]).astype(int)

    x_scaled, y_scaled = color_to_depth_ratio.color_pixels(
        depth_pixels=np.stack((x, y), axis=1)
    ).T

    full_mask = np.zeros((image_height, image_width), np.uint8)
    full_mask[y_scaled, x_scaled] = 255
    roi = ImageROI()
    roi.roi.pos.x = x_scaled.min()
    roi.roi.pos.y = y_scaled.min()
    roi.roi.width = x_scaled.max() - x_scaled.min()
    roi.roi.height = y_scaled.max() - y_scaled.min()

    roi.mask = full_mask[
        roi.roi.pos.y : roi.roi.pos.y + roi.roi.height,
        roi.roi.pos.x : roi.roi.pos.x + roi.roi.width,
    ]
    roi.mask = cv2.dilate(roi.mask, DILATION_KERNEL, iterations=1)

    return roi, full_mask


def cluster_points(
    input_cloud: open3d.geometry.PointCloud,
    clustering_epsilon: float,
    min_points: int,
) -> list[int]:
    """
    Cluster points using DBSCAN algorithm.

    :param input_cloud: Point cloud to cluster
    :param clustering_epsilon: DBSCAN epsilon parameter (density threshold)
    :param min_points: Minimum points for a cluster
    :return: List of point indices for each cluster

    .. note::
       Points labeled as noise (label=-1) are ignored in the output.
    """
    # Only print progress of DBSCAN when in logging level DEBUG
    if logger.getEffectiveLevel() < logging.getLevelNamesMapping()["DEBUG"]:
        print_progress = True
    else:
        print_progress = False
    labels = np.array(
        input_cloud.cluster_dbscan(
            eps=clustering_epsilon, min_points=min_points, print_progress=print_progress
        )
    )

    max_label = labels.max()
    logger.debug(f"point cloud has {max_label + 1} clusters")
    all_cluster_indices = []
    # DBScan returns label==-1 for all points that appear to be noise
    # This will be ignored
    for val in range(0, labels.max() + 1):
        cluster_indices = np.where(labels == val)[0]
        all_cluster_indices.append(cluster_indices)

    return all_cluster_indices


# %% PointCloudClusterExtractor parameters


@dataclass(kw_only=True)
class PointCloudClusterExtractorParameters(AnnotatorParameters):
    """Parameters for configuring cluster extraction."""

    clustering_minimum_point_count: int = 90
    """Minimum points for DBSCAN cluster"""

    minimum_cluster_point_count: int = 1000
    """Minimum total points for valid cluster"""

    minimum_on_plane_point_count: int = 90
    """Minimum points above plane"""

    clustering_epsilon: float = 0.04
    """DBSCAN epsilon parameter (density threshold)"""


# %% PointCloudClusterExtractor descriptor


@dataclass(kw_only=True)
class PointCloudClusterExtractorDescriptor(
    AnnotatorDescriptor[PointCloudClusterExtractorParameters]
):
    """Declarative configuration of :class:`PointCloudClusterExtractor`."""

    parameters: PointCloudClusterExtractorParameters = field(
        default_factory=PointCloudClusterExtractorParameters.from_defaults
    )
    """Effective settings initialized from application and annotator defaults."""


# %% Above-plane clustering


class ClusterGeometryLabel(StrEnum):
    """Names of the scene and search geometries displayed with the clusters."""

    SCENE_CLOUD = "Cloud"
    CLUSTER_CLOUD = "Visualization cloud PCE"
    PLANE_BOUNDING_BOX = "Plane OBB"
    PLANE_NORMAL = "Plane Normal"
    ABOVE_PLANE_BOUNDING_BOX = "On Plane OBB"


@dataclass(kw_only=True)
class AbovePlanePoints:
    """The cloud above the detected plane and its relation to the cropped scene."""

    plane_box: open3d.geometry.OrientedBoundingBox
    """Bounds and orientation fitted to the plane inliers."""

    above_plane_box: open3d.geometry.OrientedBoundingBox
    """Volume above the plane used to look for objects."""

    cloud: open3d.geometry.PointCloud
    """Points within the search volume, excluding the plane inliers."""

    outlier_indices: list[int]
    """Indices of the selected points in the cloud with plane inliers removed."""

    outlier_cloud: open3d.geometry.PointCloud
    """Cropped scene with the plane inliers removed."""


@dataclass(kw_only=True)
class PointCloudClustering:
    """Find clusters above the detected plane and project them onto the camera image."""

    parameters: PointCloudClusterExtractorParameters
    """Density and point-count thresholds for finding objects."""

    def select_points(
        self, *, plane_model: Plane, cloud: open3d.geometry.PointCloud
    ) -> AbovePlanePoints:
        """
        Select non-plane points inside the search volume above the plane.

        :param plane_model: Support plane with inlier indices into the supplied cloud.
        :param cloud: Point cloud used to fit the support plane.
        :raises PointCloudTooSmallForClustering: The volume contains too few points.
        """
        plane_cloud = cloud.select_by_index(plane_model.inliers)

        outlier_cloud = cloud.select_by_index(plane_model.inliers, invert=True)
        plane_obb = plane_cloud.get_oriented_bounding_box()
        if not isinstance(plane_obb, open3d.geometry.OrientedBoundingBox):
            raise InvalidAnalysisData(
                expected_type=open3d.geometry.OrientedBoundingBox,
                actual_type=type(plane_obb),
            )

        # Orient the plane normal toward the camera before placing the search box.
        plane_normal = np.matmul(np.array([0, 0, 1]), plane_obb.R)
        if np.dot(plane_obb.center, plane_normal) > 0:
            rotation = R.from_euler("x", np.radians(180)).as_matrix()
            new_obb_rotation = np.matmul(plane_obb.R, rotation)
            plane_obb.R = new_obb_rotation

        above_plane_obb = open3d.geometry.OrientedBoundingBox()
        above_plane_obb.extent = np.array(
            [plane_obb.extent[0], plane_obb.extent[1], 0.8]
        )

        on_plane_obb = place_bounding_box_on_target(above_plane_obb, plane_obb)
        on_plane_cloud = outlier_cloud.crop(on_plane_obb)
        on_plane_cloud_indices = on_plane_obb.get_point_indices_within_bounding_box(
            outlier_cloud.points
        )
        if not isinstance(on_plane_cloud, open3d.geometry.PointCloud):
            raise InvalidAnalysisData(
                expected_type=open3d.geometry.PointCloud,
                actual_type=type(on_plane_cloud),
            )
        on_plane_point_count = len(on_plane_cloud.points)
        if on_plane_point_count < self.parameters.minimum_on_plane_point_count:
            raise PointCloudTooSmallForClustering(
                point_count=on_plane_point_count,
                minimum_point_count=(self.parameters.minimum_on_plane_point_count),
                context="above-plane point cloud clustering",
            )

        return AbovePlanePoints(
            plane_box=plane_obb,
            above_plane_box=on_plane_obb,
            cloud=on_plane_cloud,
            outlier_indices=on_plane_cloud_indices,
            outlier_cloud=outlier_cloud,
        )

    def extract(
        self,
        *,
        cas: CAS,
        get_output: Callable[[], AnnotatorOutputStruct],
        annotation_source: str,
    ) -> bool:
        """
        Record object hypotheses and prepare cluster geometry and image overlays.

        :param cas: CAS containing the plane and receiving object hypotheses.
        :param get_output: Supplies the visualization destination when clusters are available.
        :param annotation_source: Annotator name recorded on the object hypotheses.
        :return: Whether any clusters met the configured point-count threshold.
        :raises PlaneModelMissing: No plane was annotated in the CAS.
        :raises PointCloudTooSmallForClustering: The volume contains too few points.
        """
        cloud = cas.get(view_name=CASViews.CLOUD)
        color_to_depth_ratio = cas.color_to_depth_ratio
        pointcloud_camera_model = cas.pointcloud_camera_model

        color = cas.get(view_name=CASViews.COLOR_IMAGE)
        height, width = color.shape[:2]
        vis_mask = np.zeros((height, width), np.uint8)
        plane_models = cas.filter_annotations_by_type(type_to_include=Plane)
        if not plane_models:
            raise PlaneModelMissing(context="point cloud clustering")

        above_plane = self.select_points(plane_model=plane_models[0], cloud=cloud)

        # Cluster the points above the plane to get a list of point indices for each cluster
        all_cluster_indices = cluster_points(
            input_cloud=above_plane.cloud,
            clustering_epsilon=self.parameters.clustering_epsilon,
            min_points=self.parameters.clustering_minimum_point_count,
        )

        cmap = plt.get_cmap("tab20")
        all_vis_clouds = []
        object_hypotheses = []
        cluster_idx = 0
        for cluster_indices in all_cluster_indices:
            if len(cluster_indices) < self.parameters.minimum_cluster_point_count:
                logger.debug(
                    f"Skipping cluster {cluster_idx} with {len(cluster_indices)} points"
                )
                continue

            cluster_indices_in_outlier_cloud = np.take(
                above_plane.outlier_indices, cluster_indices
            )
            cluster_cloud = above_plane.outlier_cloud.select_by_index(
                list(cluster_indices_in_outlier_cloud)
            )
            visualized_cluster = copy.deepcopy(cluster_cloud)
            visualized_cluster.paint_uniform_color(
                cmap.colors[cluster_idx % len(cmap.colors)]
            )
            all_vis_clouds.append(visualized_cluster)

            logger.debug(
                f"Extracted cluster {cluster_idx} with {len(cluster_cloud.points)} points"
            )

            # Add each cluster to CAS
            object_hypothesis = ObjectHypothesis()
            object_hypothesis.source = annotation_source
            object_hypothesis.points = cluster_cloud
            object_hypothesis.point_indices = [cluster_indices_in_outlier_cloud]

            object_hypothesis.id = str(cluster_idx)
            object_hypothesis.roi, full_mask_cluster = (
                generate_roi_with_mask_from_points(
                    image_height=height,
                    image_width=width,
                    pointcloud_camera_model=pointcloud_camera_model,
                    cloud=cluster_cloud,
                    color_to_depth_ratio=color_to_depth_ratio,
                )
            )
            # Add the image pixel belonging to the cluster to the mask containing all found objects
            vis_mask[full_mask_cluster == 255] = 255

            cas.annotations.append(object_hypothesis)
            object_hypotheses.append(object_hypothesis)
            cluster_idx += 1

        if len(object_hypotheses) == 0:
            logger.warning("No Clusters have been found.")
            return False

        visualization_cloud = concatenate_clouds(all_vis_clouds)

        plane_normal = open3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
        t = get_transform_matrix(above_plane.plane_box.R, above_plane.plane_box.center)
        plane_normal.transform(t)

        output = get_output()
        output.set_geometries(
            geometries=[
                {
                    "name": ClusterGeometryLabel.CLUSTER_CLOUD.value,
                    "geometry": visualization_cloud,
                },
                {
                    "name": ClusterGeometryLabel.PLANE_BOUNDING_BOX.value,
                    "geometry": above_plane.plane_box,
                },
                {
                    "name": ClusterGeometryLabel.PLANE_NORMAL.value,
                    "geometry": plane_normal,
                },
                {
                    "name": ClusterGeometryLabel.ABOVE_PLANE_BOUNDING_BOX.value,
                    "geometry": above_plane.above_plane_box,
                },
                {"name": ClusterGeometryLabel.SCENE_CLOUD.value, "geometry": cloud},
            ],
        )

        vis_mask = cv2.dilate(vis_mask, DILATION_KERNEL, iterations=1)
        # make mask a 3 channel mask in order to make it work with addWeighted
        mask3d = np.stack((vis_mask, vis_mask, vis_mask), axis=2)

        # Overlay the mask with the input RGB image
        visualization_img = cv2.addWeighted(color, 0.5, mask3d, 0.5, 0)
        draw_bounding_boxes_from_object_hypotheses(
            visualization_img,
            object_hypotheses,
            lambda object_hypothesis: (
                f"ROI-{object_hypothesis.id}({len(object_hypothesis.points.points)})"
            ),
        )

        output.set_image(img=visualization_img)
        return True


# %% PointCloudClusterExtractor annotator


@dataclass(kw_only=True, eq=False)
class PointCloudClusterExtractor(
    ThreadedAnnotator[PointCloudClusterExtractorDescriptor]
):
    """Annotate clusters above the detected :class:`Plane` as object hypotheses."""

    def points_and_indices_from_plane(
        self, *, plane_model: Plane, cloud: open3d.geometry.PointCloud
    ) -> tuple[
        open3d.geometry.OrientedBoundingBox,
        open3d.geometry.OrientedBoundingBox,
        open3d.geometry.PointCloud,
        list[int],
        open3d.geometry.PointCloud,
    ]:
        """
        Return the plane box, search volume, selected points, indices and outliers.

        :param plane_model: Support plane with inlier indices into the supplied cloud.
        :param cloud: Point cloud used to fit the support plane.
        """
        points = PointCloudClustering(
            parameters=self.descriptor.parameters
        ).select_points(plane_model=plane_model, cloud=cloud)
        return (
            points.plane_box,
            points.above_plane_box,
            points.cloud,
            points.outlier_indices,
            points.outlier_cloud,
        )

    @catch_and_raise_to_blackboard
    def compute(self) -> Status:
        """Record tabletop clusters at :meth:`ThreadedAnnotator.compute`."""
        start_timer = default_timer()
        logger.info("Point cloud cluster extraction start")
        extracted = PointCloudClustering(parameters=self.descriptor.parameters).extract(
            cas=self.get_cas(),
            get_output=self.get_annotator_output_struct,
            annotation_source=self.get_class_name(),
        )
        self.feedback_message = (
            f"Processing took {(default_timer() - start_timer):.4f}s"
        )
        if not extracted:
            return Status.FAILURE
        logger.info("Point cloud cluster extraction done")
        return Status.SUCCESS


# %% NaivePointCloudClusterExtractor parameters


@dataclass(kw_only=True)
class NaivePointCloudClusterExtractorParameters(AnnotatorParameters):
    """Parameters for configuring cluster extraction."""

    clustering_minimum_point_count: int = 90
    """Minimum points for DBSCAN cluster"""

    minimum_cluster_point_count: int = 1000
    """Minimum total points for valid cluster"""

    minimum_on_plane_point_count: int = 90
    """Minimum points above plane"""

    clustering_epsilon: float = 0.04
    """DBSCAN epsilon parameter (density threshold)"""


# %% NaivePointCloudClusterExtractor descriptor


@dataclass(kw_only=True)
class NaivePointCloudClusterExtractorDescriptor(
    AnnotatorDescriptor[NaivePointCloudClusterExtractorParameters]
):
    """Declarative configuration of :class:`NaivePointCloudClusterExtractor`."""

    parameters: NaivePointCloudClusterExtractorParameters = field(
        default_factory=NaivePointCloudClusterExtractorParameters.from_defaults
    )
    """Effective settings initialized from application and annotator defaults."""


# %% NaivePointCloudClusterExtractor annotator


@dataclass(kw_only=True, eq=False)
class NaivePointCloudClusterExtractor(
    ThreadedAnnotator[NaivePointCloudClusterExtractorDescriptor]
):
    """
    Annotator for object detection. Simply takes an input cloud and clusters it.

    .. note::
       Unlike PointCloudClusterExtractor, this does not require a plane model.
    """

    @catch_and_raise_to_blackboard
    def compute(self) -> Status:
        """
        Process point cloud to detect and annotate object clusters.

        The method:

        * Clusters points directly using DBSCAN
        * Creates ObjectHypothesis annotations for each cluster
        * Generates ROIs and masks for visualization
        * Visualizes clusters with unique colors

        :return: SUCCESS if clusters found, FAILURE if no clusters or errors
        :raises PointCloudCameraModelMissing: If the CAS lacks the point cloud camera model
        :raises EmptyPointCloud: If the input cloud is empty
        """
        start_timer = default_timer()
        cloud = self.get_cas().get(view_name=CASViews.CLOUD)
        color_to_depth_ratio = self.get_cas().color_to_depth_ratio
        pointcloud_camera_model = self.get_cas().pointcloud_camera_model

        color = self.get_cas().get(view_name=CASViews.COLOR_IMAGE)
        height, width, d = color.shape
        vis_mask = np.zeros((height, width), np.uint8)

        if len(cloud.points) == 0:
            self.feedback_message = "Input cloud is empty - Can't compute clustering"
            raise EmptyPointCloud(context="point cloud clustering")

        # Cluster the points above the plane to get a list of point indices for each cluster
        all_cluster_indices = cluster_points(
            input_cloud=cloud,
            clustering_epsilon=self.descriptor.parameters.clustering_epsilon,
            min_points=self.descriptor.parameters.clustering_minimum_point_count,
        )

        cmap = plt.get_cmap("tab20")
        clusters = {}
        all_vis_clouds = []
        object_hypotheses = []
        cluster_idx = 0
        for cluster_indices in all_cluster_indices:
            if (
                len(cluster_indices)
                < self.descriptor.parameters.minimum_cluster_point_count
            ):
                self.rk_logger.debug(
                    f"Skipping cluster {cluster_idx} with {len(cluster_indices)} points"
                )
                continue

            cluster_cloud = cloud.select_by_index(list(cluster_indices))

            clusters[cluster_idx] = {
                "cloud": cluster_cloud,
                "vis_cloud": copy.deepcopy(cluster_cloud),
            }

            clusters[cluster_idx]["vis_cloud"].paint_uniform_color(
                cmap.colors[(cluster_idx % 20)]
            )  # limit to 0-19 range due to map size
            all_vis_clouds.append(clusters[cluster_idx]["vis_cloud"])

            logger.debug(
                f"Extracted cluster {cluster_idx} with {len(cluster_cloud.points)} points"
            )

            # Add each cluster to CAS
            object_hypothesis = ObjectHypothesis()
            object_hypothesis.source = self.get_class_name()
            object_hypothesis.points = cluster_cloud
            object_hypothesis.point_indices = [cluster_indices]

            object_hypothesis.id = str(cluster_idx)
            object_hypothesis.roi, full_mask_cluster = (
                generate_roi_with_mask_from_points(
                    image_height=height,
                    image_width=width,
                    pointcloud_camera_model=pointcloud_camera_model,
                    cloud=cluster_cloud,
                    color_to_depth_ratio=color_to_depth_ratio,
                )
            )
            # Add the image pixel belonging to the cluster to the mask containing all found objects
            vis_mask[full_mask_cluster == 255] = 255

            self.get_cas().annotations.append(object_hypothesis)
            object_hypotheses.append(object_hypothesis)
            cluster_idx += 1

        if len(object_hypotheses) == 0:
            logger.warning("No Clusters have been found.")
            end_timer = default_timer()
            self.feedback_message = f"Processing took {(end_timer - start_timer):.4f}s"
            return Status.FAILURE

        ##### Visualization
        # 3D
        visualization_cloud = concatenate_clouds(all_vis_clouds)

        x = [
            {
                "name": ClusterGeometryLabel.CLUSTER_CLOUD.value,
                "geometry": visualization_cloud,
            },
        ]

        self.get_annotator_output_struct().set_geometries(geometries=x)

        vis_mask = cv2.dilate(vis_mask, DILATION_KERNEL, iterations=1)
        # make mask a 3-channel mask in order to make it work with addWeighted
        mask3d = np.stack((vis_mask, vis_mask, vis_mask), axis=2)

        # Overlay the mask with the input RGB image
        visualization_img = cv2.addWeighted(color, 0.5, mask3d, 0.5, 0)
        draw_bounding_boxes_from_object_hypotheses(
            visualization_img,
            object_hypotheses,
            lambda object_hypothesis: (
                f"ROI-{object_hypothesis.id}({len(object_hypothesis.points.points)})"
            ),
        )

        self.get_annotator_output_struct().set_image(img=visualization_img)

        end_timer = default_timer()
        self.feedback_message = f"Processing took {(end_timer - start_timer):.4f}s"
        logger.info("Point cloud cluster extraction stop")
        return Status.SUCCESS
