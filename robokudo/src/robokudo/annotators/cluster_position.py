"""
3D position estimation for object hypotheses.

This module provides an annotator for:

* Calculating 3D positions for object hypotheses
* Supporting different analysis scopes
* Computing centroids from point clouds
* Generating visualization markers

The module uses:

* Point cloud centroid computation
* Covariance analysis
* Open3D visualization tools
* Flexible annotation types

.. note::
   Can analyze either ObjectHypothesis or CloudAnnotation data.
"""

# %% imports

from __future__ import annotations

import logging
from timeit import default_timer

import open3d
from py_trees.common import Status

from robokudo.annotators.core import BaseAnnotator
from robokudo.common_analysis_structure import (
    CommonAnalysisStructure,
    CommonAnalysisStructureViews,
)
from robokudo.types import annotation, scene

logger = logging.getLogger(__name__)

# %% position estimation


class ClusterPositionAnnotator(BaseAnnotator):
    """
    3D position estimation for object hypotheses.

    This annotator:

    * Calculates 3D positions from point clouds
    * Supports multiple analysis scopes
    * Computes centroids
    * Creates position annotations
    * Generates visualization markers

    .. note::
       Can process either ObjectHypothesis or CloudAnnotation data.
    """

    class Descriptor(BaseAnnotator.Descriptor):
        """
        Configuration descriptor for position estimation.
        """

        class Parameters:
            """
            Parameters for configuring position estimation.
            """

            def __init__(self) -> None:
                self.analysis_scope: type = scene.ObjectHypothesis
                """
                Type of data to perform position estimation on(e.g. ObjectHypothesis or
                CloudAnnotation)
                """
                self.visualizer_point_radius: float = 0.04
                """
                Radius of centroid sphere markers in meters.
                """

    def __init__(
        self,
        name: str = "ClusterPositionAnnotator",
        descriptor: ClusterPositionAnnotator.Descriptor | None = None,
    ) -> None:
        """
        Initialize the position estimator.

        :param name: Name of this annotator instance
        :param descriptor: Configuration descriptor
        """
        super().__init__(name, descriptor)
        logger.debug("%s.__init__()" % self.__class__.__name__)

    def update(self) -> Status:
        """
        Annotate and visualize centroids of nonempty object point clouds.

        :return: SUCCESS after processing.
        """
        start_timer = default_timer()

        cloud = self.get_common_analysis_structure().get(
            view_name=CommonAnalysisStructureViews.CLOUD
        )
        centroids_to_visualize: list[open3d.geometry.TriangleMesh] = []

        object_hypotheses = (
            self.get_common_analysis_structure().filter_annotations_by_type(
                type_to_include=scene.ObjectHypothesis
            )
        )

        for object_hypothesis in object_hypotheses:
            if object_hypothesis.points is None:
                continue

            if self.descriptor.parameters.analysis_scope == annotation.CloudAnnotation:
                cloud_annotations: list[annotation.CloudAnnotation] = (
                    CommonAnalysisStructure.filter_by_type(
                        type_to_include=annotation.CloudAnnotation,
                        input_list=object_hypothesis.annotations,
                    )
                )
                if len(cloud_annotations) == 0:
                    logger.warning(
                        "CloudAnnotation mode, but no CloudAnnotation found on object"
                    )
                    continue

                cluster_cloud = cloud_annotations[0].points
            else:
                cluster_cloud = object_hypothesis.points
            if not cluster_cloud.has_points():
                continue

            centroid = cluster_cloud.get_center()

            position = self.position_annotation_from_centroid(centroid=centroid)
            object_hypothesis.annotations.append(position)

            self.add_centroid_to_visualization(
                centroid=centroid, centroids_to_visualize=centroids_to_visualize
            )

        # Visualization
        visualization_geometries = [
            {"name": "Cloud", "geometry": cloud},
        ]
        visualization_geometries.extend(centroids_to_visualize)

        self.get_annotator_output_struct().set_geometries(
            geometries=visualization_geometries
        )

        end_timer = default_timer()
        self.feedback_message = f"Processing took {(end_timer - start_timer):.4f}s"
        return Status.SUCCESS

    def position_annotation_from_centroid(
        self, *, centroid: list[float]
    ) -> annotation.PositionAnnotation:
        """
        Create position annotation from centroid.

        :param centroid: 3D centroid coordinates
        :return: Position annotation with centroid as translation
        """
        position = annotation.PositionAnnotation()
        position.source = self.get_class_name()
        position.translation = centroid
        return position

    def add_centroid_to_visualization(
        self,
        *,
        centroid: list[float],
        centroids_to_visualize: list[open3d.geometry.TriangleMesh],
    ) -> None:
        """
        Add centroid visualization marker.

        Creates a colored sphere at the centroid position.

        :param centroid: 3D centroid coordinates
        :param centroids_to_visualize: List to append visualization marker to
        """
        centroid_sphere = open3d.geometry.TriangleMesh.create_sphere(
            radius=self.descriptor.parameters.visualizer_point_radius
        )  # in meters
        centroid_sphere.paint_uniform_color([255, 0, 0])
        centroid_sphere.translate(centroid)
        centroids_to_visualize.append(centroid_sphere)
