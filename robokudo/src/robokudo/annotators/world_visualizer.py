"""
World visualization for RoboKudo.

This annotator visualizes predefined objects and regions from a world descriptor.
"""

from __future__ import annotations

import logging
from timeit import default_timer

import numpy as np
import open3d
import py_trees
from semantic_digital_twin.world_description.world_entity import Body, Region

import robokudo.annotators.core
import robokudo.utils.annotator_helper
import robokudo.utils.error_handling
import robokudo.utils.o3d_helper
from robokudo.common_analysis_structure import CommonAnalysisStructureViews
from robokudo.utils.region import region_obb_in_camera_coordinates
from robokudo.world_descriptor import PredefinedObject

logger = logging.getLogger(__name__)


class WorldVisualizer(robokudo.annotators.core.ThreadedAnnotator):
    """
    Visualize predefined objects and regions from the shared world.
    """

    class Descriptor(robokudo.annotators.core.BaseAnnotator.Descriptor):
        class Parameters:
            def __init__(self) -> None:
                self.visualize_objects: bool = True
                self.visualize_regions: bool = True

        parameters = Parameters()

    def __init__(
        self,
        name: str = "WorldVisualizer",
        descriptor: WorldVisualizer.Descriptor | None = None,
    ) -> None:
        super().__init__(name=name, descriptor=descriptor)

    @staticmethod
    def _body_size(*, body: Body) -> np.ndarray | None:
        """
        :return: The extent of the bounding box around the collision shapes of *body*,
            or
            around its visual shapes if it has no collision shapes, or ``None`` if it
            has
            neither.
        """
        shape_collection = (
            body.collision
            if body.collision is not None and len(body.collision) > 0
            else body.visual
        )
        if shape_collection is None or len(shape_collection) == 0:
            return None
        bb = shape_collection.as_bounding_box_collection_in_frame(body).bounding_box()
        return np.array([bb.scale.x, bb.scale.y, bb.scale.z], dtype=float)

    @robokudo.utils.error_handling.catch_and_raise_to_blackboard
    def compute(self) -> py_trees.common.Status:
        """
        Visualize the bounding boxes of the world's bodies together with the point
        cloud.

        Overrides :meth:`ThreadedAnnotator.compute`.
        """
        start_timer = default_timer()
        cloud = self.get_common_analysis_structure().get(
            view_name=CommonAnalysisStructureViews.CLOUD
        )

        try:
            world_to_camera_transform = (
                robokudo.utils.annotator_helper.get_world_to_camera_transform_matrix(
                    self.get_common_analysis_structure()
                )
            )
        except KeyError as err:
            logger.warning(
                f"Couldn't find viewpoint in the common analysis structure: {err}"
            )
            return py_trees.common.Status.FAILURE

        visualized_geometries = []

        if self.descriptor.parameters.visualize_objects:
            predefined_objects = self.world.get_semantic_annotations_by_type(
                PredefinedObject
            )
            for predefined_object in predefined_objects:
                body = predefined_object.body
                if body is None:
                    continue
                size = self._body_size(body=body)
                if size is None:
                    continue
                world_T_body = body.global_pose.to_np()
                camera_T_body = world_to_camera_transform @ world_T_body
                obb = robokudo.utils.o3d_helper.create_oriented_bounding_box(
                    size, camera_T_body
                )
                visualized_geometries.append({"name": str(body.name), "geometry": obb})

        if self.descriptor.parameters.visualize_regions:
            regions = self.world.get_kinematic_structure_entity_by_type(Region)
            for region in regions:
                obb = region_obb_in_camera_coordinates(
                    self.world, region, world_to_camera_transform
                )
                visualized_geometries.append(
                    {"name": str(region.name), "geometry": obb}
                )

        visualized_geometries.append({"name": "cloud", "geometry": cloud})

        world_frame = open3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
        visualized_geometries.append(
            {
                "name": "world_frame",
                "geometry": world_frame.transform(world_to_camera_transform),
            }
        )

        self.get_annotator_output_struct().set_geometries(
            geometries=visualized_geometries
        )

        end_timer = default_timer()
        self.feedback_message = f"Processing took {(end_timer - start_timer):.4f}s"
        return py_trees.common.Status.SUCCESS
