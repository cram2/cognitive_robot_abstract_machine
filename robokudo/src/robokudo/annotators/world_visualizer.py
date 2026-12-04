"""
World visualization for RoboKudo.

This annotator visualizes predefined objects and regions from a world descriptor.
"""

# %% Imports
from __future__ import annotations

from dataclasses import dataclass, field
from timeit import default_timer

import numpy as np
import open3d
import py_trees

from semantic_digital_twin.world_description.world_entity import Body, Region

import robokudo.annotators.core
import robokudo.utils.annotator_helper
import robokudo.utils.error_handling
import robokudo.utils.o3d_helper
from robokudo.cas import CASViews
from robokudo.datastructures.annotator_descriptor import AnnotatorDescriptor
from robokudo.datastructures.annotator_parameters import AnnotatorParameters
from robokudo.utils.region import region_obb_in_camera_coordinates
from robokudo.world_descriptor import PredefinedObject

# %% WorldVisualizer parameters


@dataclass(kw_only=True)
class WorldVisualizerParameters(AnnotatorParameters):
    """Settings specific to this annotation operation."""

    visualize_objects: bool = True
    """Whether predefined object bounds are drawn in camera coordinates."""

    visualize_regions: bool = True
    """Whether semantic region bounds are drawn in camera coordinates."""


# %% WorldVisualizer descriptor


@dataclass(kw_only=True)
class WorldVisualizerDescriptor(AnnotatorDescriptor[WorldVisualizerParameters]):
    """Declarative configuration of :class:`WorldVisualizer`."""

    parameters: WorldVisualizerParameters = field(
        default_factory=WorldVisualizerParameters.from_defaults
    )
    """Effective settings initialized from application and annotator defaults."""


# %% WorldVisualizer annotator


@dataclass(kw_only=True, eq=False)
class WorldVisualizer(
    robokudo.annotators.core.ThreadedAnnotator[WorldVisualizerDescriptor]
):
    """
    Visualize predefined objects and regions from the shared world.
    """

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
        bb = shape_collection.bounding_box_collection_in_frame(
            reference_frame=body
        ).bounding_box()
        return np.array([bb.scale.x, bb.scale.y, bb.scale.z], dtype=float)

    @robokudo.utils.error_handling.catch_and_raise_to_blackboard
    def compute(self) -> py_trees.common.Status:
        """
        Visualize the bounding boxes of the world's bodies together with the point
        cloud.

        Overrides :meth:`ThreadedAnnotator.compute`.
        """
        start_timer = default_timer()
        cloud = self.get_cas().get(view_name=CASViews.CLOUD)

        try:
            world_to_camera_transform = (
                robokudo.utils.annotator_helper.get_world_to_camera_transform_matrix(
                    self.get_cas()
                )
            )
        except KeyError as err:
            self.rk_logger.warning(
                f"Couldn't find viewpoint in the common analysis structure: {err}"
            )
            return py_trees.common.Status.FAILURE

        visualized_geometries = []

        if self.descriptor.parameters.visualize_objects:
            predefined_objects = self.world.get_semantic_annotations_by_type(
                semantic_annotation_type=PredefinedObject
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
            regions = self.world.get_kinematic_structure_entity_by_type(
                entity_type=Region
            )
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
