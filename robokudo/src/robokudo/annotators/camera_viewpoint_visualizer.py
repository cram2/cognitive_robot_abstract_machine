"""
Camera viewpoint visualization for RoboKudo.

This module provides an annotator for visualizing camera viewpoints and reference frames
in 3D space using Open3D.
"""

# %% Imports
from __future__ import annotations

import logging

from dataclasses import dataclass

import open3d as o3d
from py_trees.common import Status

import robokudo.utils.annotator_helper
from robokudo.annotators.core import BaseAnnotator
from robokudo.cas import CASViews

logger = logging.getLogger(__name__)


@dataclass(kw_only=True, eq=False)
class CameraViewpointVisualizer(BaseAnnotator):
    """
    Annotator for visualizing camera viewpoints and reference frames.

    This annotator displays the reference frame set in the viewpoint (e.g., /map frame)
    along with the point cloud data. It creates a 3D visualization showing the
    coordinate frame and the point cloud in the same space.

    The annotator will fail if the required viewpoint transform cannot be found in the
    CAS.
    """

    def update(self) -> Status:
        """
        Update the visualization with the current viewpoint and point cloud data.

        Creates a visualization containing:

        * A coordinate frame representing the world reference frame
        * The current point cloud data

        :return: SUCCESS if visualization was created, FAILURE if camera to world transform not found
        :raises AssertionError: If viewpoint transform is of a wrong type
        """
        try:
            world_to_camera_transform = (
                robokudo.utils.annotator_helper.get_world_to_camera_transform_matrix(
                    self.get_cas()
                )
            )
        except KeyError as err:
            logger.warning(
                f"Couldn't find viewpoint in the common analysis structure: {err}"
            )
            return Status.FAILURE

        cloud = self.get_cas().get(view_name=CASViews.CLOUD)
        world_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.2)
        world_frame.transform(world_to_camera_transform)

        geometries = [
            {"name": "World frame", "geometry": world_frame},
            {"name": "Cloud", "geometry": cloud},
        ]
        self.get_annotator_output_struct().set_geometries(geometries=geometries)

        return Status.SUCCESS
