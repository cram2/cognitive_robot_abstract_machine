"""
Detect the dominant plane in a perception pipeline's cropped cloud.
"""

from __future__ import annotations

# %% Imports

import logging
from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.plane import DominantPlaneDetector, PlaneParameters
from robokudo.cas import CASViews
from robokudo.statechart.nodes import (
    AnnotatorVisualizationBuffer,
    ThreadedAnnotatorNode,
)

if TYPE_CHECKING:
    from robokudo.cas import CAS

# %% Plane annotator


@dataclass(eq=False, repr=False, kw_only=True)
class PlaneAnnotator(ThreadedAnnotatorNode):
    """
    Fit the dominant plane and publish its inliers and mesh when enabled.
    """

    parameters: PlaneParameters = field(default_factory=PlaneParameters.from_defaults)
    """
    RANSAC settings and the choice to draw the fitted plane mesh.
    """

    def annotate(
        self, *, cas: CAS, visualization_buffer: AnnotatorVisualizationBuffer
    ) -> bool:
        point_count = len(cas.get(view_name=CASViews.CLOUD).points)
        if point_count < DominantPlaneDetector.minimum_point_count:
            logging.getLogger(__name__).warning("Too few points to fit a plane.")
            return False
        DominantPlaneDetector(parameters=self.parameters).detect(
            cas=cas,
            output=(
                visualization_buffer.get_or_create_output()
                if self.parameters.visualize_plane_model
                else None
            ),
        )
        return True
