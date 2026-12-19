"""
Extract and visualize tabletop object hypotheses in a perception pipeline.
"""

from __future__ import annotations

# %% Imports

import logging
from contextlib import suppress
from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.pointcloud_cluster_extractor import (
    PointCloudClusterExtractorParameters,
    PointCloudClustering,
)
from robokudo.exceptions import PlaneModelMissing, PointCloudTooSmallForClustering
from robokudo.statechart.nodes import ThreadedAnnotatorNode

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.cas import CAS

# %% Point cloud cluster extractor


@dataclass(eq=False, repr=False, kw_only=True)
class PointCloudClusterExtractor(ThreadedAnnotatorNode):
    """
    Find clusters above the fitted plane and publish their projected ROIs.
    """

    parameters: PointCloudClusterExtractorParameters = field(
        default_factory=PointCloudClusterExtractorParameters.from_defaults
    )
    """
    Density and point-count thresholds for finding objects.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        with suppress(PlaneModelMissing, PointCloudTooSmallForClustering):
            return PointCloudClustering(parameters=self.parameters).extract(
                cas=cas,
                get_output=lambda: visualization_output,
                annotation_source=type(self).__name__,
            )
        logging.getLogger(__name__).warning(
            "Cannot extract clusters without a plane and enough points above it."
        )
        return False
