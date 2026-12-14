"""
Crop the CAS point cloud and show the retained points on the color image.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.pointcloud_crop import PointCloudCrop, PointcloudCropParameters
from robokudo.cas import CASViews
from robokudo.statechart.nodes import AnnotatorNode, AnnotatorVisualizationBuffer

if TYPE_CHECKING:
    from robokudo.cas import CAS

# %% Point cloud crop


@dataclass(eq=False, repr=False, kw_only=True)
class PointcloudCropAnnotator(AnnotatorNode):
    """
    Show the retained geometry and its projection over the color image.
    """

    parameters: PointcloudCropParameters = field(
        default_factory=PointcloudCropParameters.from_defaults
    )
    """
    Bounds and reference frame used to remove surrounding points.
    """

    def annotate(
        self, *, cas: CAS, visualization_buffer: AnnotatorVisualizationBuffer
    ) -> bool:
        cropped = PointCloudCrop(parameters=self.parameters).crop(
            cas=cas, color=cas.get(view_name=CASViews.COLOR_IMAGE)
        )
        output = visualization_buffer.get_or_create_output()
        output.set_image(img=cropped.overlay)
        output.set_geometries(geometries=cropped.cloud)
        return True
