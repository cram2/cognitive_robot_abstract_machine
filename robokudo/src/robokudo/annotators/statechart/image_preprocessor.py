"""
Reconstruct a colored point cloud from a calibrated depth acquisition.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING

from robokudo.annotators.image_preprocessor import (
    ImageViewKey,
    ImagePreprocessorAnnotator as LegacyImagePreprocessorAnnotator,
    ImagePreprocessorParameters,
    RGBDPointCloudBuilder,
)
from robokudo.statechart.nodes import AnnotatorNode, AnnotatorVisualizationBuffer

if TYPE_CHECKING:
    from robokudo.cas import CAS

# %% Image preprocessor


@dataclass(eq=False, repr=False, kw_only=True)
class ImagePreprocessorAnnotator(AnnotatorNode):
    """
    Reconstruct geometry from depth and show either of the source images.
    """

    parameters: ImagePreprocessorParameters = field(
        default_factory=ImagePreprocessorParameters.from_defaults
    )
    """
    Settings for constructing the cloud in camera coordinates.
    """

    display_mode: LegacyImagePreprocessorAnnotator.ViewMode = (
        LegacyImagePreprocessorAnnotator.ViewMode.COLOR
    )
    """
    Which source image the next frame publishes alongside the point cloud.
    """

    def key_callback(self, *, key: int) -> None:
        """
        Extend :meth:`AnnotatorNode.key_callback` with color and depth selection.
        """
        self.display_mode = self.display_mode.select_for_key(key=key)

    def accepts_key_across_runs(self, *, key: int) -> bool:
        """
        Extend :meth:`AnnotatorNode.accepts_key_across_runs` for image selection keys.
        """
        return key in (ImageViewKey.COLOR, ImageViewKey.DEPTH)

    def annotate(
        self, *, cas: CAS, visualization_buffer: AnnotatorVisualizationBuffer
    ) -> bool:
        frame = RGBDPointCloudBuilder(
            depth_truncation=self.parameters.depth_truncation
        ).populate_cas(cas=cas)
        output = visualization_buffer.get_or_create_output()
        output.set_image(
            img=(
                frame.depth
                if self.display_mode is LegacyImagePreprocessorAnnotator.ViewMode.DEPTH
                else frame.color
            )
        )
        output.set_geometries(geometries=frame.cloud)
        return True
