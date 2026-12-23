"""
Output management for RoboKudo annotators.

This module provides classes for managing annotator outputs across pipelines.
It supports:

* Per-pipeline output organization
* Structured output storage
* Output type management
* Pipeline-specific output mapping
* Dynamic output initialization

The module is used for:

* Output data organization
* Pipeline result management
* Cross-pipeline data handling
* Output type safety
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

import numpy as np
from typing_extensions import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy.typing as npt
    import open3d as o3d


# %% Annotator visualization


@dataclass(kw_only=True, eq=False, repr=False)
class AnnotatorOutputStruct:
    """
    Collect one annotator's image and geometry for display.
    """

    image: npt.NDArray[np.uint8] = field(
        init=False, default_factory=lambda: np.zeros((640, 480, 3), dtype=np.uint8)
    )
    """
    Pixels to display, with a blank image available before the first write.
    """

    geometries: list[dict[str, o3d.geometry.Geometry3D]] = field(
        init=False, default_factory=list
    )
    """
    Open3D drawables for the geometry viewer.
    """

    render_next_time: bool = field(init=False, default_factory=lambda: True)
    """
    Whether the behavior-tree viewer should draw this output on its next update.
    """

    _has_visualization: bool = field(init=False, default=False)
    """
    Whether a drawing setter has been called on this output.
    """

    @property
    def has_visualization(self) -> bool:
        """
        Whether the annotator supplied an image or geometry through a setter.
        """
        return self._has_visualization

    def set_image(self, *, img: npt.NDArray[np.uint8]) -> None:
        """
        Set the image in this AnnotatorOutputStruct and instruct the GUI to render it
        next time.

        :param img: The image to be displayed on the next GUI update.
        """
        self.image = img
        self.render_next_time = True
        self._has_visualization = True

    def set_geometries(self, *, geometries: list[dict[str, Any]]) -> None:
        """
        Set the geometries in this AnnotatorOutputStruct and instruct the GUI to render
        it next time.

        :param geometries: This parameter holds the geometries to be drawn. It should
            behave like o3d.visualization.draw, which means that you can either pass a
            drawable geometry, a dict with a drawable geometry (see
            https://github.com/isl-org/Open3D/blob/73bbddc8851b1670b7e74b7cf7af969360f48
            317/examples/python/visualization/draw.py#L123 for an example) or a list of
            both.
        """
        self.geometries = geometries
        self.render_next_time = True
        self._has_visualization = True


# %% Pipeline outputs


class AnnotatorOutputs:
    """
    Container for all annotator outputs in a pipeline.

    This class manages output structures for multiple annotators within a single
    pipeline.
    """

    def __init__(self) -> None:
        """
        Initialize an empty outputs container.
        """
        self.outputs: dict[str, AnnotatorOutputStruct] = {}
        """
        Dictionary mapping annotator names to their outputs.
        """
        self.redraw = True
        """
        Whether the outputs should be redrawn on the next GUI update.
        """

    def init_annotator(self, *, annotator_name: str) -> None:
        """
        Initialize the output structure for an annotator.

        :param annotator_name: Name of the annotator
        """
        self.outputs[annotator_name] = AnnotatorOutputStruct()

    def clear_outputs(self) -> None:
        """
        Reset the output of every annotator registered so far, keeping their entries.
        """
        annotator_names = [key for key in self.outputs]
        for name in annotator_names:
            self.init_annotator(annotator_name=name)


class AnnotatorOutputPerPipelineMap:
    """
    Container for annotator outputs across multiple pipelines.

    This class manages output structures for all annotators across all pipelines in the
    system.
    """

    def __init__(self) -> None:
        """
        Initialize an empty pipeline map.
        """
        self.map: dict[str, AnnotatorOutputs] = {}
        """
        Dictionary mapping pipeline names to their annotator outputs.
        """
