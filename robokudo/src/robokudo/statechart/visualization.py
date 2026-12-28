"""Run-local annotator buffers, published snapshots, and viewer input."""

from __future__ import annotations

# %% Imports

from copy import deepcopy
from dataclasses import dataclass, field
from types import MappingProxyType

from open3d.visualization.rendering import MaterialRecord
from typing_extensions import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    from numpy.typing import NDArray
    from open3d.geometry import Geometry

    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.statechart.nodes import AnnotatorNode

# %% Published data


@dataclass(frozen=True, eq=False, kw_only=True)
class AnnotatorVisualizationSnapshot:
    """An annotator's image and geometry captured when a pipeline requests a redraw.
    Viewers can keep this data while the next run produces new visualization."""

    annotator_view_name: str
    """The annotator's unique view name within this pipeline."""

    name: str
    """Annotator label displayed in the viewer."""

    image: NDArray[np.generic]
    """Read-only pixels in the original color order and depth."""

    geometries: tuple[Geometry | Mapping[str, Any], ...]
    """Detached geometries with read-only drawable mappings.

    Open3D material records are shared as read-only handles. Publish a new
    material record to change the rendering settings.
    """

    @classmethod
    def capture(
        cls,
        *,
        annotator_view_name: str,
        name: str,
        output: AnnotatorOutputStruct,
        capture_geometries: bool = True,
    ) -> AnnotatorVisualizationSnapshot:
        """
        Capture an annotator's image and geometry for publication.

        :param annotator_view_name: Stable selection name within the pipeline.
        :param name: Display label of the source annotator.
        :param output: Completed drawing to detach from the running pipeline.
        :param capture_geometries: Include detached 3D drawings alongside the image.
        """
        pixels = output.image.copy()
        pixels.setflags(write=False)
        geometries = output.geometries if capture_geometries else []
        if not isinstance(geometries, list):
            geometries = [geometries]
        return cls(
            annotator_view_name=annotator_view_name,
            name=name,
            image=pixels,
            geometries=tuple(
                cls._capture_drawable(drawable=geometry)
                if isinstance(geometry, dict)
                else deepcopy(geometry)
                for geometry in geometries
                if geometry is not None
            ),
        )

    @staticmethod
    def _capture_drawable(*, drawable: dict[str, Any]) -> Mapping[str, Any]:
        """
        Detach a drawable while retaining its Open3D rendering material.

        :param drawable: Open3D drawing specification, including any material.
        """
        material = drawable.get("material")
        # Open3D material records do not support Python's copy protocol.
        memo = {id(material): material} if isinstance(material, MaterialRecord) else {}
        return MappingProxyType(deepcopy(drawable, memo=memo))


@dataclass(frozen=True, kw_only=True)
class PipelineSnapshot:
    """
    One publication of the visualizations produced by a pipeline's annotators.
    """

    pipeline_view_name: str
    """Name reserved for this pipeline's view for the lifetime of the session."""

    run_number: int
    """The run that produced these outputs."""

    visualizations: tuple[AnnotatorVisualizationSnapshot, ...]
    """Viewer data in the order the annotators provided it."""

    last_run_failed: bool = False
    """Whether this publication clears the display after a failed run."""


# %% Viewer input


@dataclass(frozen=True, kw_only=True)
class KeyInput:
    """A viewer key intended for the selected annotator."""

    key: int
    """The OpenCV key code."""


@dataclass(frozen=True, kw_only=True)
class MouseInput:
    """An interaction with an annotator's displayed image."""

    event: int
    """The OpenCV mouse event."""

    x: int
    """Horizontal coordinate in the image window."""

    y: int
    """Vertical coordinate in the image window."""

    flags: int
    """Modifier and mouse button flags."""

    param: Any = None
    """User data supplied by the backend, if any."""


@dataclass(frozen=True, kw_only=True)
class AnnotatorInput:
    """An input addressed to an annotator on the displayed run."""

    run_number: int
    """Run that supplied the displayed snapshot."""

    pipeline_view_name: str
    """Pipeline view name from the displayed snapshot."""

    annotator_view_name: str
    """Annotator view name from the displayed snapshot."""

    event: KeyInput | MouseInput
    """Callback payload."""


# %% Pipeline working state


@dataclass(kw_only=True)
class PipelineOutput:
    """
    Holds the current run's viewer buffers and the last snapshot shown on screen.
    The snapshot stays available while a new run builds its own visualization.
    """

    pipeline_view_name: str
    """Name reserved for this pipeline's windows and visualization publications."""

    has_annotators: bool = False
    """Whether the compiled pipeline has any annotators that can publish visualization."""

    run_number: int = 0
    """Number of times the pipeline started."""

    accepts_input: bool = False
    """Whether input can still be applied to this run."""

    annotator_view_names: dict[AnnotatorNode, str] = field(default_factory=dict)
    """Stable annotator view names across runs."""

    reserved_annotator_view_names: set[str] = field(default_factory=set)
    """Names allocated over the lifetime of this pipeline's view."""

    buffers: dict[AnnotatorNode, AnnotatorOutputStruct] = field(default_factory=dict)
    """Writable outputs belonging to the current run."""

    snapshot: PipelineSnapshot | None = None
    """Most recently published outputs, retained until a new redraw."""

    redraw_requested: bool = False
    """Whether the next settled tick should publish."""

    def start_run(self) -> None:
        """Start with fresh buffers while retaining the last published output."""
        self.run_number += 1
        self.accepts_input = True
        self.buffers.clear()
        self.redraw_requested = False

    def publish(self, *, failed: bool = False, capture_geometries: bool = True) -> None:
        """
        Publish the current output or an empty snapshot for a failed run.

        :param failed: Whether to clear previous results and display the failure notice.
        :param capture_geometries: Include 3D drawings in each annotator snapshot.
        """
        self.snapshot = PipelineSnapshot(
            pipeline_view_name=self.pipeline_view_name,
            run_number=self.run_number,
            last_run_failed=failed,
            visualizations=()
            if failed
            else tuple(
                AnnotatorVisualizationSnapshot.capture(
                    annotator_view_name=self.annotator_view_names[annotator],
                    name=annotator.name,
                    output=output,
                    capture_geometries=capture_geometries,
                )
                for annotator, output in self.buffers.items()
            ),
        )
        self.redraw_requested = False

    def deliver_input(self, *, addressed: AnnotatorInput) -> None:
        """
        Deliver input for the displayed run or a key the annotator accepts across runs.

        :param addressed: Event tagged with the displayed run and selected annotator.
        """
        if not self.accepts_input:
            return
        annotator = next(
            (
                annotator
                for annotator, annotator_view_name in self.annotator_view_names.items()
                if annotator_view_name == addressed.annotator_view_name
            ),
            None,
        )
        if annotator is None:
            return
        event = addressed.event
        if isinstance(event, KeyInput):
            if (
                addressed.run_number == self.run_number
                or annotator.accepts_key_across_runs(key=event.key)
            ):
                annotator.key_callback(key=event.key)
            return
        if addressed.run_number == self.run_number:
            annotator.mouse_callback(event=event)
