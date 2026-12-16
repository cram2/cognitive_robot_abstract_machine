"""Run-local annotator buffers, published snapshots, and viewer input."""

from __future__ import annotations

# %% Imports

import re
from collections import deque
from copy import deepcopy
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from cramph.context import ContextExtension
from cramph.data_types import LifeCycleValue
from open3d.visualization.rendering import MaterialRecord
from typing_extensions import TYPE_CHECKING, Any

from robokudo.annotators.outputs import AnnotatorOutputStruct

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    from numpy.typing import NDArray
    from open3d.geometry import Geometry

    from robokudo.statechart.nodes import AnnotatorNode, PerceptionPipeline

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
        cls, *, annotator_view_name: str, name: str, output: AnnotatorOutputStruct
    ) -> AnnotatorVisualizationSnapshot:
        """Capture an annotator's image and geometry for publication."""
        pixels = output.image.copy()
        pixels.setflags(write=False)
        geometries = output.geometries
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
        """Detach a drawable while retaining its Open3D rendering material."""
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

    def publish(self, *, failed: bool = False) -> None:
        """Publish the current output or an empty snapshot for a failed run."""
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
                )
                for annotator, output in self.buffers.items()
            ),
        )
        self.redraw_requested = False

    def deliver_input(self, *, addressed: AnnotatorInput) -> None:
        """
        Deliver input for the displayed run or a key the annotator accepts across runs.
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


# %% Context and tick integration


@dataclass(kw_only=True)
class PerceptionVisualizationContext(ContextExtension):
    """
    Connects each pipeline's visualization buffers to the desktop and ROS viewers.
    It retains the latest snapshot per pipeline and queues input for the tick thread.
    """

    pipelines: dict[PerceptionPipeline, PipelineOutput] = field(default_factory=dict)
    """Registered pipelines and their current working state."""

    publishes_snapshots: bool = True
    """Whether to capture images and geometry at redraw boundaries."""

    _pipeline_view_names: set[str] = field(default_factory=set, init=False)
    """Names already assigned during this session."""

    _inputs: deque[AnnotatorInput] = field(default_factory=deque, init=False)
    """Input queued for delivery before the next tick."""

    _triggers: set[str] = field(default_factory=set, init=False)
    """Pipelines the viewer asked to run again."""

    @property
    def snapshots(self) -> tuple[PipelineSnapshot, ...]:
        """Latest published output of each pipeline with a redraw."""
        return tuple(
            pipeline.snapshot
            for pipeline in self.pipelines.values()
            if pipeline.snapshot is not None
        )

    @property
    def viewer_outputs(self) -> dict[str, PipelineSnapshot | None]:
        """Pipelines with annotators and their latest publications, if any."""
        return {
            output.pipeline_view_name: output.snapshot
            for output in self.pipelines.values()
            if output.has_annotators
        }

    @staticmethod
    def reserve_view_name(*, name: str, used: set[str]) -> str:
        """Allocate a view name that can also be used as a ROS topic component."""
        base = re.sub(r"[^a-zA-Z0-9_]", "_", name)
        if not base or base[0].isdigit():
            base = f"node_{base}"
        candidate = base
        suffix = 2
        while candidate in used:
            candidate = f"{base}_{suffix}"
            suffix += 1
        used.add(candidate)
        return candidate

    def sync_pipelines(
        self, *, pipelines: list[PerceptionPipeline], annotators: list[AnnotatorNode]
    ) -> None:
        """Register newly compiled nodes and retire views for removed nodes."""
        self.pipelines = {
            pipeline: self.pipelines[pipeline]
            for pipeline in pipelines
            if pipeline in self.pipelines
        }
        annotators_by_pipeline: dict[PerceptionPipeline, set[AnnotatorNode]] = {}
        for annotator in annotators:
            annotators_by_pipeline.setdefault(
                annotator.find_perception_pipeline(), set()
            ).add(annotator)
        for pipeline in pipelines:
            if pipeline not in self.pipelines:
                self.pipelines[pipeline] = PipelineOutput(
                    pipeline_view_name=self.reserve_view_name(
                        name=pipeline.name, used=self._pipeline_view_names
                    )
                )
            output = self.pipelines[pipeline]
            retained = annotators_by_pipeline.get(pipeline, set())
            output.has_annotators = bool(retained)
            removed = output.annotator_view_names.keys() - retained
            for annotator in removed:
                output.buffers.pop(annotator, None)
                del output.annotator_view_names[annotator]
            if output.snapshot is not None and removed:
                remaining_names = set(output.annotator_view_names.values())
                snapshot = output.snapshot
                output.snapshot = replace(
                    snapshot,
                    visualizations=tuple(
                        visualization
                        for visualization in snapshot.visualizations
                        if visualization.annotator_view_name in remaining_names
                    ),
                )

    def store_annotator_visualization(
        self,
        *,
        pipeline: PerceptionPipeline,
        annotator: AnnotatorNode,
        buffer: AnnotatorOutputStruct,
    ) -> None:
        """Keep the annotator's completed visualization until the next redraw."""
        output = self.pipelines[pipeline]
        if annotator not in output.annotator_view_names:
            output.annotator_view_names[annotator] = self.reserve_view_name(
                name=annotator.name, used=output.reserved_annotator_view_names
            )
        output.buffers[annotator] = buffer

    def publish_pending(self) -> None:
        """Publish requested redraws, keeping a failed view until a retry succeeds."""
        if not self.publishes_snapshots:
            return
        for pipeline, output in self.pipelines.items():
            if not output.redraw_requested:
                continue
            outcome = pipeline.life_cycle_state
            if (
                output.snapshot is not None
                and output.snapshot.last_run_failed
                and outcome not in (LifeCycleValue.SUCCEEDED, LifeCycleValue.FAILED)
            ):
                output.redraw_requested = False
                continue
            output.publish(failed=outcome == LifeCycleValue.FAILED)

    def queue_input(
        self,
        *,
        snapshot: PipelineSnapshot,
        annotator_view_name: str,
        event: KeyInput | MouseInput,
    ) -> None:
        """Remember the exact displayed target of an annotator event."""
        self._inputs.append(
            AnnotatorInput(
                run_number=snapshot.run_number,
                pipeline_view_name=snapshot.pipeline_view_name,
                annotator_view_name=annotator_view_name,
                event=event,
            )
        )

    def deliver_inputs(self) -> None:
        """Deliver pending input before statechart code runs again."""
        pipelines = {
            output.pipeline_view_name: output for output in self.pipelines.values()
        }
        while self._inputs:
            addressed = self._inputs.popleft()
            if addressed.pipeline_view_name in pipelines:
                pipelines[addressed.pipeline_view_name].deliver_input(
                    addressed=addressed
                )

    def request_trigger(self, *, pipeline_view_name: str) -> None:
        """Queue a request for the selected pipeline to run again."""
        self._triggers.add(pipeline_view_name)

    def take_triggers(self) -> set[str]:
        """Consume trigger requests at the beginning of a tick."""
        triggers, self._triggers = self._triggers, set()
        return triggers
