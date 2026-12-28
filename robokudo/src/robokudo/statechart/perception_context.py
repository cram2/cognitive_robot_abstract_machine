"""
Context extensions for the cameras, pipeline CAS instances, and viewers of a RoboKudo
statechart.
"""

from __future__ import annotations

# %% Imports

import re
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass, field, replace

from cramph.context import ContextExtension
from cramph.data_types import LifeCycleValue
from typing_extensions import TYPE_CHECKING

from robokudo.cas import CAS
from robokudo.statechart.exceptions import NoCasInPipeline, UnknownCamera
from robokudo.statechart.visualization import AnnotatorInput, PipelineOutput

if TYPE_CHECKING:
    from robokudo.annotators.outputs import AnnotatorOutputStruct
    from robokudo.io.camera_interface import CameraInterface
    from robokudo.statechart.nodes import AnnotatorNode, PerceptionPipeline
    from robokudo.statechart.visualization import KeyInput, MouseInput, PipelineSnapshot

# %% perception context


@dataclass(kw_only=True)
class PerceptionContext(ContextExtension):
    """
    Holds the cameras the perception pipelines of a statechart read and the CAS of each
    pipeline, which its camera reader replaces with one filled from a new camera frame.
    A pipeline holds no CAS until its camera reader read the first frame.

    .. note:: The camera interfaces and the CAS live in the process that ticks the
        statechart and are never serialized with it; a pipeline only names its camera.
    """

    camera_interfaces: dict[str, CameraInterface] = field(default_factory=dict)
    """
    The interface of every camera the pipelines can read, under the camera's name.
    """

    _camera_cleanup: ExitStack = field(
        default_factory=ExitStack, init=False, repr=False
    )
    """
    Cleanup for cameras created by the analysis engine during this session.
    """

    _cas_by_pipeline: dict[PerceptionPipeline, CAS] = field(
        default_factory=dict, init=False
    )
    """
    The CAS of every pipeline that holds one.
    """

    cas_count: int = field(default=0, init=False)
    """
    How many CAS :meth:`replace_cas` gave a pipeline; the latest one has this as its id.
    """

    def find_cas(self, *, pipeline: PerceptionPipeline) -> CAS:
        """
        :param pipeline: The pipeline whose CAS is asked for.
        :return: The CAS of `pipeline`.
        :raises NoCasInPipeline: If `pipeline` holds no CAS yet.
        """
        if pipeline not in self._cas_by_pipeline:
            raise NoCasInPipeline(pipeline_name=pipeline.name)
        return self._cas_by_pipeline[pipeline]

    def replace_cas(self, *, pipeline: PerceptionPipeline, cas: CAS) -> None:
        """
        Replace the CAS of `pipeline` with `cas`, giving `cas` the next id.

        A node that still works on the CAS it took before keeps working on that one.

        :param pipeline: The pipeline whose camera reader filled `cas`.
        :param cas: The new CAS, filled from a new camera frame.
        """
        self.cas_count += 1
        cas.cas_id = self.cas_count
        self._cas_by_pipeline[pipeline] = cas

    def drop_cas(self, *, pipeline: PerceptionPipeline) -> None:
        """
        Forget the CAS of `pipeline`, so it holds none until its camera reader reads the
        next frame.

        :param pipeline: The pipeline whose CAS is dropped.
        """
        self._cas_by_pipeline.pop(pipeline, None)

    def register_camera(self, *, camera_name: str, camera: CameraInterface) -> None:
        """
        Take ownership of a camera until the session closes.

        :param camera_name: Name used by the pipelines that read this camera.
        :param camera: Newly created interface to close even if startup fails.
        """
        self._camera_cleanup.callback(camera.close)
        self.camera_interfaces[camera_name] = camera

    def close_cameras(self) -> None:
        """
        Release registered cameras and clear the session's camera lookup.
        """
        self.camera_interfaces.clear()
        self._camera_cleanup.close()

    def find_camera_interface(self, *, camera_name: str) -> CameraInterface:
        """
        :param camera_name: The name the camera is held under.
        :return: The interface of the camera named `camera_name`.
        :raises UnknownCamera: If this context holds no camera of that name.
        """
        if camera_name not in self.camera_interfaces:
            raise UnknownCamera(
                camera_name=camera_name,
                known_camera_names=tuple(self.camera_interfaces),
            )
        return self.camera_interfaces[camera_name]


# %% Visualization context


@dataclass(kw_only=True)
class PerceptionVisualizationContext(ContextExtension):
    """
    Connects each pipeline's visualization buffers to the desktop and ROS viewers.

    It retains the latest snapshot per pipeline and queues input for the tick thread.
    """

    pipelines: dict[PerceptionPipeline, PipelineOutput] = field(default_factory=dict)
    """
    Registered pipelines and their current working state.
    """

    publishes_snapshots: bool = True
    """
    Whether to capture visualization snapshots at redraw boundaries.
    """

    capture_geometries: bool = True
    """
    Skip copying point clouds and meshes when only ROS images are needed.
    """

    _pipeline_view_names: set[str] = field(default_factory=set, init=False)
    """
    Names already assigned during this session.
    """

    _inputs: deque[AnnotatorInput] = field(default_factory=deque, init=False)
    """
    Input queued for delivery before the next tick.
    """

    _triggers: set[str] = field(default_factory=set, init=False)
    """
    Pipelines the viewer asked to run again.
    """

    @property
    def snapshots(self) -> tuple[PipelineSnapshot, ...]:
        """
        Latest published output of each pipeline with a redraw.
        """
        return tuple(
            pipeline.snapshot
            for pipeline in self.pipelines.values()
            if pipeline.snapshot is not None
        )

    @property
    def viewer_outputs(self) -> dict[str, PipelineSnapshot | None]:
        """
        Pipelines with annotators and their latest publications, if any.
        """
        return {
            output.pipeline_view_name: output.snapshot
            for output in self.pipelines.values()
            if output.has_annotators
        }

    @staticmethod
    def reserve_view_name(*, name: str, used: set[str]) -> str:
        """
        Allocate a view name that can also be used as a ROS topic component.

        :param name: Requested display name before ROS topic normalization.
        :param used: Session names to avoid and extend with the allocated name.
        """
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
        """
        Register newly compiled nodes and retire views for removed nodes.

        :param pipelines: Pipelines present after compilation.
        :param annotators: Compiled annotators belonging to those pipelines.
        """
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

    def start_pipeline(self, *, pipeline: PerceptionPipeline) -> None:
        """
        Begin collecting a fresh visualization while keeping the previous snapshot
        visible.

        :param pipeline: Pipeline starting a new pass.
        """
        self.pipelines[pipeline].start_run()

    def finish_pipeline(self, *, pipeline: PerceptionPipeline) -> None:
        """
        Publish completed passes and invalidate input after failure or interruption.

        :param pipeline: Pipeline whose terminal state determines the final redraw.
        """
        outcome = pipeline.life_cycle_state
        if outcome != LifeCycleValue.SUCCEEDED:
            self.reset_pipeline(pipeline=pipeline)
        if outcome in (LifeCycleValue.SUCCEEDED, LifeCycleValue.FAILED):
            self.request_redraw(pipeline=pipeline)

    def reset_pipeline(self, *, pipeline: PerceptionPipeline) -> None:
        """
        Stop accepting input for the previous pass.

        :param pipeline: Pipeline being reset before its next start.
        """
        self.pipelines[pipeline].accepts_input = False

    def request_redraw(self, *, pipeline: PerceptionPipeline) -> None:
        """
        Schedule publication after the current tick settles.

        :param pipeline: Pipeline whose current outputs should be captured.
        """
        self.pipelines[pipeline].redraw_requested = True

    def store_annotator_visualization(
        self,
        *,
        pipeline: PerceptionPipeline,
        annotator: AnnotatorNode,
        buffer: AnnotatorOutputStruct,
    ) -> None:
        """
        Keep the annotator's completed visualization until the next redraw.

        :param pipeline: Pipeline that owns the current pass.
        :param annotator: Source of the drawing and target of subsequent input.
        :param buffer: Completed image and geometry for the next snapshot.
        """
        output = self.pipelines[pipeline]
        if annotator not in output.annotator_view_names:
            output.annotator_view_names[annotator] = self.reserve_view_name(
                name=annotator.name, used=output.reserved_annotator_view_names
            )
        output.buffers[annotator] = buffer

    def publish_pending(self) -> None:
        """
        Publish requested redraws, keeping a failed view until a retry succeeds.
        """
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
            output.publish(
                failed=outcome == LifeCycleValue.FAILED,
                capture_geometries=self.capture_geometries,
            )

    def queue_input(
        self,
        *,
        snapshot: PipelineSnapshot,
        annotator_view_name: str,
        event: KeyInput | MouseInput,
    ) -> None:
        """
        Remember the exact displayed target of an annotator event.

        :param snapshot: Publication visible when the event occurred.
        :param annotator_view_name: Selected annotator within that publication.
        :param event: Keyboard or mouse input to deliver before the next tick.
        """
        self._inputs.append(
            AnnotatorInput(
                run_number=snapshot.run_number,
                pipeline_view_name=snapshot.pipeline_view_name,
                annotator_view_name=annotator_view_name,
                event=event,
            )
        )

    def deliver_inputs(self) -> None:
        """
        Deliver pending input before statechart code runs again.
        """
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
        """
        Queue a request for the selected pipeline to run again.

        :param pipeline_view_name: View from which the user requested another pass.
        """
        self._triggers.add(pipeline_view_name)

    def take_triggers(self) -> set[str]:
        """
        Consume trigger requests at the beginning of a tick.
        """
        triggers, self._triggers = self._triggers, set()
        return triggers
