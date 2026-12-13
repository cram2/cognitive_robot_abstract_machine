"""
Exercise the native visualization handoff and viewer controls.
"""

from __future__ import annotations

# %% Imports

from contextlib import ExitStack
from dataclasses import dataclass, field
from unittest.mock import Mock

import numpy as np
import pytest
from cramph.data_types import LifeCycleValue, ObservationStateValue
from typing_extensions import TYPE_CHECKING, Callable

from open3d.geometry import PointCloud, TriangleMesh
from open3d.utility import Vector3dVector
from open3d.visualization.rendering import MaterialRecord
from robokudo.annotators.outputs import AnnotatorOutputStruct
from robokudo.cas import CAS, CASViews
from robokudo.io.camera_interface import CameraInterface
from robokudo.scripts.statechart_main import MainOption, parse_options
from robokudo.statechart import nodes as statechart_nodes
from robokudo.statechart.nodes import (
    AnnotatorNode,
    CameraReaderNode,
    PerceptionPipeline,
    ThreadedAnnotatorInvocation,
    ThreadedAnnotatorNode,
)
from robokudo.statechart.runner import (
    StatechartEngine,
    compile_perception_engine,
)
from robokudo.statechart.visual_nodes import RequestRedraw
from robokudo.statechart.visualization import (
    AnnotatorVisualizationSnapshot,
    KeyInput,
    PerceptionVisualizationContext,
)
from robokudo.vis import statechart_viewers
from robokudo.vis.statechart_viewers import (
    PipelineView,
    RosImageOutputs,
    StatechartViewers,
)
from semantic_digital_twin.world import World

from ..dataset.camera_mimics import CameraName
from ._annotator_mimics import AnnotatorRecordingItsCAS, SwitchSetByTheTest

if TYPE_CHECKING:
    from collections.abc import Iterator

    from cramph.executor import StatechartExecutor
    from rclpy.node import Node

# %% Native chart fixture


@dataclass(kw_only=True)
class CameraProvidingAnImage(CameraInterface):
    """
    Provide one reproducible image on each camera read.
    """

    def has_new_data(self) -> bool:
        """
        Always report that an image is ready.
        """
        return True

    def set_data(self, *, cas: CAS, world: World) -> bool:
        """
        Set a color image with nonzero pixels.
        """
        cas.set_ref(
            view_name=CASViews.COLOR_IMAGE,
            value=np.full((24, 32, 3), 50, dtype=np.uint8),
        )
        return True


@dataclass(eq=False, repr=False, kw_only=True)
class DisplaysCameraImage(AnnotatorNode):
    """
    Make the acquired image and a point available through the normal annotator base.
    """

    alternate_color: bool = False
    """
    Whether a keyboard event selected the alternate color order.
    """

    def annotate(self, *, cas: CAS) -> bool:
        output = self.get_annotator_output_struct()
        image = cas.get(view_name=CASViews.COLOR_IMAGE)
        output.set_image(img=image[:, :, ::-1] if self.alternate_color else image)
        cloud = PointCloud()
        cloud.points = Vector3dVector([[1.0, 0.0, 1.0]])
        output.set_geometries(geometries=[cloud])
        return True

    def key_callback(self, *, key: int) -> None:
        """
        Select the alternate color order on startup of the next pass.
        """
        if key == ord("2"):
            self.alternate_color = True


def create_visualization_test_engine() -> StatechartEngine:
    """
    Provide an image source and repeat the same annotator to exercise view names.
    """
    camera_name = CameraName.CAMERA_OF_THE_TEST
    return StatechartEngine(
        pipeline=PerceptionPipeline(
            camera_name=camera_name,
            nodes=[CameraReaderNode(), DisplaysCameraImage(), DisplaysCameraImage()],
        ),
        cameras={camera_name: CameraProvidingAnImage()},
    )


@pytest.fixture
def engine() -> StatechartEngine:
    """Provide an uncompiled engine so tests can configure its graph."""
    return create_visualization_test_engine()


@pytest.fixture
def visualization() -> PerceptionVisualizationContext:
    """Share the publication and input context with the desktop fixture."""
    return PerceptionVisualizationContext()


@pytest.fixture
def compile_chart(
    *, engine: StatechartEngine, visualization: PerceptionVisualizationContext
) -> Iterator[Callable[..., StatechartExecutor]]:
    """Compile the configured test chart and register its executor cleanup."""
    with ExitStack() as cleanup:

        def compile_executor(*, continuous: bool = True) -> StatechartExecutor:
            """Compile using the selected repeat policy."""
            executor = compile_perception_engine(
                world=World(),
                engine=engine,
                visualization=visualization,
                continuous=continuous,
            )
            cleanup.callback(executor.finish_run)
            return executor

        yield compile_executor


@pytest.fixture
def desktop_viewers(
    visualization: PerceptionVisualizationContext,
    node: Node,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[StatechartViewers]:
    """
    Run the real viewer service and ROS publishers with mocked OpenCV windows.
    """
    for operation in ("namedWindow", "setMouseCallback", "imshow", "destroyWindow"):
        monkeypatch.setattr(statechart_viewers.cv2, operation, lambda *args: None)
    monkeypatch.setattr(statechart_viewers.cv2, "waitKeyEx", lambda duration: -1)
    viewers = StatechartViewers(
        visualization=visualization,
        ros_images=RosImageOutputs(node=node),
        enable_open3d=False,
    )
    yield viewers
    viewers.close()


def tick_to_publication(
    *,
    executor: StatechartExecutor,
    visualization: PerceptionVisualizationContext,
    run_number: int = 1,
) -> None:
    """
    Advance the executor until one pipeline has published the requested run.
    """
    for _ in range(20):
        executor.tick()
        if any(
            snapshot.run_number == run_number for snapshot in visualization.snapshots
        ):
            return
    pytest.fail("The executor did not publish the requested run.")


# %% Single-pass execution


@pytest.mark.parametrize(
    ("annotation_succeeds", "outcome"),
    [(True, LifeCycleValue.SUCCEEDED), (False, LifeCycleValue.FAILED)],
)
def test_executor_ends_a_single_pass_at_the_pipeline_outcome(
    *, annotation_succeeds: bool, outcome: LifeCycleValue
) -> None:
    """The generic run loop publishes the final state and stops at one pass."""
    visualization = PerceptionVisualizationContext()
    engine = create_visualization_test_engine()
    engine.pipeline.nodes.append(
        AnnotatorRecordingItsCAS(annotation_succeeds=annotation_succeeds)
    )
    executor = compile_perception_engine(
        world=World(), engine=engine, visualization=visualization, once=True
    )

    executor.tick_until_end(timeout=20)

    assert engine.pipeline.life_cycle_state == outcome
    (publication,) = visualization.snapshots
    assert publication.run_number == 1
    assert publication.last_run_failed == (outcome == LifeCycleValue.FAILED)


@pytest.mark.parametrize("once", [False, True])
def test_executor_ends_on_shutdown_while_waiting_for_a_frame(
    *, monkeypatch: pytest.MonkeyPatch, once: bool
) -> None:
    """A shutdown request can end the generic loop while acquisition is waiting."""
    visualization = PerceptionVisualizationContext()
    engine = create_visualization_test_engine()
    camera = engine.cameras[engine.pipeline.camera_name]
    monkeypatch.setattr(camera, "has_new_data", lambda: False)
    stop_requested = Mock(return_value=False)
    executor = compile_perception_engine(
        world=World(),
        engine=engine,
        visualization=visualization,
        once=once,
        tick_rate=100,
        stop_requested=stop_requested,
    )
    assert engine.pipeline.life_cycle_state == LifeCycleValue.RUNNING

    stop_requested.return_value = True
    executor.tick_until_end(timeout=20)

    assert executor.statechart.is_ended()
    assert engine.pipeline.life_cycle_state == LifeCycleValue.INTERRUPTED
    assert visualization.snapshots == ()


@pytest.mark.parametrize("continuous", [False, True])
def test_shutdown_takes_precedence_over_a_queued_restart(
    *,
    continuous: bool,
    engine: StatechartEngine,
    visualization: PerceptionVisualizationContext,
) -> None:
    """A shutdown between passes preserves the previous outcome and snapshot."""
    stop_requested = Mock(return_value=False)
    executor = compile_perception_engine(
        world=World(),
        engine=engine,
        visualization=visualization,
        tick_rate=100,
        continuous=continuous,
        stop_requested=stop_requested,
    )
    tick_to_publication(executor=executor, visualization=visualization)
    (publication,) = visualization.snapshots
    visualization.request_trigger(pipeline_view_name=publication.pipeline_view_name)
    stop_requested.return_value = True

    executor.tick_until_end(timeout=20)

    assert executor.statechart.is_ended()
    assert engine.pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert visualization.snapshots == (publication,)


# %% Snapshot handoff


def test_an_annotator_can_publish_visualization_through_its_base_class(
    compile_chart: Callable[..., StatechartExecutor],
    engine: StatechartEngine,
    visualization: PerceptionVisualizationContext,
) -> None:
    """
    An ordinary annotator exposes its visualization under its inferred name.
    """
    annotator = DisplaysCameraImage()
    engine.pipeline.nodes[1:] = [annotator]
    executor = compile_chart()
    tick_to_publication(executor=executor, visualization=visualization)

    (snapshot,) = visualization.snapshots
    (annotator_snapshot,) = snapshot.visualizations
    assert annotator_snapshot.name == type(annotator).__name__


@pytest.mark.parametrize("arguments", [[], [MainOption.CONTINUOUS]])
def test_continuous_mode_remains_available_under_both_invocations(
    compile_chart: Callable[..., StatechartExecutor],
    visualization: PerceptionVisualizationContext,
    arguments: list[str],
) -> None:
    """
    The CLI automatically starts a second pass without input.
    """
    executor = compile_chart(continuous=parse_options(arguments=arguments).continuous)
    tick_to_publication(executor=executor, visualization=visualization, run_number=2)

    (snapshot,) = visualization.snapshots
    assert snapshot.run_number == 2


def test_manual_mode_waits_for_a_trigger_after_the_first_pass(
    compile_chart: Callable[..., StatechartExecutor],
    engine: StatechartEngine,
    visualization: PerceptionVisualizationContext,
) -> None:
    """
    Manual mode leaves the first result visible until the user reruns the entry.
    """
    executor = compile_chart(
        continuous=parse_options(arguments=[MainOption.MANUAL]).continuous
    )
    tick_to_publication(executor=executor, visualization=visualization)
    (first,) = visualization.snapshots

    for _ in range(10):
        executor.tick()

    assert visualization.snapshots == (first,)
    assert engine.pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
    visualization.request_trigger(pipeline_view_name=first.pipeline_view_name)
    tick_to_publication(executor=executor, visualization=visualization, run_number=2)


def test_a_successful_pipeline_publishes_detached_outputs(
    compile_chart: Callable[..., StatechartExecutor],
    engine: StatechartEngine,
    visualization: PerceptionVisualizationContext,
) -> None:
    """
    Changing working images or geometry cannot alter what is displayed.
    """
    executor = compile_chart()
    tick_to_publication(executor=executor, visualization=visualization)
    (snapshot,) = visualization.snapshots
    annotator_snapshot, *_ = snapshot.visualizations
    source = engine.pipeline.nodes[1].get_annotator_output_struct()
    expected_pixels = source.image.copy()
    expected_points = np.asarray(source.geometries[0].points).copy()

    source.image.fill(0)
    np.asarray(source.geometries[0].points).fill(0)

    np.testing.assert_array_equal(annotator_snapshot.image, expected_pixels)
    np.testing.assert_array_equal(
        np.asarray(annotator_snapshot.geometries[0].points), expected_points
    )
    assert not annotator_snapshot.image.flags.writeable


def test_snapshot_preserves_material_and_detaches_mesh() -> None:
    """
    A drawable keeps its Open3D material while its mesh is captured independently.
    """
    mesh = TriangleMesh.create_box()
    expected_vertices = np.asarray(mesh.vertices).copy()
    material = MaterialRecord()
    material.shader = "defaultLit"
    drawable = {"name": "box", "geometry": mesh, "material": material}
    output = AnnotatorOutputStruct()
    output.set_geometries(geometries=[drawable])

    snapshot = AnnotatorVisualizationSnapshot.capture(
        annotator_view_name="mesh", name="Mesh annotator", output=output
    )
    (published_drawable,) = snapshot.geometries
    drawable["name"] = "changed"
    np.asarray(mesh.vertices).fill(0)

    assert published_drawable["name"] == "box"
    assert published_drawable["material"] is material
    np.testing.assert_array_equal(
        np.asarray(published_drawable["geometry"].vertices), expected_vertices
    )


def test_explicit_redraw_publishes_a_nested_pipeline_before_the_entry_finishes(
    compile_chart: Callable[..., StatechartExecutor],
    engine: StatechartEngine,
    visualization: PerceptionVisualizationContext,
) -> None:
    """
    A nested pipeline can publish a preview while its own entry is still running.
    """
    entry = engine.pipeline
    nested = create_visualization_test_engine().pipeline
    nested.nodes.extend([RequestRedraw(), SwitchSetByTheTest()])
    entry.nodes.append(nested)
    executor = compile_chart()

    tick_to_publication(executor=executor, visualization=visualization)

    (snapshot,) = visualization.snapshots
    names = visualization.pipelines
    assert snapshot.pipeline_view_name == names[nested].pipeline_view_name
    assert names[nested].pipeline_view_name != names[entry].pipeline_view_name
    assert nested.life_cycle_state == LifeCycleValue.RUNNING


def test_a_key_for_a_displayed_run_is_discarded_after_restart(
    compile_chart: Callable[..., StatechartExecutor],
    engine: StatechartEngine,
    visualization: PerceptionVisualizationContext,
) -> None:
    """
    Events arriving from a previous snapshot do not reach the current annotator.
    """
    executor = compile_chart()
    tick_to_publication(executor=executor, visualization=visualization)
    (first,) = visualization.snapshots
    stage = engine.pipeline.nodes[1]
    previous_mode = stage.alternate_color

    visualization.request_trigger(pipeline_view_name=first.pipeline_view_name)
    tick_to_publication(
        executor=executor, visualization=visualization, run_number=first.run_number + 1
    )
    visualization.queue_input(
        snapshot=first,
        annotator_view_name=first.visualizations[0].annotator_view_name,
        event=KeyInput(key=ord("2")),
    )
    executor.tick()

    assert stage.alternate_color == previous_mode


# %% Worker handoff


@dataclass(kw_only=True)
class DeferredThread:
    """
    Let the test choose when work passes from the daemon thread into its annotator.
    """

    target: Callable[..., None]
    """
    The work captured at launch.
    """

    kwargs: dict[str, ThreadedAnnotatorInvocation]
    """
    The invocation passed to the thread at launch.
    """

    name: str
    """
    The name assigned to the thread.
    """

    daemon: bool
    """
    Whether this worker leaves process shutdown to the main thread.
    """

    running: bool = field(default=False, init=False)
    """
    Whether this simulated thread has started and still has work to do.
    """

    def start(self) -> None:
        """
        Hold the thread before it enters the annotator.
        """
        self.running = True

    def is_alive(self) -> bool:
        """
        Report whether this thread is waiting to run its target.
        """
        return self.running

    def complete(self) -> None:
        """
        Finish this invocation in the order chosen by the test.
        """
        self.target(**self.kwargs)
        self.running = False


@dataclass(eq=False, repr=False, kw_only=True)
class ReportsFrameNumber(ThreadedAnnotatorNode):
    """
    Write the captured CAS number to the output for inspection.
    """

    frames: list[CAS] = field(default_factory=list)
    """
    CAS instances this stage received across invocations.
    """

    def annotate(self, *, cas: CAS) -> bool:
        self.frames.append(cas)
        self.get_annotator_output_struct().set_image(
            img=np.full((2, 2), cas.cas_id, dtype=np.uint8)
        )
        return True


def test_delayed_worker_keeps_its_original_cas_and_output(
    compile_chart: Callable[..., StatechartExecutor],
    engine: StatechartEngine,
    visualization: PerceptionVisualizationContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A superseded worker can enter after restart without affecting publication.
    """
    threads: list[DeferredThread] = []

    def defer_thread(
        *,
        target: Callable[..., None],
        kwargs: dict[str, ThreadedAnnotatorInvocation],
        name: str,
        daemon: bool,
    ) -> DeferredThread:
        """
        Capture a worker before allowing its annotator to run.
        """
        thread = DeferredThread(target=target, kwargs=kwargs, name=name, daemon=daemon)
        threads.append(thread)
        return thread

    monkeypatch.setattr(statechart_nodes, "Thread", defer_thread)
    pipeline = engine.pipeline
    stage = ReportsFrameNumber()
    pipeline.nodes[1:] = [stage]
    executor = compile_chart()
    for _ in range(20):
        executor.tick()
        if threads:
            break
    first_frame = pipeline.cas

    executor.statechart.request_reset(node=pipeline)
    for _ in range(20):
        executor.tick()
        if len(threads) == 2:
            break
    second_frame = pipeline.cas
    earlier, later = threads
    later.complete()
    earlier.complete()
    tick_to_publication(executor=executor, visualization=visualization, run_number=2)

    assert stage.frames == [second_frame, first_frame]
    (snapshot,) = visualization.snapshots
    np.testing.assert_array_equal(
        snapshot.visualizations[0].image,
        np.full((2, 2), second_frame.cas_id, dtype=np.uint8),
    )


# %% Viewer selection and ROS images


def test_desktop_viewers_open_before_a_camera_delivers_its_first_frame(
    compile_chart: Callable[..., StatechartExecutor],
    engine: StatechartEngine,
    visualization: PerceptionVisualizationContext,
    desktop_viewers: StatechartViewers,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Keep the same desktop windows when a waiting pipeline publishes its first image.
    """
    open_image_window = Mock()
    open_geometry_window = Mock()
    publish_image = Mock()
    monkeypatch.setattr(statechart_viewers.cv2, "namedWindow", open_image_window)
    monkeypatch.setattr(statechart_viewers, "Viewer3D", open_geometry_window)
    monkeypatch.setattr(statechart_viewers, "Application", Mock())
    monkeypatch.setattr(desktop_viewers.ros_images, "publish", publish_image)
    desktop_viewers.enable_open3d = True
    executor = compile_chart()
    pipeline_name = visualization.pipelines[engine.pipeline].pipeline_view_name
    window_title = f"RoboKudo/{pipeline_name}"

    desktop_viewers.pump()

    assert visualization.snapshots == ()
    open_image_window.assert_called_once_with(window_title)
    open_geometry_window.assert_called_once_with(f"{window_title}_3D")
    publish_image.assert_not_called()

    tick_to_publication(executor=executor, visualization=visualization)
    desktop_viewers.pump()

    assert open_image_window.call_count == open_geometry_window.call_count == 1
    assert publish_image.call_count == 1 + len(
        visualization.snapshots[0].visualizations
    )


@dataclass(kw_only=True)
class DisplayCalls:
    """Capture desktop drawing without a display server."""

    image: Mock = field(default_factory=Mock)
    """Last images submitted to OpenCV."""

    text: Mock = field(default_factory=Mock)
    """Labels drawn onto images before display."""

    geometry: Mock = field(default_factory=Mock)
    """Geometry submitted to the Open3D viewer."""


@pytest.fixture
def display_calls(
    *, desktop_viewers: StatechartViewers, monkeypatch: pytest.MonkeyPatch
) -> DisplayCalls:
    """Record the rendering calls from the real viewer service."""
    calls = DisplayCalls()
    monkeypatch.setattr(statechart_viewers.cv2, "imshow", calls.image)
    monkeypatch.setattr(statechart_viewers.cv2, "putText", calls.text)
    monkeypatch.setattr(
        statechart_viewers,
        "Viewer3D",
        Mock(return_value=Mock(update_cloud=calls.geometry)),
    )
    monkeypatch.setattr(statechart_viewers, "Application", Mock())
    desktop_viewers.enable_open3d = True
    return calls


def tick_to_pipeline_outcome(
    *,
    executor: StatechartExecutor,
    pipeline: PerceptionPipeline,
    outcome: LifeCycleValue,
) -> None:
    """Advance the executor until the pipeline reaches the expected outcome."""
    for _ in range(20):
        executor.tick()
        if pipeline.life_cycle_state == outcome:
            return
    assert pipeline.life_cycle_state == outcome


def test_a_first_pass_failure_redraws_an_already_blank_view(
    *,
    compile_chart: Callable[..., StatechartExecutor],
    engine: StatechartEngine,
    desktop_viewers: StatechartViewers,
    display_calls: DisplayCalls,
) -> None:
    """The first failure replaces the waiting image even without earlier output."""
    pipeline = engine.pipeline
    pipeline.nodes.append(AnnotatorRecordingItsCAS(annotation_succeeds=False))
    executor = compile_chart(continuous=False)
    desktop_viewers.pump()
    assert [call.args[1] for call in display_calls.text.call_args_list] == [
        "Waiting for perception output"
    ]
    display_calls.text.reset_mock()
    display_calls.image.reset_mock()

    tick_to_pipeline_outcome(
        executor=executor, pipeline=pipeline, outcome=LifeCycleValue.FAILED
    )
    desktop_viewers.pump()

    assert [call.args[1] for call in display_calls.text.call_args_list] == [
        "Waiting for perception output",
        "Last pipeline run failed.",
    ]
    assert display_calls.image.call_count == 1
    display_calls.geometry.assert_not_called()


def test_a_failed_pass_clears_the_view_until_the_next_pass_succeeds(
    *,
    compile_chart: Callable[..., StatechartExecutor],
    engine: StatechartEngine,
    visualization: PerceptionVisualizationContext,
    desktop_viewers: StatechartViewers,
    display_calls: DisplayCalls,
) -> None:
    """Clear the last result on failure and hold the message through a retry preview."""
    pipeline = engine.pipeline
    result = AnnotatorRecordingItsCAS()
    gate = SwitchSetByTheTest(observation=ObservationStateValue.TRUE)
    preview = RequestRedraw()
    pipeline.nodes.extend((result, preview, gate))
    executor = compile_chart(continuous=False)
    tick_to_pipeline_outcome(
        executor=executor, pipeline=pipeline, outcome=LifeCycleValue.SUCCEEDED
    )
    (first_publication,) = visualization.snapshots
    desktop_viewers.pump()
    first_image = display_calls.image.call_args.args[1].copy()
    first_label = display_calls.text.call_args.args[1]
    (first_geometry,) = display_calls.geometry.call_args.kwargs["geometries"]

    result.annotation_succeeds = False
    visualization.request_trigger(
        pipeline_view_name=first_publication.pipeline_view_name
    )
    tick_to_pipeline_outcome(
        executor=executor, pipeline=pipeline, outcome=LifeCycleValue.FAILED
    )
    desktop_viewers.pump()
    display_calls.geometry.assert_called_with(geometries=[])
    assert display_calls.text.call_args.args[1] == "Last pipeline run failed."
    failure_image = display_calls.image.call_args.args[1]
    assert not failure_image.any()

    display_calls.image.reset_mock()
    display_calls.geometry.reset_mock()
    display_calls.text.reset_mock()
    result.annotation_succeeds = True
    gate.observation = ObservationStateValue.FALSE
    visualization.request_trigger(
        pipeline_view_name=first_publication.pipeline_view_name
    )
    for _ in range(20):
        executor.tick()
        if preview.life_cycle_state == LifeCycleValue.SUCCEEDED:
            break
    assert preview.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert pipeline.life_cycle_state == LifeCycleValue.RUNNING
    desktop_viewers.pump()
    display_calls.image.assert_not_called()
    display_calls.geometry.assert_not_called()

    gate.observation = ObservationStateValue.TRUE
    tick_to_publication(executor=executor, visualization=visualization, run_number=3)
    assert pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
    desktop_viewers.pump()
    np.testing.assert_array_equal(display_calls.image.call_args.args[1], first_image)
    assert [call.args[1] for call in display_calls.text.call_args_list] == [first_label]
    (recovered_geometry,) = display_calls.geometry.call_args.kwargs["geometries"]
    np.testing.assert_array_equal(
        np.asarray(recovered_geometry.points), np.asarray(first_geometry.points)
    )


def test_selection_follows_the_annotator_across_publications(
    compile_chart: Callable[..., StatechartExecutor],
    visualization: PerceptionVisualizationContext,
) -> None:
    """
    A viewer keeps the selected annotator when the same pipeline publishes again.
    """
    executor = compile_chart()
    tick_to_publication(executor=executor, visualization=visualization)
    (snapshot,) = visualization.snapshots
    view = PipelineView(snapshot=snapshot)
    view.select_relative_annotator(offset=1)
    assert view.selected_visualization is snapshot.visualizations[1]
    visualization.request_trigger(pipeline_view_name=snapshot.pipeline_view_name)
    tick_to_publication(
        executor=executor,
        visualization=visualization,
        run_number=snapshot.run_number + 1,
    )
    (next_snapshot,) = visualization.snapshots

    view.update_snapshot(snapshot=next_snapshot)

    assert view.selected_visualization is next_snapshot.visualizations[1]


def test_viewer_publishes_selected_and_raw_ros_image_topics(
    compile_chart: Callable[..., StatechartExecutor],
    visualization: PerceptionVisualizationContext,
    node: Node,
    desktop_viewers: StatechartViewers,
) -> None:
    """
    The actual ROS publishers expose both views without requiring a display.
    """
    executor = compile_chart()
    tick_to_publication(executor=executor, visualization=visualization)
    (snapshot,) = visualization.snapshots
    expected_topics = {f"/{snapshot.pipeline_view_name}/output_image"} | {
        f"/{snapshot.pipeline_view_name}/{visualization.annotator_view_name}/output_image"
        for visualization in snapshot.visualizations
    }
    desktop_viewers.pump()

    image_topics = {
        name
        for name, types in node.get_topic_names_and_types()
        if "sensor_msgs/msg/Image" in types
    }
    assert image_topics & expected_topics == expected_topics


def test_key_is_delivered_to_the_annotator_in_the_focused_pipeline(
    compile_chart: Callable[..., StatechartExecutor],
    engine: StatechartEngine,
    visualization: PerceptionVisualizationContext,
    desktop_viewers: StatechartViewers,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    An annotator key from one window does not reach a same-named annotator elsewhere.
    """
    entry = engine.pipeline
    nested = create_visualization_test_engine().pipeline
    entry.nodes.append(nested)
    executor = compile_chart()
    for _ in range(20):
        executor.tick()
        if entry.life_cycle_state.is_terminal:
            break
    owned_output = visualization.pipelines[nested]
    desktop_viewers.window_focus = lambda: f"RoboKudo/{owned_output.pipeline_view_name}"
    monkeypatch.setattr(statechart_viewers.cv2, "waitKeyEx", lambda duration: ord("2"))

    desktop_viewers.pump()
    executor.tick()

    assert (entry.nodes[1].alternate_color, nested.nodes[1].alternate_color) == (
        False,
        True,
    )
