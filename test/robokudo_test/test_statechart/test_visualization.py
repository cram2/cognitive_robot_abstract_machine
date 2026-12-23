"""
Exercise the native visualization handoff and viewer controls.
"""

from __future__ import annotations

# %% Imports

import threading
from contextlib import ExitStack
from dataclasses import dataclass, field
from unittest.mock import Mock

import numpy as np
import pytest
from cramph.data_types import LifeCycleValue, ObservationStateValue
from typing_extensions import TYPE_CHECKING, Callable

from sensor_msgs.msg import Image
from open3d.geometry import PointCloud, TriangleMesh
from open3d.utility import Vector3dVector
from open3d.visualization.rendering import MaterialRecord
from robokudo.annotators.outputs import AnnotatorOutputStruct
from robokudo.cas import CAS, CASViews
from robokudo.scripts.statechart_main import MainOption, parse_options
from robokudo.statechart.analysis_engine import StatechartAnalysisEngine
from robokudo.statechart.process import StatechartRoboKudo
from robokudo.statechart.executor import PerceptionExecutor
from robokudo.statechart.executor_extensions import (
    ViewerExecutorExtension,
    VisualizationExecutorExtension,
)
from robokudo.statechart.nodes import (
    AnnotatorNode,
    CameraReaderNode,
    PerceptionPipeline,
    ThreadedAnnotatorNode,
)
from robokudo.statechart.visual_nodes import RequestRedraw
from robokudo.statechart.perception_context import (
    PerceptionContext,
    PerceptionVisualizationContext,
)
from robokudo.statechart.visualization import (
    AnnotatorVisualizationSnapshot,
    KeyInput,
    MouseInput,
)
from robokudo.vis import pipeline_view_manager
from robokudo.vis.pipeline_view_manager import (
    PipelineView,
    RosImageOutputs,
    PipelineViewManager,
    ViewerKey,
)
from semantic_digital_twin.world import World

from ...cramph_test.dataset.thread_mimics import ThreadsHeldByTheTest
from ..dataset.camera_mimics import CameraDeliveringFramesOfTheTest, CameraName
from ._annotator_mimics import (
    AnnotatorRecordingItsCAS,
    SwitchSetByTheTest,
    camera_context,
    compile_perception_executor,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from cramph.context import StatechartContext
    from cramph.executor import StatechartExecutor
    from rclpy.node import Node

# %% Native chart fixture


@dataclass(eq=False, kw_only=True)
class CameraProvidingAnImage(CameraDeliveringFramesOfTheTest):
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

    draws_visualization: bool = True
    """Whether the annotation writes to its visualization output."""

    visualization_outputs: list[AnnotatorOutputStruct] = field(default_factory=list)
    """
    The visualization output of every annotation, in order.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        self.visualization_outputs.append(visualization_output)
        if not self.draws_visualization:
            return True
        image = cas.get(view_name=CASViews.COLOR_IMAGE)
        visualization_output.set_image(
            img=image[:, :, ::-1] if self.alternate_color else image
        )
        cloud = PointCloud()
        cloud.points = Vector3dVector([[1.0, 0.0, 1.0]])
        visualization_output.set_geometries(geometries=[cloud])
        return True

    def key_callback(self, *, key: int) -> None:
        """
        Select the alternate color order on startup of the next pass.
        """
        if key == ord("2"):
            self.alternate_color = True

    def accepts_key_across_runs(self, *, key: int) -> bool:
        """
        Extend :meth:`AnnotatorNode.accepts_key_across_runs` for the color order key.
        """
        return key == ord("2")


def create_visualization_pipeline() -> PerceptionPipeline:
    """Repeat one annotator to exercise distinct view names."""
    return PerceptionPipeline(
        camera_name=CameraName.CAMERA_OF_THE_TEST,
        nodes=[CameraReaderNode(), DisplaysCameraImage(), DisplaysCameraImage()],
    )


@pytest.fixture
def entry_pipeline() -> PerceptionPipeline:
    """Provide an uncompiled pipeline so tests can configure its graph."""
    return create_visualization_pipeline()


@pytest.fixture
def visualization() -> PerceptionVisualizationContext:
    """Share the publication and input context with the desktop fixture."""
    return PerceptionVisualizationContext()


@pytest.fixture
def compile_chart(
    *, entry_pipeline: PerceptionPipeline, visualization: PerceptionVisualizationContext
) -> Iterator[Callable[..., StatechartExecutor]]:
    """Compile the configured test chart and register its executor cleanup."""
    with ExitStack() as cleanup:

        def compile_executor(
            *, once: bool = False, continuous: bool = True
        ) -> StatechartExecutor:
            """Compile a chart running its pipeline once or after every run."""
            executor = compile_perception_executor(
                context=camera_context(camera=CameraProvidingAnImage()),
                pipeline=entry_pipeline,
                visualization=visualization,
                once=once,
                continuous=continuous,
            )
            cleanup.callback(executor.finish_run)
            return executor

        yield compile_executor


@pytest.fixture
def windows(monkeypatch: pytest.MonkeyPatch) -> Mock:
    """Record desktop calls while leaving image processing available."""
    desktop = Mock()
    desktop.waitKeyEx.return_value = -1
    monkeypatch.setattr(pipeline_view_manager.cv2, "namedWindow", desktop.namedWindow)
    monkeypatch.setattr(
        pipeline_view_manager.cv2, "setMouseCallback", desktop.setMouseCallback
    )
    monkeypatch.setattr(pipeline_view_manager.cv2, "imshow", desktop.imshow)
    monkeypatch.setattr(
        pipeline_view_manager.cv2, "destroyWindow", desktop.destroyWindow
    )
    monkeypatch.setattr(pipeline_view_manager.cv2, "waitKeyEx", desktop.waitKeyEx)
    return desktop


@pytest.fixture
def view_manager(
    visualization: PerceptionVisualizationContext,
    node: Node,
    windows: Mock,
) -> Iterator[PipelineViewManager]:
    """
    Run the real viewer service and ROS publishers with mocked OpenCV windows.
    """
    view_manager = PipelineViewManager(
        visualization=visualization,
        ros_images=RosImageOutputs(node=node),
        enable_open3d=False,
    )
    yield view_manager
    view_manager.close()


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


def test_snapshot_omits_annotator_that_draws_nothing(
    compile_chart: Callable[..., StatechartExecutor],
    entry_pipeline: PerceptionPipeline,
    visualization: PerceptionVisualizationContext,
) -> None:
    """Only an annotator that writes viewer data appears in a successful snapshot."""
    visible_annotator = DisplaysCameraImage()
    entry_pipeline.nodes[1:] = [
        DisplaysCameraImage(draws_visualization=False),
        visible_annotator,
    ]
    executor = compile_chart()
    tick_to_publication(executor=executor, visualization=visualization)

    (snapshot,) = visualization.snapshots
    assert [entry.name for entry in snapshot.visualizations] == [visible_annotator.name]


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
    entry_pipeline = create_visualization_pipeline()
    entry_pipeline.nodes.append(
        AnnotatorRecordingItsCAS(annotation_succeeds=annotation_succeeds)
    )
    executor = compile_perception_executor(
        context=camera_context(camera=CameraProvidingAnImage()),
        pipeline=entry_pipeline,
        visualization=visualization,
        once=True,
    )

    executor.tick_until_end(timeout=20)

    assert entry_pipeline.life_cycle_state == outcome
    (publication,) = visualization.snapshots
    assert publication.run_number == 1
    assert publication.last_run_failed == (outcome == LifeCycleValue.FAILED)


@pytest.mark.parametrize("once", [False, True])
def test_executor_ends_on_shutdown_while_waiting_for_a_frame(
    *, monkeypatch: pytest.MonkeyPatch, once: bool
) -> None:
    """Shutdown interrupts the pipeline and ends the chart during acquisition."""
    visualization = PerceptionVisualizationContext()
    entry_pipeline = create_visualization_pipeline()
    camera = CameraProvidingAnImage()
    monkeypatch.setattr(camera, "has_new_data", lambda: False)
    stop_requested = Mock(return_value=False)
    executor = compile_perception_executor(
        context=camera_context(camera=camera),
        pipeline=entry_pipeline,
        visualization=visualization,
        once=once,
        stop_requested=stop_requested,
    )
    assert entry_pipeline.life_cycle_state == LifeCycleValue.RUNNING

    stop_requested.return_value = True
    executor.execute()

    assert executor.statechart.is_ended()
    assert entry_pipeline.life_cycle_state == LifeCycleValue.INTERRUPTED
    assert visualization.snapshots == ()


def test_shutdown_takes_precedence_over_the_next_pass(
    *, entry_pipeline: PerceptionPipeline, visualization: PerceptionVisualizationContext
) -> None:
    """A shutdown between passes preserves the previous outcome and snapshot."""
    stop_requested = Mock(return_value=False)
    executor = compile_perception_executor(
        context=camera_context(camera=CameraProvidingAnImage()),
        pipeline=entry_pipeline,
        visualization=visualization,
        stop_requested=stop_requested,
    )
    tick_to_publication(executor=executor, visualization=visualization)
    (publication,) = visualization.snapshots
    stop_requested.return_value = True

    executor.execute()

    assert entry_pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert visualization.snapshots == (publication,)


# %% Snapshot handoff


def test_an_annotator_can_publish_visualization_through_its_base_class(
    compile_chart: Callable[..., StatechartExecutor],
    entry_pipeline: PerceptionPipeline,
    visualization: PerceptionVisualizationContext,
) -> None:
    """
    An ordinary annotator exposes its visualization under its inferred name.
    """
    annotator = DisplaysCameraImage()
    entry_pipeline.nodes[1:] = [annotator]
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
    executor = compile_chart(once=parse_options(arguments=arguments).once)
    tick_to_publication(executor=executor, visualization=visualization, run_number=2)

    (snapshot,) = visualization.snapshots
    assert snapshot.run_number == 2


def test_manual_mode_waits_for_a_trigger_after_the_first_pass(
    compile_chart: Callable[..., StatechartExecutor],
    entry_pipeline: PerceptionPipeline,
    visualization: PerceptionVisualizationContext,
    view_manager: PipelineViewManager,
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
    assert entry_pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
    view_manager.manual = True
    view_manager.handle_key(view=PipelineView(snapshot=first), key=ViewerKey.SPACE)
    tick_to_publication(executor=executor, visualization=visualization, run_number=2)


def test_a_successful_pipeline_publishes_detached_outputs(
    compile_chart: Callable[..., StatechartExecutor],
    entry_pipeline: PerceptionPipeline,
    visualization: PerceptionVisualizationContext,
) -> None:
    """
    Changing working images or geometry cannot alter what is displayed.
    """
    executor = compile_chart()
    tick_to_publication(executor=executor, visualization=visualization)
    (snapshot,) = visualization.snapshots
    annotator_snapshot, *_ = snapshot.visualizations
    source = entry_pipeline.nodes[1].visualization_outputs[-1]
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
    entry_pipeline: PerceptionPipeline,
    visualization: PerceptionVisualizationContext,
) -> None:
    """
    A nested pipeline can publish a preview while its own entry is still running.
    """
    entry = entry_pipeline
    nested = create_visualization_pipeline()
    nested.nodes.extend([RequestRedraw(), SwitchSetByTheTest()])
    entry.nodes.append(nested)
    executor = compile_chart()

    tick_to_publication(executor=executor, visualization=visualization)

    (snapshot,) = visualization.snapshots
    names = visualization.pipelines
    assert snapshot.pipeline_view_name == names[nested].pipeline_view_name
    assert names[nested].pipeline_view_name != names[entry].pipeline_view_name
    assert nested.life_cycle_state == LifeCycleValue.RUNNING


def test_a_key_for_the_displayed_run_reaches_the_annotator_while_the_next_run_runs(
    compile_chart: Callable[..., StatechartExecutor],
    entry_pipeline: PerceptionPipeline,
    visualization: PerceptionVisualizationContext,
) -> None:
    """
    A key pressed on the displayed snapshot reaches its annotator although the pipeline
    already started its next run.
    """
    executor = compile_chart()
    tick_to_publication(executor=executor, visualization=visualization)
    (displayed,) = visualization.snapshots
    output = visualization.pipelines[entry_pipeline]
    for _ in range(20):
        executor.tick()
        if output.run_number > displayed.run_number:
            break
    stage = entry_pipeline.nodes[1]

    visualization.queue_input(
        snapshot=displayed,
        annotator_view_name=displayed.visualizations[0].annotator_view_name,
        event=KeyInput(key=ord("2")),
    )
    executor.tick()

    assert output.run_number == displayed.run_number + 1
    assert stage.alternate_color


@pytest.mark.parametrize(
    ("event", "callback_name"),
    [
        (KeyInput(key=ord("x")), "key_callback"),
        (MouseInput(event=1, x=20, y=15, flags=0), "mouse_callback"),
    ],
    ids=["ordinary-key", "mouse"],
)
def test_frame_input_expires_when_its_displayed_run_is_superseded(
    *,
    compile_chart: Callable[..., StatechartExecutor],
    entry_pipeline: PerceptionPipeline,
    visualization: PerceptionVisualizationContext,
    monkeypatch: pytest.MonkeyPatch,
    event: KeyInput | MouseInput,
    callback_name: str,
) -> None:
    """Frame-specific input is delivered only while its displayed run is current."""
    executor = compile_chart()
    tick_to_publication(executor=executor, visualization=visualization)
    (displayed,) = visualization.snapshots
    output = visualization.pipelines[entry_pipeline]
    annotator = entry_pipeline.nodes[1]
    callback = Mock()
    monkeypatch.setattr(annotator, callback_name, callback)
    target = displayed.visualizations[0].annotator_view_name
    visualization.queue_input(
        snapshot=displayed, annotator_view_name=target, event=event
    )
    executor.tick()
    assert callback.call_count == 1

    for _ in range(20):
        executor.tick()
        if output.run_number > displayed.run_number:
            break
    assert output.run_number == displayed.run_number + 1
    visualization.queue_input(
        snapshot=displayed, annotator_view_name=target, event=event
    )
    executor.tick()

    assert callback.call_count == 1


# %% Worker handoff


@dataclass(eq=False, repr=False, kw_only=True)
class ReportsFrameNumber(ThreadedAnnotatorNode):
    """
    Write the captured CAS number to the output for inspection.
    """

    frames: list[CAS] = field(default_factory=list)
    """
    CAS instances this stage received across invocations.
    """

    def annotate(
        self, *, cas: CAS, visualization_output: AnnotatorOutputStruct
    ) -> bool:
        self.frames.append(cas)
        visualization_output.set_image(img=np.full((2, 2), cas.cas_id, dtype=np.uint8))
        return True


def test_delayed_worker_keeps_its_original_cas_and_output(
    compile_chart: Callable[..., StatechartExecutor],
    entry_pipeline: PerceptionPipeline,
    visualization: PerceptionVisualizationContext,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    A superseded worker can enter after restart without affecting publication.
    """
    threads = ThreadsHeldByTheTest()
    monkeypatch.setattr(threading, "Thread", threads.create_thread)
    pipeline = entry_pipeline
    stage = ReportsFrameNumber()
    pipeline.nodes[1:] = [stage]
    executor = compile_chart()
    for _ in range(20):
        executor.tick()
        if threads.threads:
            break
    first_frame = pipeline.cas

    executor.statechart.request_reset(node=pipeline)
    for _ in range(20):
        executor.tick()
        if len(threads.threads) == 2:
            break
    second_frame = pipeline.cas
    threads.run_thread_to_end(thread_number=1)
    threads.run_thread_to_end(thread_number=0)
    tick_to_publication(executor=executor, visualization=visualization, run_number=2)

    assert stage.frames == [second_frame, first_frame]
    (snapshot,) = visualization.snapshots
    np.testing.assert_array_equal(
        snapshot.visualizations[0].image,
        np.full((2, 2), second_frame.cas_id, dtype=np.uint8),
    )


# %% Viewer selection and ROS images


@dataclass(kw_only=True)
class EngineProvidingImages(StatechartAnalysisEngine):
    """Provide two distinct annotator outputs in one successful pass."""

    def build(self, *, context: StatechartContext) -> PerceptionPipeline:
        context.require_extension(extension_type=PerceptionContext).register_camera(
            camera_name=CameraName.CAMERA_OF_THE_TEST, camera=CameraProvidingAnImage()
        )
        return create_visualization_pipeline()


@pytest.mark.parametrize(
    ("arguments", "desktop", "geometry", "publish"),
    [
        ([], True, True, True),
        ([MainOption.NO_OPEN3D], True, False, True),
        ([MainOption.HEADLESS], False, False, True),
        ([MainOption.NO_ROS_IMAGES], True, True, False),
        ([MainOption.HEADLESS, MainOption.NO_ROS_IMAGES], False, False, False),
    ],
)
def test_desktop_and_ros_images_are_independent(
    *,
    node: Node,
    windows: Mock,
    monkeypatch: pytest.MonkeyPatch,
    arguments: list[str],
    desktop: bool,
    geometry: bool,
    publish: bool,
) -> None:
    """Only enabled outputs receive the pass, and closing releases every image topic."""
    geometry_window = Mock()
    monkeypatch.setattr(pipeline_view_manager, "Viewer3D", geometry_window)
    monkeypatch.setattr(pipeline_view_manager, "Application", Mock())
    options = parse_options(arguments=arguments)
    process = StatechartRoboKudo(
        node=node,
        analysis_engine=EngineProvidingImages(),
        include_gui=not options.headless,
        enable_open3d=not options.no3d,
        publish_ros_images=not options.no_ros_images,
        once=True,
        tick_rate=30,
        world_discovery_timeout=0,
    )
    initial_publishers = tuple(
        publisher for publisher in node.publishers if publisher.msg_type is Image
    )
    try:
        chart = process.start()
        assert process.run() == LifeCycleValue.SUCCEEDED
        assert windows.namedWindow.called == desktop
        assert windows.imshow.called == desktop
        assert windows.waitKeyEx.called == desktop
        assert geometry_window.called == geometry
        visualization = chart.context.require_extension(
            extension_type=PerceptionVisualizationContext
        )
        assert len(visualization.snapshots) == int(desktop or publish)
        expected_topics = set()
        if publish:
            (snapshot,) = visualization.snapshots
            assert len(snapshot.visualizations) == 2
            if not desktop:
                assert all(
                    drawing.geometries == () for drawing in snapshot.visualizations
                )
            expected_topics = {f"/{snapshot.pipeline_view_name}/output_image"} | {
                f"/{snapshot.pipeline_view_name}/{drawing.annotator_view_name}/output_image"
                for drawing in snapshot.visualizations
            }
        assert {
            publisher.topic_name
            for publisher in node.publishers
            if publisher.msg_type is Image
        } == expected_topics
    finally:
        process.close()
    assert (
        tuple(publisher for publisher in node.publishers if publisher.msg_type is Image)
        == initial_publishers
    )


def test_desktop_viewers_open_before_a_camera_delivers_its_first_frame(
    entry_pipeline: PerceptionPipeline,
    visualization: PerceptionVisualizationContext,
    view_manager: PipelineViewManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    Keep the same desktop windows when a waiting pipeline publishes its first image.
    """
    open_image_window = Mock()
    open_geometry_window = Mock()
    publish_image = Mock()
    monkeypatch.setattr(pipeline_view_manager.cv2, "namedWindow", open_image_window)
    monkeypatch.setattr(pipeline_view_manager, "Viewer3D", open_geometry_window)
    monkeypatch.setattr(pipeline_view_manager, "Application", Mock())
    monkeypatch.setattr(view_manager.ros_images, "publish", publish_image)
    view_manager.enable_open3d = True
    context = camera_context(camera=CameraProvidingAnImage())
    context.add_extension(extension=visualization)
    executor = PerceptionExecutor(
        context=context,
        extensions=[
            VisualizationExecutorExtension(visualization=visualization),
            ViewerExecutorExtension(
                view_manager=view_manager, world_visualization=None
            ),
        ],
    )
    executor.compile_pipeline(pipeline=entry_pipeline, once=True)
    pipeline_name = visualization.pipelines[entry_pipeline].pipeline_view_name
    window_title = f"RoboKudo/{pipeline_name}"

    assert visualization.snapshots == ()
    open_image_window.assert_called_once_with(window_title)
    open_geometry_window.assert_called_once_with(f"{window_title}_3D")
    publish_image.assert_not_called()

    application = pipeline_view_manager.Application.instance
    application.run_one_tick.assert_called_once_with()
    executor.statechart.request_rebuild(node=entry_pipeline)
    application.run_one_tick.assert_called_once_with()
    tick_to_publication(executor=executor, visualization=visualization)
    executor.finish_run()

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
    *, view_manager: PipelineViewManager, monkeypatch: pytest.MonkeyPatch
) -> DisplayCalls:
    """Record the rendering calls from the real viewer service."""
    calls = DisplayCalls()
    monkeypatch.setattr(pipeline_view_manager.cv2, "imshow", calls.image)
    monkeypatch.setattr(pipeline_view_manager.cv2, "putText", calls.text)
    monkeypatch.setattr(
        pipeline_view_manager,
        "Viewer3D",
        Mock(return_value=Mock(update_cloud=calls.geometry)),
    )
    monkeypatch.setattr(pipeline_view_manager, "Application", Mock())
    view_manager.enable_open3d = True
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
    entry_pipeline: PerceptionPipeline,
    view_manager: PipelineViewManager,
    display_calls: DisplayCalls,
) -> None:
    """The first failure replaces the waiting image even without earlier output."""
    pipeline = entry_pipeline
    pipeline.nodes.append(AnnotatorRecordingItsCAS(annotation_succeeds=False))
    executor = compile_chart()
    view_manager.pump()
    assert [call.args[1] for call in display_calls.text.call_args_list] == [
        "Waiting for perception output"
    ]
    display_calls.text.reset_mock()
    display_calls.image.reset_mock()

    tick_to_pipeline_outcome(
        executor=executor, pipeline=pipeline, outcome=LifeCycleValue.FAILED
    )
    view_manager.pump()

    assert [call.args[1] for call in display_calls.text.call_args_list] == [
        "Waiting for perception output",
        "Last pipeline run failed.",
    ]
    assert display_calls.image.call_count == 1
    display_calls.geometry.assert_not_called()


def test_a_failed_pass_clears_the_view_until_the_next_pass_succeeds(
    *,
    compile_chart: Callable[..., StatechartExecutor],
    entry_pipeline: PerceptionPipeline,
    visualization: PerceptionVisualizationContext,
    view_manager: PipelineViewManager,
    display_calls: DisplayCalls,
) -> None:
    """Clear the last result on failure and hold the message through a retry preview."""
    pipeline = entry_pipeline
    result = AnnotatorRecordingItsCAS()
    gate = SwitchSetByTheTest(observation=ObservationStateValue.TRUE)
    preview = RequestRedraw()
    pipeline.nodes.extend((result, preview, gate))
    executor = compile_chart()
    tick_to_pipeline_outcome(
        executor=executor, pipeline=pipeline, outcome=LifeCycleValue.SUCCEEDED
    )
    (first_publication,) = visualization.snapshots
    view_manager.pump()
    first_image = display_calls.image.call_args.args[1].copy()
    first_label = display_calls.text.call_args.args[1]
    (first_geometry,) = display_calls.geometry.call_args.kwargs["geometries"]

    result.annotation_succeeds = False
    tick_to_pipeline_outcome(
        executor=executor, pipeline=pipeline, outcome=LifeCycleValue.FAILED
    )
    view_manager.pump()
    display_calls.geometry.assert_called_with(geometries=[])
    assert display_calls.text.call_args.args[1] == "Last pipeline run failed."
    failure_image = display_calls.image.call_args.args[1]
    assert not failure_image.any()

    display_calls.image.reset_mock()
    display_calls.geometry.reset_mock()
    display_calls.text.reset_mock()
    result.annotation_succeeds = True
    gate.observation = ObservationStateValue.FALSE
    for _ in range(20):
        executor.tick()
        if preview.life_cycle_state == LifeCycleValue.SUCCEEDED:
            break
    assert preview.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert pipeline.life_cycle_state == LifeCycleValue.RUNNING
    view_manager.pump()
    display_calls.image.assert_not_called()
    display_calls.geometry.assert_not_called()

    gate.observation = ObservationStateValue.TRUE
    tick_to_publication(executor=executor, visualization=visualization, run_number=3)
    assert pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
    view_manager.pump()
    np.testing.assert_array_equal(display_calls.image.call_args.args[1], first_image)
    assert [call.args[1] for call in display_calls.text.call_args_list] == [first_label]
    (recovered_geometry,) = display_calls.geometry.call_args.kwargs["geometries"]
    np.testing.assert_array_equal(
        np.asarray(recovered_geometry.points), np.asarray(first_geometry.points)
    )


@pytest.mark.parametrize(
    ("key", "expected_index"),
    [
        (ViewerKey.LEFT, -1),
        (ViewerKey.LEFT_X11, -1),
        (ViewerKey.LEFT_WINDOWS, -1),
        (ViewerKey.PREVIOUS, -1),
        (ViewerKey.PREVIOUS_ALTERNATIVE, -1),
        (ViewerKey.RIGHT, 1),
        (ViewerKey.RIGHT_X11, 1),
        (ViewerKey.RIGHT_WINDOWS, 1),
        (ViewerKey.NEXT, 1),
        (ViewerKey.NEXT_ALTERNATIVE, 1),
    ],
)
def test_viewer_navigation_selects_the_neighboring_annotator(
    *,
    key: ViewerKey,
    expected_index: int,
    entry_pipeline: PerceptionPipeline,
    compile_chart: Callable[..., StatechartExecutor],
    visualization: PerceptionVisualizationContext,
    view_manager: PipelineViewManager,
) -> None:
    """Three views distinguish moving forward from wrapping to the previous entry."""
    entry_pipeline.nodes.append(DisplaysCameraImage())
    executor = compile_chart()
    tick_to_publication(executor=executor, visualization=visualization)
    (snapshot,) = visualization.snapshots
    view = PipelineView(snapshot=snapshot)
    view_manager.handle_key(view=view, key=key)
    assert view.selected_visualization is snapshot.visualizations[expected_index]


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
    view_manager: PipelineViewManager,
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
    view_manager.pump()

    image_topics = {
        name
        for name, types in node.get_topic_names_and_types()
        if "sensor_msgs/msg/Image" in types
    }
    assert image_topics & expected_topics == expected_topics


def test_key_is_delivered_to_the_annotator_in_the_focused_pipeline(
    compile_chart: Callable[..., StatechartExecutor],
    entry_pipeline: PerceptionPipeline,
    visualization: PerceptionVisualizationContext,
    view_manager: PipelineViewManager,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    An annotator key from one window does not reach a same-named annotator elsewhere.
    """
    entry = entry_pipeline
    nested = create_visualization_pipeline()
    entry.nodes.append(nested)
    executor = compile_chart()
    for _ in range(20):
        executor.tick()
        if entry.life_cycle_state.is_terminal:
            break
    owned_output = visualization.pipelines[nested]
    view_manager.window_focus = lambda: f"RoboKudo/{owned_output.pipeline_view_name}"
    monkeypatch.setattr(
        pipeline_view_manager.cv2, "waitKeyEx", lambda duration: ord("2")
    )

    view_manager.pump()
    executor.tick()

    assert (entry.nodes[1].alternate_color, nested.nodes[1].alternate_color) == (
        False,
        True,
    )
