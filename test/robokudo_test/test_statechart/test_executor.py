"""
Tests of :class:`.PerceptionExecutor` running a perception statechart once or on every
new frame until it is asked to stop.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

import pytest
from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.exceptions import DuplicateContextExtensionError
from cramph.executor import TickingExecutorExtension
from semantic_digital_twin.world import World

from robokudo.statechart.analysis_engine import StatechartEngine
from robokudo.statechart.executor import PerceptionExecutor
from robokudo.statechart.nodes import CameraReaderNode
from robokudo.statechart.perception_context import PerceptionContext
from robokudo.statechart.visualization import PerceptionVisualizationContext

from ..dataset.camera_mimics import CameraDeliveringFramesOfTheTest, CameraName
from ._annotator_mimics import (
    AnnotatorRecordingItsCAS,
    SwitchSetByTheTest,
    compile_perception_executor,
    pipeline_reading_the_camera_of_the_test,
    tick_until,
)

# %% an engine on the camera of the test


def create_engine_annotating_frames(
    *, camera: CameraDeliveringFramesOfTheTest, annotator: AnnotatorRecordingItsCAS
) -> StatechartEngine:
    """
    :return: An engine whose pipeline reads a frame of `camera` and lets `annotator`
        annotate it.
    """
    return StatechartEngine(
        pipeline=pipeline_reading_the_camera_of_the_test(
            nodes=[CameraReaderNode(), annotator]
        ),
        cameras={CameraName.CAMERA_OF_THE_TEST: camera},
    )


# %% cameras


def test_pipelines_read_the_cameras_of_the_executor(
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    """
    The perception context of the executor holds the cameras the executor was given.
    """
    executor = compile_perception_executor(
        engine=create_engine_annotating_frames(
            camera=camera_of_the_test, annotator=AnnotatorRecordingItsCAS()
        ),
        visualization=PerceptionVisualizationContext(),
    )

    perception_context = executor.context.require_extension(
        extension_type=PerceptionContext
    )
    assert (
        perception_context.find_camera_interface(
            camera_name=CameraName.CAMERA_OF_THE_TEST
        )
        is camera_of_the_test
    )


# %% running once or on every frame


def test_a_statechart_running_once_ends_after_one_frame(
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    """
    Running once, :meth:`.PerceptionExecutor.execute` returns after the pipeline
    annotated one frame.
    """
    annotator = AnnotatorRecordingItsCAS()
    engine = create_engine_annotating_frames(
        camera=camera_of_the_test, annotator=annotator
    )
    executor = compile_perception_executor(
        engine=engine, visualization=PerceptionVisualizationContext(), once=True
    )
    camera_of_the_test.has_unread_frame = True

    executor.execute()

    assert engine.pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert annotator.annotated_cas_instances == camera_of_the_test.filled_cas_instances
    assert len(annotator.annotated_cas_instances) == 1


def test_a_continuous_statechart_annotates_the_next_frame_after_each_run(
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    """
    Running continuously, the pipeline starts again after each run and annotates the
    next frame.
    """
    annotator = AnnotatorRecordingItsCAS()
    engine = create_engine_annotating_frames(
        camera=camera_of_the_test, annotator=annotator
    )
    executor = compile_perception_executor(
        engine=engine, visualization=PerceptionVisualizationContext()
    )
    for _ in range(2):
        camera_of_the_test.has_unread_frame = True
        tick_until(
            statechart_executor=executor,
            condition=lambda: (
                not camera_of_the_test.has_unread_frame
                and engine.pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
            ),
        )

    assert annotator.annotated_cas_instances == camera_of_the_test.filled_cas_instances
    assert len(annotator.annotated_cas_instances) == 2


def test_a_continuous_statechart_honors_the_engines_reset_condition(
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    """
    An engine can reset a pass while its own monitor is running.
    """
    engine = create_engine_annotating_frames(
        camera=camera_of_the_test, annotator=AnnotatorRecordingItsCAS()
    )
    reset_monitor = SwitchSetByTheTest()
    engine.pipeline.nodes.insert(0, reset_monitor)
    engine.pipeline.reset_condition = reset_monitor.observes_true
    executor = compile_perception_executor(
        engine=engine, visualization=PerceptionVisualizationContext()
    )
    try:
        assert engine.pipeline.life_cycle_state == LifeCycleValue.RUNNING
        reset_monitor.observation = ObservationStateValue.TRUE
        tick_until(
            statechart_executor=executor,
            condition=lambda: (
                engine.pipeline.life_cycle_state == LifeCycleValue.NOT_STARTED
            ),
        )
    finally:
        executor.finish_run()


def test_a_stop_request_ends_a_statechart_that_never_ends(
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    """
    A continuous statechart waiting for a frame stops ticking once a stop is requested.
    """
    stop_after_ticks = 3
    executor = None
    executor = compile_perception_executor(
        engine=create_engine_annotating_frames(
            camera=camera_of_the_test, annotator=AnnotatorRecordingItsCAS()
        ),
        visualization=PerceptionVisualizationContext(),
        stop_requested=lambda: (
            executor is not None and executor.tick_count >= stop_after_ticks
        ),
    )

    executor.execute()

    assert executor.statechart.is_ended()
    assert executor.tick_count == stop_after_ticks + 1


def test_a_stop_request_ends_tick_until_end_before_its_tick_limit(
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    """
    Ticking a continuous statechart up to a tick limit stops at a stop request instead
    of reaching the limit.
    """
    stop_after_ticks = 3
    executor = None
    executor = compile_perception_executor(
        engine=create_engine_annotating_frames(
            camera=camera_of_the_test, annotator=AnnotatorRecordingItsCAS()
        ),
        visualization=PerceptionVisualizationContext(),
        stop_requested=lambda: (
            executor is not None and executor.tick_count >= stop_after_ticks
        ),
    )

    executor.tick_until_end(timeout=10 * stop_after_ticks)

    assert executor.statechart.is_ended()
    assert executor.tick_count == stop_after_ticks + 1


def test_shutdown_can_finish_on_the_last_allowed_tick(
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    """
    A shutdown transition on the last allowed tick counts as normal completion.
    """
    stop_after_ticks = 3
    executor = None
    executor = compile_perception_executor(
        engine=create_engine_annotating_frames(
            camera=camera_of_the_test, annotator=AnnotatorRecordingItsCAS()
        ),
        visualization=PerceptionVisualizationContext(),
        stop_requested=lambda: (
            executor is not None and executor.tick_count >= stop_after_ticks
        ),
    )
    ticks_before_the_loop = executor.tick_count

    shutdown_tick = stop_after_ticks + 1

    executor.tick_until_end(timeout=shutdown_tick - ticks_before_the_loop)

    assert executor.statechart.is_ended()
    assert executor.tick_count == shutdown_tick


def test_an_executor_refuses_a_context_that_already_holds_cameras(
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    """
    The executor's cameras never silently give way to cameras its context already holds.
    """
    context = StatechartContext(world=World())
    context.add_extension(extension=PerceptionContext(camera_interfaces={}))

    with pytest.raises(DuplicateContextExtensionError) as raised:
        PerceptionExecutor(
            context=context,
            cameras={CameraName.CAMERA_OF_THE_TEST: camera_of_the_test},
        )

    assert raised.value.extension_type is PerceptionContext


# %% the tick of compilation


@dataclass(kw_only=True)
class ExtensionCountingTicks(TickingExecutorExtension):
    """
    Counts the ticks it was told about.
    """

    told_ticks: list[int] = field(default_factory=list)
    """
    The tick count of the executor at every tick this extension was told about.
    """

    def after_tick(self, *, executor: PerceptionExecutor) -> None:
        """
        Record the tick count of `executor`.
        """
        self.told_ticks.append(executor.tick_count)


def test_the_ticking_extensions_are_told_about_the_tick_of_compilation(
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    """
    Compilation ticks the statechart once and tells the ticking extensions about it, as
    about every later tick.
    """
    extension = ExtensionCountingTicks()
    engine = create_engine_annotating_frames(
        camera=camera_of_the_test, annotator=AnnotatorRecordingItsCAS()
    )
    executor = PerceptionExecutor(
        context=StatechartContext(world=World()),
        cameras=engine.cameras,
        extensions=[extension],
    )
    executor.compile(
        statechart=engine.create_statechart(context=executor.context, once=False)
    )

    executor.tick()

    assert extension.told_ticks == [0, 1]
