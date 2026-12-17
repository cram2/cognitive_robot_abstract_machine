"""
Tests of :class:`.PerceptionExecutor` running a perception statechart once or on every
new frame until it is asked to stop.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass, field

import pytest
from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.exceptions import DuplicateContextExtensionError
from cramph.executor import TickingExecutorExtension

from robokudo.statechart.executor import PerceptionExecutor
from robokudo.statechart.nodes import CameraReaderNode, PerceptionPipeline
from robokudo.statechart.perception_context import (
    PerceptionContext,
    PerceptionVisualizationContext,
)

from ..dataset.camera_mimics import CameraDeliveringFramesOfTheTest, CameraName
from ._annotator_mimics import (
    AnnotatorRecordingItsCAS,
    SwitchSetByTheTest,
    camera_context,
    compile_perception_executor,
    pipeline_reading_the_camera_of_the_test,
    tick_until,
)

# %% Test pipeline


def create_annotating_pipeline(
    *, annotator: AnnotatorRecordingItsCAS
) -> PerceptionPipeline:
    """
    Read a frame from the test camera and annotate it once per pass.
    """
    return pipeline_reading_the_camera_of_the_test(
        nodes=[CameraReaderNode(), annotator]
    )


# %% cameras


def test_pipelines_read_cameras_registered_in_the_context(
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    """
    Compilation preserves the camera registered in the perception context.
    """
    executor = compile_perception_executor(
        context=camera_context(camera=camera_of_the_test),
        pipeline=create_annotating_pipeline(annotator=AnnotatorRecordingItsCAS()),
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
    pipeline = create_annotating_pipeline(annotator=annotator)
    executor = compile_perception_executor(
        context=camera_context(camera=camera_of_the_test),
        pipeline=pipeline,
        visualization=PerceptionVisualizationContext(),
        once=True,
    )
    camera_of_the_test.has_unread_frame = True

    executor.execute()

    assert pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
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
    pipeline = create_annotating_pipeline(annotator=annotator)
    executor = compile_perception_executor(
        context=camera_context(camera=camera_of_the_test),
        pipeline=pipeline,
        visualization=PerceptionVisualizationContext(),
    )
    for _ in range(2):
        camera_of_the_test.has_unread_frame = True
        tick_until(
            statechart_executor=executor,
            condition=lambda: (
                not camera_of_the_test.has_unread_frame
                and pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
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
    pipeline = create_annotating_pipeline(annotator=AnnotatorRecordingItsCAS())
    reset_monitor = SwitchSetByTheTest()
    pipeline.nodes.insert(0, reset_monitor)
    pipeline.reset_condition = reset_monitor.observes_true
    executor = compile_perception_executor(
        context=camera_context(camera=camera_of_the_test),
        pipeline=pipeline,
        visualization=PerceptionVisualizationContext(),
    )
    try:
        assert pipeline.life_cycle_state == LifeCycleValue.RUNNING
        reset_monitor.observation = ObservationStateValue.TRUE
        tick_until(
            statechart_executor=executor,
            condition=lambda: pipeline.life_cycle_state == LifeCycleValue.NOT_STARTED,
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
        context=camera_context(camera=camera_of_the_test),
        pipeline=create_annotating_pipeline(annotator=AnnotatorRecordingItsCAS()),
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
        context=camera_context(camera=camera_of_the_test),
        pipeline=create_annotating_pipeline(annotator=AnnotatorRecordingItsCAS()),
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
        context=camera_context(camera=camera_of_the_test),
        pipeline=create_annotating_pipeline(annotator=AnnotatorRecordingItsCAS()),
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


def test_a_second_camera_registry_cannot_replace_the_first(
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    """
    A second perception extension cannot silently replace the camera registry.
    """
    context = camera_context(camera=camera_of_the_test)
    with pytest.raises(DuplicateContextExtensionError) as raised:
        context.add_extension(extension=PerceptionContext())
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
    pipeline = create_annotating_pipeline(annotator=AnnotatorRecordingItsCAS())
    executor = PerceptionExecutor(
        context=camera_context(camera=camera_of_the_test),
        extensions=[extension],
    )
    executor.compile_pipeline(pipeline=pipeline, once=False)

    executor.tick()

    assert extension.told_ticks == [0, 1]
