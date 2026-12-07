"""
Tests for :class:`.PerceptionFrameContext`, which holds the CAS of the perception frame
of every perception pipeline, and for :class:`.PerceptionPipeline`, whose nodes work on
the perception frame captured in it.
"""

from __future__ import annotations

# %% Imports

import pytest
from cramph.composites import Parallel, Sequence
from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.exceptions import NodesMissingContextExtensionsError
from cramph.executor import StatechartExecutor
from cramph.statechart import Statechart
from semantic_digital_twin.world import World

from robokudo.cas import CAS
from robokudo.statechart.exceptions import (
    NoPerceptionFrameCaptured,
    NotInPerceptionPipeline,
)
from robokudo.statechart.perception_frame_context import PerceptionFrameContext

from ._annotator_mimics import (
    AnnotationReleasedByTheTest,
    AnnotatorRecordingItsCAS,
    NodeCapturingAPerceptionFrame,
    SwitchSetByTheTest,
    ThreadedAnnotatorReleasedByTheTest,
    compile_statechart_holding,
    pipeline_reading_the_camera_of_the_test,
    run_until_ended,
    tick_until,
)

# %% the perception frames of the perception frame context


def test_a_new_perception_frame_becomes_the_frame_of_its_pipeline() -> None:
    perception_frame_context = PerceptionFrameContext(camera_interfaces={})
    pipeline = pipeline_reading_the_camera_of_the_test(nodes=[])
    cas = CAS()

    perception_frame_context.replace_perception_frame(pipeline=pipeline, cas=cas)

    assert perception_frame_context.find_cas(pipeline=pipeline) is cas


def test_every_new_perception_frame_takes_the_next_id() -> None:
    perception_frame_context = PerceptionFrameContext(camera_interfaces={})
    pipeline = pipeline_reading_the_camera_of_the_test(nodes=[])
    first_cas = CAS()
    second_cas = CAS()

    perception_frame_context.replace_perception_frame(pipeline=pipeline, cas=first_cas)
    perception_frame_context.replace_perception_frame(pipeline=pipeline, cas=second_cas)

    assert second_cas.cas_id == first_cas.cas_id + 1


def test_the_perception_frames_of_two_pipelines_are_kept_apart() -> None:
    perception_frame_context = PerceptionFrameContext(camera_interfaces={})
    first_pipeline = pipeline_reading_the_camera_of_the_test(nodes=[])
    second_pipeline = pipeline_reading_the_camera_of_the_test(nodes=[])
    first_cas = CAS()
    second_cas = CAS()

    perception_frame_context.replace_perception_frame(
        pipeline=first_pipeline, cas=first_cas
    )
    perception_frame_context.replace_perception_frame(
        pipeline=second_pipeline, cas=second_cas
    )

    assert [
        perception_frame_context.find_cas(pipeline=first_pipeline),
        perception_frame_context.find_cas(pipeline=second_pipeline),
    ] == [first_cas, second_cas]


def test_a_pipeline_has_no_perception_frame_before_its_first_capture() -> None:
    perception_frame_context = PerceptionFrameContext(camera_interfaces={})

    with pytest.raises(NoPerceptionFrameCaptured):
        perception_frame_context.find_cas(
            pipeline=pipeline_reading_the_camera_of_the_test(nodes=[])
        )


def test_a_dropped_perception_frame_is_gone() -> None:
    perception_frame_context = PerceptionFrameContext(camera_interfaces={})
    pipeline = pipeline_reading_the_camera_of_the_test(nodes=[])
    perception_frame_context.replace_perception_frame(pipeline=pipeline, cas=CAS())

    perception_frame_context.drop_perception_frame(pipeline=pipeline)

    with pytest.raises(NoPerceptionFrameCaptured):
        perception_frame_context.find_cas(pipeline=pipeline)


# %% compiling perception pipelines and their nodes


def test_a_pipeline_is_compiled_only_in_a_context_holding_a_perception_frame_context() -> (
    None
):
    statechart_executor = StatechartExecutor(context=StatechartContext(world=World()))

    with pytest.raises(NodesMissingContextExtensionsError):
        compile_statechart_holding(
            statechart_executor=statechart_executor,
            node=pipeline_reading_the_camera_of_the_test(
                nodes=[NodeCapturingAPerceptionFrame()]
            ),
        )


def test_an_annotator_outside_any_pipeline_is_refused_when_its_statechart_compiles(
    statechart_executor: StatechartExecutor,
) -> None:
    with pytest.raises(NotInPerceptionPipeline):
        compile_statechart_holding(
            statechart_executor=statechart_executor, node=AnnotatorRecordingItsCAS()
        )


# %% annotating the perception frame of the pipeline


def test_an_annotator_before_any_capture_of_its_pipeline_raises_that_no_perception_frame_was_captured(
    statechart_executor: StatechartExecutor,
) -> None:
    with pytest.raises(NoPerceptionFrameCaptured):
        run_until_ended(
            statechart_executor=statechart_executor,
            node=pipeline_reading_the_camera_of_the_test(
                nodes=[AnnotatorRecordingItsCAS()]
            ),
        )


def test_a_pipeline_starts_without_the_perception_frame_of_its_previous_run(
    statechart_executor: StatechartExecutor,
    perception_frame_context: PerceptionFrameContext,
) -> None:
    pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[AnnotatorRecordingItsCAS()]
    )
    perception_frame_context.replace_perception_frame(pipeline=pipeline, cas=CAS())

    with pytest.raises(NoPerceptionFrameCaptured):
        run_until_ended(statechart_executor=statechart_executor, node=pipeline)


def test_an_annotator_after_a_capture_annotates_the_captured_perception_frame(
    statechart_executor: StatechartExecutor,
) -> None:
    annotator = AnnotatorRecordingItsCAS()
    pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[NodeCapturingAPerceptionFrame(), annotator]
    )

    run_until_ended(statechart_executor=statechart_executor, node=pipeline)

    assert annotator.annotated_cas_instances == [pipeline.cas]


def test_a_threaded_annotator_right_after_a_capture_takes_the_captured_perception_frame(
    statechart_executor: StatechartExecutor,
) -> None:
    """
    A threaded annotator starting in the tick its capture ended takes the CAS that
    capture made its pipeline's, not the one before it.
    """
    annotation = AnnotationReleasedByTheTest()
    annotation.release.set()
    pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[
            NodeCapturingAPerceptionFrame(),
            ThreadedAnnotatorReleasedByTheTest(annotations=[annotation]),
        ]
    )

    run_until_ended(statechart_executor=statechart_executor, node=pipeline)

    assert annotation.cas is pipeline.cas


def test_a_capture_midway_gives_only_the_annotators_after_it_a_new_perception_frame(
    statechart_executor: StatechartExecutor,
) -> None:
    first_capture = NodeCapturingAPerceptionFrame()
    annotator_of_the_first_frame = AnnotatorRecordingItsCAS()
    second_capture = NodeCapturingAPerceptionFrame()
    annotator_of_the_second_frame = AnnotatorRecordingItsCAS()

    run_until_ended(
        statechart_executor=statechart_executor,
        node=pipeline_reading_the_camera_of_the_test(
            nodes=[
                first_capture,
                annotator_of_the_first_frame,
                second_capture,
                annotator_of_the_second_frame,
            ]
        ),
    )

    assert [
        annotator_of_the_first_frame.annotated_cas_instances,
        annotator_of_the_second_frame.annotated_cas_instances,
    ] == [first_capture.captured_cas_instances, second_capture.captured_cas_instances]


def test_annotators_of_pipelines_running_in_parallel_annotate_their_own_pipelines_frame(
    statechart_executor: StatechartExecutor,
) -> None:
    """
    Both pipelines capture in the same tick, so the annotators after the captures run
    while the other pipeline holds a frame of its own.
    """
    first_annotator = AnnotatorRecordingItsCAS()
    second_annotator = AnnotatorRecordingItsCAS()
    first_pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[NodeCapturingAPerceptionFrame(), first_annotator]
    )
    second_pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[NodeCapturingAPerceptionFrame(), second_annotator]
    )

    run_until_ended(
        statechart_executor=statechart_executor,
        node=Sequence(nodes=[Parallel(nodes=[first_pipeline, second_pipeline])]),
    )

    assert [
        first_annotator.annotated_cas_instances,
        second_annotator.annotated_cas_instances,
    ] == [[first_pipeline.cas], [second_pipeline.cas]]


def test_a_nested_pipeline_gives_its_annotators_a_frame_of_their_own(
    statechart_executor: StatechartExecutor,
) -> None:
    annotator_in_the_nested_pipeline = AnnotatorRecordingItsCAS()
    nested_pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[NodeCapturingAPerceptionFrame(), annotator_in_the_nested_pipeline]
    )
    annotator_after_the_nested_pipeline = AnnotatorRecordingItsCAS()
    outer_pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[
            NodeCapturingAPerceptionFrame(),
            nested_pipeline,
            annotator_after_the_nested_pipeline,
        ]
    )

    run_until_ended(statechart_executor=statechart_executor, node=outer_pipeline)

    assert [
        annotator_in_the_nested_pipeline.annotated_cas_instances,
        annotator_after_the_nested_pipeline.annotated_cas_instances,
    ] == [[nested_pipeline.cas], [outer_pipeline.cas]]


# %% restarts


def test_a_restarted_threaded_annotator_keeps_only_the_outcome_on_the_latest_perception_frame(
    statechart_executor: StatechartExecutor,
) -> None:
    """
    The annotation a restart superseded worked on the perception frame captured before
    the restart, and its outcome does not decide the annotator's, although it ends last.
    """
    capture = NodeCapturingAPerceptionFrame()
    superseded_annotation = AnnotationReleasedByTheTest(annotation_succeeds=False)
    latest_annotation = AnnotationReleasedByTheTest()
    annotator = ThreadedAnnotatorReleasedByTheTest(
        annotations=[superseded_annotation, latest_annotation]
    )
    pipeline = pipeline_reading_the_camera_of_the_test(nodes=[capture, annotator])
    restart = SwitchSetByTheTest()
    statechart = Statechart(context=statechart_executor.context)
    statechart.add_node(node=restart)
    statechart.add_node(node=pipeline)
    pipeline.start_condition = restart.observes_false
    pipeline.reset_condition = restart.observes_true
    statechart_executor.compile(statechart=statechart)
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: annotator.started_annotations == 1,
    )

    restart.observation = ObservationStateValue.TRUE
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: pipeline.life_cycle_state == LifeCycleValue.NOT_STARTED,
    )
    restart.observation = ObservationStateValue.FALSE
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: annotator.started_annotations == 2,
    )
    latest_annotation.release.set()
    latest_annotation.wait_until_ended()
    superseded_annotation.release.set()
    superseded_annotation.wait_until_ended()
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: pipeline.life_cycle_state.is_terminal,
    )

    assert annotator.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert [
        superseded_annotation.cas,
        latest_annotation.cas,
    ] == capture.captured_cas_instances
