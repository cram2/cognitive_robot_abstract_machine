"""
Tests for :class:`~robokudo.statechart.nodes.AnnotatorNode`, which annotates the CAS of
its pipeline's perception frame on the tick thread, and
:class:`~robokudo.statechart.nodes.ThreadedAnnotatorNode`, which annotates it in a
thread of its own without holding up the ticks.
"""

from __future__ import annotations

# %% Imports

import threading

import pytest
from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.exceptions import NodesMissingContextExtensionsError
from cramph.executor import StatechartExecutor
from cramph.node import StatechartNode
from semantic_digital_twin.world import World

from ._annotator_mimics import (
    AnnotationError,
    AnnotationReleasedByTheTest,
    AnnotatorRaising,
    AnnotatorRecordingItsCAS,
    PipelineCapturingBeforeItsNodes,
    ThreadedAnnotatorReleasedByTheTest,
    compile_statechart_holding,
    run_until_ended,
)

# %% running one annotator


def run_annotator_until_ended(
    *, statechart_executor: StatechartExecutor, annotator: StatechartNode
) -> PipelineCapturingBeforeItsNodes:
    """
    Tick a statechart holding only a pipeline that captures a perception frame, then
    runs `annotator`, until the pipeline ended.

    :return: The pipeline.
    """
    pipeline = PipelineCapturingBeforeItsNodes(nodes=[annotator])
    run_until_ended(statechart_executor=statechart_executor, node=pipeline)
    return pipeline


def released_annotation(
    *, annotation_succeeds: bool = True
) -> AnnotationReleasedByTheTest:
    """
    :param annotation_succeeds: What the call returns.
    :return: A call of a threaded annotator that returns as soon as it starts.
    """
    annotation = AnnotationReleasedByTheTest(annotation_succeeds=annotation_succeeds)
    annotation.release.set()
    return annotation


# %% annotating on the tick thread


def test_an_annotator_returning_true_succeeds_on_its_pipelines_perception_frame(
    statechart_executor: StatechartExecutor,
) -> None:
    annotator = AnnotatorRecordingItsCAS()

    pipeline = run_annotator_until_ended(
        statechart_executor=statechart_executor, annotator=annotator
    )

    assert annotator.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert annotator.annotated_cas_instances == pipeline.capture.captured_cas_instances


def test_an_annotator_returning_false_fails(
    statechart_executor: StatechartExecutor,
) -> None:
    annotator = AnnotatorRecordingItsCAS(annotation_succeeds=False)

    run_annotator_until_ended(
        statechart_executor=statechart_executor, annotator=annotator
    )

    assert annotator.life_cycle_state == LifeCycleValue.FAILED


def test_an_annotator_annotates_on_the_tick_thread(
    statechart_executor: StatechartExecutor,
) -> None:
    annotator = AnnotatorRecordingItsCAS()

    run_annotator_until_ended(
        statechart_executor=statechart_executor, annotator=annotator
    )

    assert annotator.annotating_threads == [threading.current_thread()]


def test_an_error_of_an_annotator_is_raised_out_of_the_tick(
    statechart_executor: StatechartExecutor,
) -> None:
    with pytest.raises(AnnotationError):
        run_annotator_until_ended(
            statechart_executor=statechart_executor, annotator=AnnotatorRaising()
        )


def test_an_annotator_is_compiled_only_in_a_context_holding_a_perception_frame_context() -> (
    None
):
    statechart_executor = StatechartExecutor(context=StatechartContext(world=World()))

    with pytest.raises(NodesMissingContextExtensionsError):
        compile_statechart_holding(
            statechart_executor=statechart_executor,
            node=PipelineCapturingBeforeItsNodes(nodes=[AnnotatorRecordingItsCAS()]),
        )


# %% annotating in a thread


def test_a_threaded_annotator_returning_true_succeeds_on_its_pipelines_perception_frame(
    statechart_executor: StatechartExecutor,
) -> None:
    annotation = released_annotation()
    annotator = ThreadedAnnotatorReleasedByTheTest(annotations=[annotation])

    pipeline = run_annotator_until_ended(
        statechart_executor=statechart_executor, annotator=annotator
    )

    assert annotator.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert [annotation.cas] == pipeline.capture.captured_cas_instances


def test_a_threaded_annotator_returning_false_fails(
    statechart_executor: StatechartExecutor,
) -> None:
    annotator = ThreadedAnnotatorReleasedByTheTest(
        annotations=[released_annotation(annotation_succeeds=False)]
    )

    run_annotator_until_ended(
        statechart_executor=statechart_executor, annotator=annotator
    )

    assert annotator.life_cycle_state == LifeCycleValue.FAILED


def test_a_threaded_annotator_annotates_in_a_thread_of_its_own(
    statechart_executor: StatechartExecutor,
) -> None:
    annotation = released_annotation()
    annotator = ThreadedAnnotatorReleasedByTheTest(annotations=[annotation])

    run_annotator_until_ended(
        statechart_executor=statechart_executor, annotator=annotator
    )

    assert annotation.thread is not threading.current_thread()


def test_an_error_of_a_threaded_annotator_is_raised_out_of_the_tick(
    statechart_executor: StatechartExecutor,
) -> None:
    annotation = released_annotation()
    annotation.error = AnnotationError()
    annotator = ThreadedAnnotatorReleasedByTheTest(annotations=[annotation])

    with pytest.raises(AnnotationError):
        run_annotator_until_ended(
            statechart_executor=statechart_executor, annotator=annotator
        )


def test_the_ticks_go_on_while_a_threaded_annotator_annotates(
    statechart_executor: StatechartExecutor,
) -> None:
    """
    An annotation still running neither holds up the ticks nor ends the node.
    """
    annotation = AnnotationReleasedByTheTest()
    annotator = ThreadedAnnotatorReleasedByTheTest(annotations=[annotation])
    compile_statechart_holding(
        statechart_executor=statechart_executor,
        node=PipelineCapturingBeforeItsNodes(nodes=[annotator]),
    )

    for _ in range(5):
        statechart_executor.tick()

    assert not annotation.release.is_set()
    assert annotator.life_cycle_state == LifeCycleValue.RUNNING
    assert annotator.observation_state == ObservationStateValue.UNKNOWN
    annotation.release.set()
