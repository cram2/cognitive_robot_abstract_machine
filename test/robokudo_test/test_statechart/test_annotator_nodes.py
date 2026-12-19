"""
Tests for :class:`~robokudo.statechart.nodes.AnnotatorNode`, which annotates the CAS of
its pipeline on the tick thread, and
:class:`~robokudo.statechart.nodes.ThreadedAnnotatorNode`, which annotates it in a
thread of its own without holding up the ticks.
"""

from __future__ import annotations

# %% Imports
import threading

import pytest
from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.executor import StatechartExecutor
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from robokudo.statechart.nodes import PerceptionPipeline
from robokudo.statechart.perception_context import PerceptionVisualizationContext

from ...cramph_test.dataset.thread_mimics import ThreadsHeldByTheTest
from ._annotator_mimics import (
    AnnotationError,
    AnnotationReleasedByTheTest,
    AnnotatorRaising,
    AnnotatorRecordingItsCAS,
    NodeReplacingItsPipelinesCas,
    SwitchSetByTheTest,
    ThreadedAnnotatorReleasedByTheTest,
    compile_statechart_holding,
    pipeline_reading_the_camera_of_the_test,
    run_until_ended,
    tick_until,
)

# %% running one annotator


def pipeline_annotating_a_new_cas(*, annotator: StatechartNode) -> PerceptionPipeline:
    """
    :return: A pipeline that replaces its CAS, then runs `annotator`.
    """
    return pipeline_reading_the_camera_of_the_test(
        nodes=[NodeReplacingItsPipelinesCas(), annotator]
    )


def run_annotator_until_ended(
    *, statechart_executor: StatechartExecutor, annotator: StatechartNode
) -> PerceptionPipeline:
    """
    Tick a statechart holding only the :func:`pipeline_annotating_a_new_cas` of
    `annotator` until the pipeline ended.

    :return: The pipeline.
    """
    pipeline = pipeline_annotating_a_new_cas(annotator=annotator)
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


def test_an_annotator_returning_true_succeeds_on_its_pipelines_cas(
    statechart_executor: StatechartExecutor,
) -> None:
    annotator = AnnotatorRecordingItsCAS()

    pipeline = run_annotator_until_ended(
        statechart_executor=statechart_executor, annotator=annotator
    )

    assert annotator.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert annotator.annotated_cas_instances == [pipeline.cas]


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


# %% annotating in a thread


def test_a_threaded_annotator_returning_true_succeeds_on_its_pipelines_cas(
    statechart_executor: StatechartExecutor,
) -> None:
    annotation = released_annotation()
    annotator = ThreadedAnnotatorReleasedByTheTest(annotations=[annotation])

    pipeline = run_annotator_until_ended(
        statechart_executor=statechart_executor, annotator=annotator
    )

    assert annotator.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert annotation.cas is pipeline.cas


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


def test_a_threaded_annotator_uses_a_daemon_thread_without_visualization(
    statechart_executor: StatechartExecutor,
) -> None:
    """
    Running an annotator requires only the camera and CAS context.
    """
    assert (
        statechart_executor.context.get_extension(
            extension_type=PerceptionVisualizationContext
        )
        is None
    )
    annotation = released_annotation()
    annotator = ThreadedAnnotatorReleasedByTheTest(annotations=[annotation])

    run_annotator_until_ended(
        statechart_executor=statechart_executor, annotator=annotator
    )

    assert annotation.thread.daemon is True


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
        node=pipeline_annotating_a_new_cas(annotator=annotator),
    )

    for _ in range(5):
        statechart_executor.tick()

    assert not annotation.release.is_set()
    assert annotator.life_cycle_state == LifeCycleValue.RUNNING
    assert annotator.observation_state == ObservationStateValue.UNKNOWN
    annotation.release.set()


# %% annotations a restart superseded


def test_a_superseded_annotation_works_on_the_cas_of_its_own_start(
    statechart_executor: StatechartExecutor, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    An annotation whose thread runs only after its pipeline restarted and replaced its
    CAS still annotates the CAS of its own start, never the newer one.
    """
    threads = ThreadsHeldByTheTest()
    monkeypatch.setattr(threading, "Thread", threads.create_thread)
    superseded_annotation = released_annotation()
    latest_annotation = released_annotation()
    cas_replacer = NodeReplacingItsPipelinesCas()
    annotator = ThreadedAnnotatorReleasedByTheTest(
        annotations=[superseded_annotation, latest_annotation]
    )
    pipeline = pipeline_reading_the_camera_of_the_test(nodes=[cas_replacer, annotator])
    restart = SwitchSetByTheTest()
    pipeline.start_condition = restart.observes_false
    pipeline.reset_condition = restart.observes_true
    statechart = Statechart(context=statechart_executor.context)
    statechart.add_node(node=restart)
    statechart.add_node(node=pipeline)
    statechart_executor.compile(statechart=statechart)
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: len(threads.threads) == 1,
    )
    restart.observation = ObservationStateValue.TRUE
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: pipeline.life_cycle_state == LifeCycleValue.NOT_STARTED,
    )
    restart.observation = ObservationStateValue.FALSE
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: len(threads.threads) == 2,
    )

    threads.run_thread_to_end(thread_number=0)
    threads.run_thread_to_end(thread_number=1)

    assert superseded_annotation.cas is cas_replacer.replacement_cas_instances[0]
    assert latest_annotation.cas is cas_replacer.replacement_cas_instances[1]
