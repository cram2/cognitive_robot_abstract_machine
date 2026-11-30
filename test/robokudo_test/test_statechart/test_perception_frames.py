"""
Tests for :class:`.PerceptionFrameContext`, which holds the CAS of the current
perception frame, for :class:`.PerceptionControl`, which adds it to an executor's
context, and for annotators working on the perception frames that nodes capture along a
statechart.
"""

from __future__ import annotations

# %% Imports

from cramph.composites import Sequence
from cramph.context import StatechartContext
from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.executor import StatechartExecutor
from cramph.statechart import Statechart
from semantic_digital_twin.world import World

from robokudo.cas import CAS
from robokudo.statechart.perception_control import PerceptionControl
from robokudo.statechart.perception_frame_context import PerceptionFrameContext

from ._annotator_mimics import (
    AnnotationReleasedByTheTest,
    AnnotatorRecordingItsCAS,
    NodeCapturingAPerceptionFrame,
    SwitchSetByTheTest,
    ThreadedAnnotatorReleasedByTheTest,
    tick_until,
)

# %% running a sequence


def run_sequence_until_ended(
    *, statechart_executor: StatechartExecutor, sequence: Sequence
) -> None:
    """
    Tick a statechart holding only `sequence` until `sequence` ended.
    """
    statechart = Statechart(context=statechart_executor.context)
    statechart.add_node(node=sequence)
    statechart_executor.compile(statechart=statechart)
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: sequence.life_cycle_state.is_terminal,
    )


# %% starting a perception frame


def test_a_new_perception_frame_makes_its_cas_current() -> None:
    perception_frame_context = PerceptionFrameContext()
    cas = CAS()

    perception_frame_context.start_new_perception_frame(cas=cas)

    assert perception_frame_context.cas is cas


def test_every_new_perception_frame_takes_the_next_id() -> None:
    perception_frame_context = PerceptionFrameContext()
    first_cas = CAS()
    second_cas = CAS()

    perception_frame_context.start_new_perception_frame(cas=first_cas)
    perception_frame_context.start_new_perception_frame(cas=second_cas)

    assert second_cas.cas_id == first_cas.cas_id + 1


def test_perception_control_adds_a_perception_frame_context() -> None:
    statechart_executor = StatechartExecutor(
        context=StatechartContext(world=World()), extensions=[PerceptionControl()]
    )

    assert isinstance(
        statechart_executor.context.get_extension(
            extension_type=PerceptionFrameContext
        ),
        PerceptionFrameContext,
    )


# %% annotating captured perception frames


def test_an_annotator_after_a_capture_annotates_the_captured_perception_frame(
    statechart_executor: StatechartExecutor,
) -> None:
    capture = NodeCapturingAPerceptionFrame()
    annotator = AnnotatorRecordingItsCAS()

    run_sequence_until_ended(
        statechart_executor=statechart_executor,
        sequence=Sequence(nodes=[capture, annotator]),
    )

    assert annotator.annotated_cas_instances == capture.captured_cas_instances


def test_a_threaded_annotator_right_after_a_capture_takes_the_captured_perception_frame(
    statechart_executor: StatechartExecutor,
) -> None:
    """
    A threaded annotator starting in the tick its capture ended takes the CAS that
    capture made current, not the one before it.
    """
    capture = NodeCapturingAPerceptionFrame()
    annotation = AnnotationReleasedByTheTest()
    annotation.release.set()
    annotator = ThreadedAnnotatorReleasedByTheTest(annotations=[annotation])

    run_sequence_until_ended(
        statechart_executor=statechart_executor,
        sequence=Sequence(nodes=[capture, annotator]),
    )

    assert [annotation.cas] == capture.captured_cas_instances


def test_a_capture_midway_gives_only_the_annotators_after_it_a_new_perception_frame(
    statechart_executor: StatechartExecutor,
) -> None:
    first_capture = NodeCapturingAPerceptionFrame()
    annotator_of_the_first_frame = AnnotatorRecordingItsCAS()
    second_capture = NodeCapturingAPerceptionFrame()
    annotator_of_the_second_frame = AnnotatorRecordingItsCAS()

    run_sequence_until_ended(
        statechart_executor=statechart_executor,
        sequence=Sequence(
            nodes=[
                first_capture,
                annotator_of_the_first_frame,
                second_capture,
                annotator_of_the_second_frame,
            ]
        ),
    )

    assert (
        annotator_of_the_first_frame.annotated_cas_instances
        == first_capture.captured_cas_instances
    )
    assert (
        annotator_of_the_second_frame.annotated_cas_instances
        == second_capture.captured_cas_instances
    )


# %% restarts


def test_a_restarted_threaded_annotator_keeps_only_the_outcome_on_the_latest_perception_frame(
    statechart_executor: StatechartExecutor,
) -> None:
    """
    The annotation a restart superseded worked on the perception frame captured before
    the restart, and its outcome does not decide the annotator's, although it ends last.
    """
    capture = NodeCapturingAPerceptionFrame()
    superseded_annotation = AnnotationReleasedByTheTest(could_annotate=False)
    latest_annotation = AnnotationReleasedByTheTest()
    annotator = ThreadedAnnotatorReleasedByTheTest(
        annotations=[superseded_annotation, latest_annotation]
    )
    sequence = Sequence(nodes=[capture, annotator])
    restart = SwitchSetByTheTest()
    statechart = Statechart(context=statechart_executor.context)
    statechart.add_node(node=restart)
    statechart.add_node(node=sequence)
    sequence.start_condition = restart.observes_false
    sequence.reset_condition = restart.observes_true
    statechart_executor.compile(statechart=statechart)
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: annotator.started_annotations == 1,
    )

    restart.observation = ObservationStateValue.TRUE
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: sequence.life_cycle_state == LifeCycleValue.NOT_STARTED,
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
        condition=lambda: sequence.life_cycle_state.is_terminal,
    )

    assert annotator.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert [
        superseded_annotation.cas,
        latest_annotation.cas,
    ] == capture.captured_cas_instances
