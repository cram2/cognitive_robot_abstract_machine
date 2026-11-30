"""
Tests for :class:`~robokudo.statechart.nodes.PipelineNode`, which runs annotators one
after another on a fresh common analysis structure every time it starts, and for
:class:`.CommonAnalysisStructureAccess`, which holds that common analysis structure.
"""

from __future__ import annotations

# %% Imports

import pytest
from cramph.data_types import LifeCycleValue, ObservationStateValue
from cramph.executor import StatechartExecutor
from cramph.statechart import Statechart

from robokudo.statechart.common_analysis_structure_access import (
    CommonAnalysisStructureAccess,
)
from robokudo.statechart.exceptions import SecondPipelineError
from robokudo.statechart.nodes import PipelineNode

from ._annotator_mimics import (
    AnnotationReleasedByTheTest,
    AnnotatorRecordingItsCommonAnalysisStructure,
    SwitchSetByTheTest,
    ThreadedAnnotatorReleasedByTheTest,
    tick_until,
)

# %% fresh common analysis structure


def test_every_fresh_common_analysis_structure_takes_the_next_id() -> None:
    common_analysis_structure_access = CommonAnalysisStructureAccess()

    common_analysis_structure_access.start_new_common_analysis_structure()
    first_id = common_analysis_structure_access.common_analysis_structure.common_analysis_structure_id
    common_analysis_structure_access.start_new_common_analysis_structure()

    assert (
        common_analysis_structure_access.common_analysis_structure.common_analysis_structure_id
        == first_id + 1
    )


def test_a_pipeline_puts_a_fresh_common_analysis_structure_in_when_it_starts(
    statechart_executor: StatechartExecutor,
    common_analysis_structure_access: CommonAnalysisStructureAccess,
) -> None:
    common_analysis_structure_before_the_start = (
        common_analysis_structure_access.common_analysis_structure
    )
    annotator = AnnotatorRecordingItsCommonAnalysisStructure()
    pipeline = PipelineNode(nodes=[annotator])
    statechart = Statechart(context=statechart_executor.context)
    statechart.add_node(node=pipeline)
    statechart_executor.compile(statechart=statechart)

    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: pipeline.life_cycle_state.is_terminal,
    )

    assert pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert annotator.annotated_common_analysis_structure_instances == [
        common_analysis_structure_access.common_analysis_structure
    ]
    assert (
        common_analysis_structure_access.common_analysis_structure
        is not common_analysis_structure_before_the_start
    )


def test_the_first_annotator_of_a_pipeline_starts_on_the_fresh_common_analysis_structure(
    statechart_executor: StatechartExecutor,
    common_analysis_structure_access: CommonAnalysisStructureAccess,
) -> None:
    """
    A threaded annotator starting in the same tick as its pipeline takes the common
    analysis structure the pipeline put in, not the one before it.
    """
    common_analysis_structure_before_the_start = (
        common_analysis_structure_access.common_analysis_structure
    )
    annotation = AnnotationReleasedByTheTest()
    annotation.release.set()
    annotator = ThreadedAnnotatorReleasedByTheTest(annotations=[annotation])
    pipeline = PipelineNode(nodes=[annotator])
    statechart = Statechart(context=statechart_executor.context)
    statechart.add_node(node=pipeline)
    statechart_executor.compile(statechart=statechart)

    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: pipeline.life_cycle_state.is_terminal,
    )

    assert (
        annotation.common_analysis_structure
        is common_analysis_structure_access.common_analysis_structure
    )
    assert (
        annotation.common_analysis_structure
        is not common_analysis_structure_before_the_start
    )


def test_a_reset_pipeline_puts_a_fresh_common_analysis_structure_in(
    statechart_executor: StatechartExecutor,
    common_analysis_structure_access: CommonAnalysisStructureAccess,
) -> None:
    annotator = AnnotatorRecordingItsCommonAnalysisStructure()
    pipeline = PipelineNode(nodes=[annotator])
    reset = SwitchSetByTheTest()
    statechart = Statechart(context=statechart_executor.context)
    statechart.add_node(node=reset)
    statechart.add_node(node=pipeline)
    pipeline.start_condition = reset.observes_false
    pipeline.reset_condition = reset.observes_true
    statechart_executor.compile(statechart=statechart)
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: pipeline.life_cycle_state == LifeCycleValue.SUCCEEDED,
    )
    annotated_common_analysis_structure = (
        common_analysis_structure_access.common_analysis_structure
    )

    reset.observation = ObservationStateValue.TRUE
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: pipeline.life_cycle_state == LifeCycleValue.NOT_STARTED,
    )

    assert (
        common_analysis_structure_access.common_analysis_structure
        is not annotated_common_analysis_structure
    )


# %% restarts


def test_a_restarted_threaded_annotator_keeps_only_the_outcome_on_the_latest_common_analysis_structure(
    statechart_executor: StatechartExecutor,
    common_analysis_structure_access: CommonAnalysisStructureAccess,
) -> None:
    """
    The annotation a restart superseded worked on the common analysis structure of the
    earlier start, and its outcome does not decide the annotator's, although it ends
    last.
    """
    superseded_annotation = AnnotationReleasedByTheTest(could_annotate=False)
    latest_annotation = AnnotationReleasedByTheTest()
    annotator = ThreadedAnnotatorReleasedByTheTest(
        annotations=[superseded_annotation, latest_annotation]
    )
    pipeline = PipelineNode(nodes=[annotator])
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
    assert (
        latest_annotation.common_analysis_structure
        is common_analysis_structure_access.common_analysis_structure
    )
    assert (
        superseded_annotation.common_analysis_structure
        is not common_analysis_structure_access.common_analysis_structure
    )


# %% one pipeline per statechart


def test_a_second_pipeline_in_the_same_context_is_refused(
    statechart_executor: StatechartExecutor,
) -> None:
    statechart = Statechart(context=statechart_executor.context)
    statechart.add_node(
        node=PipelineNode(nodes=[AnnotatorRecordingItsCommonAnalysisStructure()])
    )
    statechart.add_node(
        node=PipelineNode(nodes=[AnnotatorRecordingItsCommonAnalysisStructure()])
    )

    with pytest.raises(SecondPipelineError):
        statechart_executor.compile(statechart=statechart)
