"""
Tests for :class:`.PerceptionContext`, which holds the CAS of every perception pipeline,
and for :class:`.PerceptionPipeline`, whose nodes work on the CAS it holds.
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
    NoCasInPipeline,
    NotInPerceptionPipeline,
)
from robokudo.statechart.nodes import PerceptionPipeline
from robokudo.statechart.perception_context import PerceptionContext

from ._annotator_mimics import (
    AnnotationReleasedByTheTest,
    AnnotatorRecordingItsCAS,
    NodeReplacingItsPipelinesCas,
    SwitchSetByTheTest,
    ThreadedAnnotatorReleasedByTheTest,
    compile_statechart_holding,
    pipeline_reading_the_camera_of_the_test,
    run_until_ended,
    tick_until,
)
from ..dataset.camera_mimics import CameraName

# %% the CAS of every pipeline


def test_a_replacing_cas_becomes_the_cas_of_its_pipeline() -> None:
    perception_context = PerceptionContext(camera_interfaces={})
    pipeline = pipeline_reading_the_camera_of_the_test(nodes=[])
    cas = CAS()

    perception_context.replace_cas(pipeline=pipeline, cas=cas)

    assert perception_context.find_cas(pipeline=pipeline) is cas


def test_every_replacing_cas_takes_the_next_id() -> None:
    perception_context = PerceptionContext(camera_interfaces={})
    pipeline = pipeline_reading_the_camera_of_the_test(nodes=[])
    first_cas = CAS()
    second_cas = CAS()

    perception_context.replace_cas(pipeline=pipeline, cas=first_cas)
    perception_context.replace_cas(pipeline=pipeline, cas=second_cas)

    assert second_cas.cas_id == first_cas.cas_id + 1


def test_the_cas_of_two_pipelines_are_kept_apart() -> None:
    perception_context = PerceptionContext(camera_interfaces={})
    first_pipeline = pipeline_reading_the_camera_of_the_test(nodes=[])
    second_pipeline = pipeline_reading_the_camera_of_the_test(nodes=[])
    first_cas = CAS()
    second_cas = CAS()

    perception_context.replace_cas(pipeline=first_pipeline, cas=first_cas)
    perception_context.replace_cas(pipeline=second_pipeline, cas=second_cas)

    assert [
        perception_context.find_cas(pipeline=first_pipeline),
        perception_context.find_cas(pipeline=second_pipeline),
    ] == [first_cas, second_cas]


def test_a_pipeline_holds_no_cas_before_its_first_replacement() -> None:
    perception_context = PerceptionContext(camera_interfaces={})

    with pytest.raises(NoCasInPipeline):
        perception_context.find_cas(
            pipeline=pipeline_reading_the_camera_of_the_test(nodes=[])
        )


def test_a_dropped_cas_is_gone() -> None:
    perception_context = PerceptionContext(camera_interfaces={})
    pipeline = pipeline_reading_the_camera_of_the_test(nodes=[])
    perception_context.replace_cas(pipeline=pipeline, cas=CAS())

    perception_context.drop_cas(pipeline=pipeline)

    with pytest.raises(NoCasInPipeline):
        perception_context.find_cas(pipeline=pipeline)


# %% compiling perception pipelines and their nodes


def test_a_pipeline_is_compiled_only_in_a_context_holding_a_perception_context() -> (
    None
):
    statechart_executor = StatechartExecutor(context=StatechartContext(world=World()))

    with pytest.raises(NodesMissingContextExtensionsError):
        compile_statechart_holding(
            statechart_executor=statechart_executor,
            node=pipeline_reading_the_camera_of_the_test(
                nodes=[NodeReplacingItsPipelinesCas()]
            ),
        )


def test_an_annotator_outside_any_pipeline_is_refused_when_its_statechart_compiles(
    statechart_executor: StatechartExecutor,
) -> None:
    with pytest.raises(NotInPerceptionPipeline):
        compile_statechart_holding(
            statechart_executor=statechart_executor, node=AnnotatorRecordingItsCAS()
        )


# %% annotating the CAS of the pipeline


def test_an_annotator_before_its_pipeline_holds_a_cas_raises_that_there_is_none(
    statechart_executor: StatechartExecutor,
) -> None:
    with pytest.raises(NoCasInPipeline):
        run_until_ended(
            statechart_executor=statechart_executor,
            node=pipeline_reading_the_camera_of_the_test(
                nodes=[AnnotatorRecordingItsCAS()]
            ),
        )


def test_a_pipeline_starts_without_the_cas_of_its_previous_run(
    statechart_executor: StatechartExecutor,
    perception_context: PerceptionContext,
) -> None:
    pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[AnnotatorRecordingItsCAS()]
    )
    perception_context.replace_cas(pipeline=pipeline, cas=CAS())

    with pytest.raises(NoCasInPipeline):
        run_until_ended(statechart_executor=statechart_executor, node=pipeline)


def test_an_annotator_after_a_replacement_annotates_the_new_cas(
    statechart_executor: StatechartExecutor,
) -> None:
    annotator = AnnotatorRecordingItsCAS()
    pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[NodeReplacingItsPipelinesCas(), annotator]
    )

    run_until_ended(statechart_executor=statechart_executor, node=pipeline)

    assert annotator.annotated_cas_instances == [pipeline.cas]


def test_a_threaded_annotator_right_after_a_replacement_takes_the_new_cas(
    statechart_executor: StatechartExecutor,
) -> None:
    """
    A threaded annotator starting in the tick the replacement ended takes the new CAS of
    its pipeline, not the one before it.
    """
    annotation = AnnotationReleasedByTheTest()
    annotation.release.set()
    pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[
            NodeReplacingItsPipelinesCas(),
            ThreadedAnnotatorReleasedByTheTest(annotations=[annotation]),
        ]
    )

    run_until_ended(statechart_executor=statechart_executor, node=pipeline)

    assert annotation.cas is pipeline.cas


def test_a_replacement_midway_gives_only_the_annotators_after_it_the_new_cas(
    statechart_executor: StatechartExecutor,
) -> None:
    first_replacement = NodeReplacingItsPipelinesCas()
    annotator_of_the_first_cas = AnnotatorRecordingItsCAS()
    second_replacement = NodeReplacingItsPipelinesCas()
    annotator_of_the_second_cas = AnnotatorRecordingItsCAS()

    run_until_ended(
        statechart_executor=statechart_executor,
        node=pipeline_reading_the_camera_of_the_test(
            nodes=[
                first_replacement,
                annotator_of_the_first_cas,
                second_replacement,
                annotator_of_the_second_cas,
            ]
        ),
    )

    assert [
        annotator_of_the_first_cas.annotated_cas_instances,
        annotator_of_the_second_cas.annotated_cas_instances,
    ] == [
        first_replacement.replacement_cas_instances,
        second_replacement.replacement_cas_instances,
    ]


def test_annotators_of_pipelines_running_in_parallel_annotate_their_own_pipelines_cas(
    statechart_executor: StatechartExecutor,
) -> None:
    """
    Both pipelines replace their CAS in the same tick, so the annotators after the
    replacements run while the other pipeline holds a CAS of its own.
    """
    first_annotator = AnnotatorRecordingItsCAS()
    second_annotator = AnnotatorRecordingItsCAS()
    first_pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[NodeReplacingItsPipelinesCas(), first_annotator]
    )
    second_pipeline = PerceptionPipeline(
        camera_name=CameraName.SECOND_CAMERA_OF_THE_TEST,
        nodes=[NodeReplacingItsPipelinesCas(), second_annotator],
    )

    run_until_ended(
        statechart_executor=statechart_executor,
        node=Sequence(nodes=[Parallel(nodes=[first_pipeline, second_pipeline])]),
    )

    assert [
        first_annotator.annotated_cas_instances,
        second_annotator.annotated_cas_instances,
    ] == [[first_pipeline.cas], [second_pipeline.cas]]


def test_a_nested_pipeline_gives_its_annotators_a_cas_of_their_own(
    statechart_executor: StatechartExecutor,
) -> None:
    annotator_in_the_nested_pipeline = AnnotatorRecordingItsCAS()
    nested_pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[NodeReplacingItsPipelinesCas(), annotator_in_the_nested_pipeline]
    )
    annotator_after_the_nested_pipeline = AnnotatorRecordingItsCAS()
    outer_pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[
            NodeReplacingItsPipelinesCas(),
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


def test_a_restarted_threaded_annotator_keeps_only_the_outcome_on_the_latest_cas(
    statechart_executor: StatechartExecutor,
) -> None:
    """
    The annotation a restart superseded worked on the CAS its pipeline held before the
    restart, and its outcome does not decide the annotator's, although it ends last.
    """
    replacement = NodeReplacingItsPipelinesCas()
    superseded_annotation = AnnotationReleasedByTheTest(annotation_succeeds=False)
    latest_annotation = AnnotationReleasedByTheTest()
    annotator = ThreadedAnnotatorReleasedByTheTest(
        annotations=[superseded_annotation, latest_annotation]
    )
    pipeline = pipeline_reading_the_camera_of_the_test(nodes=[replacement, annotator])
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
    ] == replacement.replacement_cas_instances
