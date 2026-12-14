"""
Tests for :class:`.CameraReaderNode`, which reads a frame from the camera of its
perception pipeline into a new CAS and replaces the pipeline's CAS with it, which
refuses a second reader of its camera that can run at the same time, and for finding
that camera in the :class:`.PerceptionContext`.
"""

from __future__ import annotations

# %% Imports

import pytest
from cramph.composites import Parallel, Sequence
from cramph.data_types import LifeCycleValue
from cramph.executor import StatechartExecutor

from robokudo.statechart.exceptions import (
    CameraReadAtTheSameTime,
    NoCasInPipeline,
    UnknownCamera,
)
from robokudo.statechart.nodes import CameraReaderNode, PerceptionPipeline
from robokudo.statechart.perception_context import PerceptionContext

from ._annotator_mimics import (
    AnnotatorAddingAQuery,
    AnnotatorRecordingItsCAS,
    compile_statechart_holding,
    pipeline_reading_the_camera_of_the_test,
    run_until_ended,
    tick_until,
)
from ..dataset.camera_mimics import CameraDeliveringFramesOfTheTest, CameraName

# %% reading the camera of the pipeline


def test_a_camera_reader_fills_its_pipelines_cas_from_the_unread_frame_of_its_camera(
    statechart_executor: StatechartExecutor,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    camera_of_the_test.has_unread_frame = True
    reader = CameraReaderNode()
    pipeline = pipeline_reading_the_camera_of_the_test(nodes=[reader])

    run_until_ended(statechart_executor=statechart_executor, node=pipeline)

    assert reader.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert [pipeline.cas] == camera_of_the_test.filled_cas_instances


def test_a_camera_reader_reads_only_the_camera_its_pipeline_names(
    statechart_executor: StatechartExecutor,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
    second_camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    camera_of_the_test.has_unread_frame = True
    second_camera_of_the_test.has_unread_frame = True
    pipeline = PerceptionPipeline(
        camera_name=CameraName.SECOND_CAMERA_OF_THE_TEST, nodes=[CameraReaderNode()]
    )

    run_until_ended(statechart_executor=statechart_executor, node=pipeline)

    assert [
        camera_of_the_test.filled_cas_instances,
        second_camera_of_the_test.filled_cas_instances,
    ] == [[], [pipeline.cas]]


def test_a_camera_reader_waits_while_its_camera_delivered_no_frame(
    statechart_executor: StatechartExecutor,
) -> None:
    reader = CameraReaderNode()
    pipeline = pipeline_reading_the_camera_of_the_test(nodes=[reader])
    compile_statechart_holding(statechart_executor=statechart_executor, node=pipeline)

    for _ in range(3):
        statechart_executor.tick()

    assert reader.life_cycle_state == LifeCycleValue.RUNNING
    with pytest.raises(NoCasInPipeline):
        pipeline.cas


def test_a_camera_reader_reads_the_frame_its_camera_delivers_while_it_waits(
    statechart_executor: StatechartExecutor,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    reader = CameraReaderNode()
    pipeline = pipeline_reading_the_camera_of_the_test(nodes=[reader])
    compile_statechart_holding(statechart_executor=statechart_executor, node=pipeline)
    statechart_executor.tick()

    camera_of_the_test.has_unread_frame = True
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: reader.life_cycle_state.is_terminal,
    )

    assert reader.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert [pipeline.cas] == camera_of_the_test.filled_cas_instances


def test_a_camera_reader_keeps_waiting_while_its_camera_rejects_its_frames(
    statechart_executor: StatechartExecutor,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    camera_of_the_test.has_unread_frame = True
    camera_of_the_test.accepts_frames = False
    reader = CameraReaderNode()
    pipeline = pipeline_reading_the_camera_of_the_test(nodes=[reader])
    compile_statechart_holding(statechart_executor=statechart_executor, node=pipeline)

    for _ in range(3):
        statechart_executor.tick()

    assert reader.life_cycle_state == LifeCycleValue.RUNNING
    with pytest.raises(NoCasInPipeline):
        pipeline.cas


def test_a_camera_reader_reads_into_the_world_of_its_statechart(
    statechart_executor: StatechartExecutor,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    camera_of_the_test.has_unread_frame = True

    run_until_ended(
        statechart_executor=statechart_executor,
        node=pipeline_reading_the_camera_of_the_test(nodes=[CameraReaderNode()]),
    )

    assert camera_of_the_test.worlds_read_into == [statechart_executor.context.world]


def test_a_frame_a_camera_reader_read_carries_no_query_of_the_frame_before(
    statechart_executor: StatechartExecutor,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    camera_of_the_test.has_unread_frame = True
    second_reader = CameraReaderNode()
    pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[CameraReaderNode(), AnnotatorAddingAQuery(), second_reader]
    )
    compile_statechart_holding(statechart_executor=statechart_executor, node=pipeline)
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: second_reader.life_cycle_state == LifeCycleValue.RUNNING,
    )

    camera_of_the_test.has_unread_frame = True
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: pipeline.life_cycle_state.is_terminal,
    )

    assert pipeline.cas.query is None


def test_an_annotator_after_a_camera_reader_annotates_the_frame_it_read(
    statechart_executor: StatechartExecutor,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    camera_of_the_test.has_unread_frame = True
    annotator = AnnotatorRecordingItsCAS()

    run_until_ended(
        statechart_executor=statechart_executor,
        node=pipeline_reading_the_camera_of_the_test(
            nodes=[CameraReaderNode(), annotator]
        ),
    )

    assert annotator.annotated_cas_instances == camera_of_the_test.filled_cas_instances


# %% readers of one camera


def test_pipelines_reading_one_camera_in_parallel_are_refused_when_their_statechart_compiles(
    statechart_executor: StatechartExecutor,
) -> None:
    with pytest.raises(CameraReadAtTheSameTime):
        compile_statechart_holding(
            statechart_executor=statechart_executor,
            node=Sequence(
                nodes=[
                    Parallel(
                        nodes=[
                            pipeline_reading_the_camera_of_the_test(
                                nodes=[CameraReaderNode()]
                            ),
                            pipeline_reading_the_camera_of_the_test(
                                nodes=[CameraReaderNode()]
                            ),
                        ]
                    )
                ]
            ),
        )


def test_readers_of_one_pipeline_reading_in_parallel_are_refused_when_their_statechart_compiles(
    statechart_executor: StatechartExecutor,
) -> None:
    with pytest.raises(CameraReadAtTheSameTime):
        compile_statechart_holding(
            statechart_executor=statechart_executor,
            node=pipeline_reading_the_camera_of_the_test(
                nodes=[Parallel(nodes=[CameraReaderNode(), CameraReaderNode()])]
            ),
        )


def test_pipelines_reading_one_camera_one_after_another_each_read_a_frame_of_their_own(
    statechart_executor: StatechartExecutor,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    first_pipeline = pipeline_reading_the_camera_of_the_test(nodes=[CameraReaderNode()])
    second_pipeline = pipeline_reading_the_camera_of_the_test(
        nodes=[CameraReaderNode()]
    )
    camera_of_the_test.has_unread_frame = True
    compile_statechart_holding(
        statechart_executor=statechart_executor,
        node=Sequence(nodes=[first_pipeline, second_pipeline]),
    )
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: first_pipeline.life_cycle_state.is_terminal,
    )

    camera_of_the_test.has_unread_frame = True
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: second_pipeline.life_cycle_state.is_terminal,
    )

    assert [
        first_pipeline.cas,
        second_pipeline.cas,
    ] == camera_of_the_test.filled_cas_instances


def test_pipelines_reading_two_cameras_in_parallel_each_read_their_own_camera(
    statechart_executor: StatechartExecutor,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
    second_camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    camera_of_the_test.has_unread_frame = True
    second_camera_of_the_test.has_unread_frame = True
    first_pipeline = pipeline_reading_the_camera_of_the_test(nodes=[CameraReaderNode()])
    second_pipeline = PerceptionPipeline(
        camera_name=CameraName.SECOND_CAMERA_OF_THE_TEST, nodes=[CameraReaderNode()]
    )

    run_until_ended(
        statechart_executor=statechart_executor,
        node=Sequence(nodes=[Parallel(nodes=[first_pipeline, second_pipeline])]),
    )

    assert [
        camera_of_the_test.filled_cas_instances,
        second_camera_of_the_test.filled_cas_instances,
    ] == [[first_pipeline.cas], [second_pipeline.cas]]


# %% the cameras of the perception context


def test_a_perception_context_finds_the_camera_it_holds_under_its_name() -> None:
    camera = CameraDeliveringFramesOfTheTest()
    perception_context = PerceptionContext(
        camera_interfaces={CameraName.CAMERA_OF_THE_TEST: camera}
    )

    found_camera = perception_context.find_camera_interface(
        camera_name=CameraName.CAMERA_OF_THE_TEST
    )

    assert found_camera is camera


def test_a_perception_context_raises_for_a_camera_it_does_not_hold() -> None:
    with pytest.raises(UnknownCamera):
        PerceptionContext(camera_interfaces={}).find_camera_interface(
            camera_name=CameraName.CAMERA_NOBODY_ADDED
        )


def test_a_pipeline_naming_a_camera_nobody_added_is_refused_when_its_statechart_compiles(
    statechart_executor: StatechartExecutor,
) -> None:
    with pytest.raises(UnknownCamera):
        compile_statechart_holding(
            statechart_executor=statechart_executor,
            node=PerceptionPipeline(
                camera_name=CameraName.CAMERA_NOBODY_ADDED, nodes=[CameraReaderNode()]
            ),
        )
