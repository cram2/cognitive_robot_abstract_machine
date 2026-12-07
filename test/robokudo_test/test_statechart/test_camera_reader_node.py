"""
Tests for :class:`.CameraReaderNode`, which reads a frame from the camera of its
perception pipeline and makes it the pipeline's perception frame, and for finding that
camera in the :class:`.PerceptionFrameContext`.
"""

from __future__ import annotations

# %% Imports

import pytest
from cramph.data_types import LifeCycleValue
from cramph.executor import StatechartExecutor

from robokudo.statechart.exceptions import NoPerceptionFrameCaptured, UnknownCamera
from robokudo.statechart.nodes import CameraReaderNode, PerceptionPipeline
from robokudo.statechart.perception_frame_context import PerceptionFrameContext

from ._annotator_mimics import (
    AnnotatorAddingAQuery,
    AnnotatorRecordingItsCAS,
    compile_statechart_holding,
    run_until_ended,
    tick_until,
)
from ._camera_mimics import CameraDeliveringFramesOfTheTest, CameraName

# %% reading the camera of the pipeline


def pipeline_reading_the_camera_of_the_test(
    *, reader: CameraReaderNode
) -> PerceptionPipeline:
    """
    :return: A pipeline on :attr:`.CameraName.CAMERA_OF_THE_TEST` holding only `reader`.
    """
    return PerceptionPipeline(camera_name=CameraName.CAMERA_OF_THE_TEST, nodes=[reader])


def test_a_camera_reader_makes_the_unread_frame_of_its_pipelines_camera_the_pipelines_frame(
    statechart_executor: StatechartExecutor,
    perception_frame_context: PerceptionFrameContext,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    camera_of_the_test.has_unread_frame = True
    reader = CameraReaderNode()
    pipeline = pipeline_reading_the_camera_of_the_test(reader=reader)

    run_until_ended(statechart_executor=statechart_executor, node=pipeline)

    assert reader.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert [
        perception_frame_context.find_cas(pipeline=pipeline)
    ] == camera_of_the_test.filled_cas_instances


def test_a_camera_reader_reads_only_the_camera_its_pipeline_names(
    statechart_executor: StatechartExecutor,
    perception_frame_context: PerceptionFrameContext,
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
    ] == [[], [perception_frame_context.find_cas(pipeline=pipeline)]]


def test_a_camera_reader_waits_while_its_camera_delivered_no_frame(
    statechart_executor: StatechartExecutor,
    perception_frame_context: PerceptionFrameContext,
) -> None:
    reader = CameraReaderNode()
    pipeline = pipeline_reading_the_camera_of_the_test(reader=reader)
    compile_statechart_holding(statechart_executor=statechart_executor, node=pipeline)

    for _ in range(3):
        statechart_executor.tick()

    assert reader.life_cycle_state == LifeCycleValue.RUNNING
    with pytest.raises(NoPerceptionFrameCaptured):
        perception_frame_context.find_cas(pipeline=pipeline)


def test_a_camera_reader_reads_the_frame_its_camera_delivers_while_it_waits(
    statechart_executor: StatechartExecutor,
    perception_frame_context: PerceptionFrameContext,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    reader = CameraReaderNode()
    pipeline = pipeline_reading_the_camera_of_the_test(reader=reader)
    compile_statechart_holding(statechart_executor=statechart_executor, node=pipeline)
    statechart_executor.tick()

    camera_of_the_test.has_unread_frame = True
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: reader.life_cycle_state.is_terminal,
    )

    assert reader.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert [
        perception_frame_context.find_cas(pipeline=pipeline)
    ] == camera_of_the_test.filled_cas_instances


def test_a_camera_reader_keeps_waiting_while_its_camera_rejects_its_frames(
    statechart_executor: StatechartExecutor,
    perception_frame_context: PerceptionFrameContext,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    camera_of_the_test.has_unread_frame = True
    camera_of_the_test.accepts_frames = False
    reader = CameraReaderNode()
    pipeline = pipeline_reading_the_camera_of_the_test(reader=reader)
    compile_statechart_holding(statechart_executor=statechart_executor, node=pipeline)

    for _ in range(3):
        statechart_executor.tick()

    assert reader.life_cycle_state == LifeCycleValue.RUNNING
    with pytest.raises(NoPerceptionFrameCaptured):
        perception_frame_context.find_cas(pipeline=pipeline)


def test_a_camera_reader_reads_into_the_world_of_its_statechart(
    statechart_executor: StatechartExecutor,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    camera_of_the_test.has_unread_frame = True

    run_until_ended(
        statechart_executor=statechart_executor,
        node=pipeline_reading_the_camera_of_the_test(reader=CameraReaderNode()),
    )

    assert camera_of_the_test.worlds_read_into == [statechart_executor.context.world]


def test_a_frame_a_camera_reader_read_carries_no_query_of_the_frame_before(
    statechart_executor: StatechartExecutor,
    perception_frame_context: PerceptionFrameContext,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    camera_of_the_test.has_unread_frame = True
    first_reader = CameraReaderNode()
    second_reader = CameraReaderNode()
    pipeline = PerceptionPipeline(
        camera_name=CameraName.CAMERA_OF_THE_TEST,
        nodes=[first_reader, AnnotatorAddingAQuery(), second_reader],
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

    assert perception_frame_context.find_cas(pipeline=pipeline).query is None


def test_an_annotator_after_a_camera_reader_annotates_the_frame_it_read(
    statechart_executor: StatechartExecutor,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    camera_of_the_test.has_unread_frame = True
    annotator = AnnotatorRecordingItsCAS()

    run_until_ended(
        statechart_executor=statechart_executor,
        node=PerceptionPipeline(
            camera_name=CameraName.CAMERA_OF_THE_TEST,
            nodes=[CameraReaderNode(), annotator],
        ),
    )

    assert annotator.annotated_cas_instances == camera_of_the_test.filled_cas_instances


# %% the cameras of the perception frame context


def test_a_perception_frame_context_finds_the_camera_it_holds_under_its_name() -> None:
    camera = CameraDeliveringFramesOfTheTest()
    perception_frame_context = PerceptionFrameContext(
        camera_interfaces={CameraName.CAMERA_OF_THE_TEST: camera}
    )

    found_camera = perception_frame_context.find_camera_interface(
        camera_name=CameraName.CAMERA_OF_THE_TEST
    )

    assert found_camera is camera


def test_a_perception_frame_context_raises_for_a_camera_it_does_not_hold() -> None:
    with pytest.raises(UnknownCamera):
        PerceptionFrameContext(camera_interfaces={}).find_camera_interface(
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
