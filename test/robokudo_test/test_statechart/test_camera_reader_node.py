"""
Tests for :class:`.CameraReaderNode`, which reads a frame from the camera it names and
makes it the current perception frame, and for :class:`.CameraContext`, which holds the
cameras.
"""

from __future__ import annotations

# %% Imports

import pytest
from cramph.composites import Sequence
from cramph.data_types import LifeCycleValue
from cramph.executor import StatechartExecutor

from robokudo.statechart.camera_context import CameraContext
from robokudo.statechart.exceptions import UnknownCamera
from robokudo.statechart.nodes import CameraReaderNode
from robokudo.statechart.perception_frame_context import PerceptionFrameContext
from robokudo.types.core import Query

from ._annotator_mimics import (
    AnnotatorRecordingItsCAS,
    compile_statechart_holding,
    run_sequence_until_ended,
    tick_until,
)
from ._camera_mimics import CameraDeliveringFramesOfTheTest, CameraName

# %% reading a camera


def tick_reader_until_ended(
    *, statechart_executor: StatechartExecutor, reader: CameraReaderNode
) -> None:
    """
    Tick a statechart holding only `reader` until `reader` ended.
    """
    compile_statechart_holding(statechart_executor=statechart_executor, node=reader)
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: reader.life_cycle_state.is_terminal,
    )


def test_a_camera_reader_makes_the_unread_frame_of_its_camera_current(
    statechart_executor: StatechartExecutor,
    perception_frame_context: PerceptionFrameContext,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    camera_of_the_test.has_unread_frame = True
    reader = CameraReaderNode(camera_name=CameraName.CAMERA_OF_THE_TEST)

    tick_reader_until_ended(statechart_executor=statechart_executor, reader=reader)

    assert reader.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert [perception_frame_context.cas] == camera_of_the_test.filled_cas_instances


def test_a_camera_reader_waits_while_its_camera_delivered_no_frame(
    statechart_executor: StatechartExecutor,
    perception_frame_context: PerceptionFrameContext,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    cas_before_the_reader = perception_frame_context.cas
    reader = CameraReaderNode(camera_name=CameraName.CAMERA_OF_THE_TEST)
    compile_statechart_holding(statechart_executor=statechart_executor, node=reader)

    for _ in range(3):
        statechart_executor.tick()

    assert reader.life_cycle_state == LifeCycleValue.RUNNING
    assert perception_frame_context.cas is cas_before_the_reader


def test_a_camera_reader_reads_the_frame_its_camera_delivers_while_it_waits(
    statechart_executor: StatechartExecutor,
    perception_frame_context: PerceptionFrameContext,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    reader = CameraReaderNode(camera_name=CameraName.CAMERA_OF_THE_TEST)
    compile_statechart_holding(statechart_executor=statechart_executor, node=reader)
    statechart_executor.tick()

    camera_of_the_test.has_unread_frame = True
    tick_until(
        statechart_executor=statechart_executor,
        condition=lambda: reader.life_cycle_state.is_terminal,
    )

    assert reader.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert [perception_frame_context.cas] == camera_of_the_test.filled_cas_instances


def test_a_camera_reader_keeps_waiting_while_its_camera_rejects_its_frames(
    statechart_executor: StatechartExecutor,
    perception_frame_context: PerceptionFrameContext,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    camera_of_the_test.has_unread_frame = True
    camera_of_the_test.accepts_frames = False
    cas_before_the_reader = perception_frame_context.cas
    reader = CameraReaderNode(camera_name=CameraName.CAMERA_OF_THE_TEST)
    compile_statechart_holding(statechart_executor=statechart_executor, node=reader)

    for _ in range(3):
        statechart_executor.tick()

    assert reader.life_cycle_state == LifeCycleValue.RUNNING
    assert perception_frame_context.cas is cas_before_the_reader


def test_a_camera_reader_reads_into_the_world_of_its_statechart(
    statechart_executor: StatechartExecutor,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    camera_of_the_test.has_unread_frame = True
    reader = CameraReaderNode(camera_name=CameraName.CAMERA_OF_THE_TEST)

    tick_reader_until_ended(statechart_executor=statechart_executor, reader=reader)

    assert camera_of_the_test.worlds_read_into == [statechart_executor.context.world]


def test_a_frame_a_camera_reader_read_carries_no_query(
    statechart_executor: StatechartExecutor,
    perception_frame_context: PerceptionFrameContext,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    """
    The query of the current perception frame stays out of the next one.
    """
    perception_frame_context.cas.query = Query()
    camera_of_the_test.has_unread_frame = True
    reader = CameraReaderNode(camera_name=CameraName.CAMERA_OF_THE_TEST)

    tick_reader_until_ended(statechart_executor=statechart_executor, reader=reader)

    assert perception_frame_context.cas.query is None


def test_an_annotator_after_a_camera_reader_annotates_the_frame_it_read(
    statechart_executor: StatechartExecutor,
    camera_of_the_test: CameraDeliveringFramesOfTheTest,
) -> None:
    camera_of_the_test.has_unread_frame = True
    reader = CameraReaderNode(camera_name=CameraName.CAMERA_OF_THE_TEST)
    annotator = AnnotatorRecordingItsCAS()

    run_sequence_until_ended(
        statechart_executor=statechart_executor,
        sequence=Sequence(nodes=[reader, annotator]),
    )

    assert annotator.annotated_cas_instances == camera_of_the_test.filled_cas_instances


def test_a_camera_reader_requires_the_camera_context() -> None:
    assert CameraContext in CameraReaderNode.required_context_extensions


# %% the camera context


def test_a_camera_context_finds_the_camera_it_holds_under_its_name() -> None:
    camera = CameraDeliveringFramesOfTheTest()
    camera_context = CameraContext(
        camera_interfaces={CameraName.CAMERA_OF_THE_TEST: camera}
    )

    found_camera = camera_context.find_camera_interface(
        camera_name=CameraName.CAMERA_OF_THE_TEST
    )

    assert found_camera is camera


def test_a_camera_context_raises_for_a_camera_it_does_not_hold() -> None:
    with pytest.raises(UnknownCamera):
        CameraContext().find_camera_interface(
            camera_name=CameraName.CAMERA_NOBODY_ADDED
        )
