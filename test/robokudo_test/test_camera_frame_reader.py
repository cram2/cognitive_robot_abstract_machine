"""
Tests for :class:`.CameraFrameReader`, which reads the unread frame of its camera into a
fresh CAS and otherwise tells why it read none.
"""

from __future__ import annotations

# %% Imports

from semantic_digital_twin.world import World

from robokudo.cas import CAS
from robokudo.io.camera_frame_reader import CameraFrameReader, FrameNotRead

from .test_statechart._camera_mimics import CameraDeliveringFramesOfTheTest

# %% reading a frame


def test_a_frame_reader_reads_the_unread_frame_of_its_camera_into_a_fresh_cas() -> None:
    camera = CameraDeliveringFramesOfTheTest(has_unread_frame=True)

    read = CameraFrameReader(camera_interface=camera).read_new_frame(world=World())

    assert isinstance(read, CAS)
    assert [read] == camera.filled_cas_instances


def test_a_frame_reader_reads_nothing_new_while_its_camera_holds_no_unread_frame() -> (
    None
):
    camera = CameraDeliveringFramesOfTheTest()

    read = CameraFrameReader(camera_interface=camera).read_new_frame(world=World())

    assert read is FrameNotRead.NOTHING_NEW
    assert camera.filled_cas_instances == []


def test_a_frame_reader_tells_a_frame_its_camera_rejected_from_no_new_frame() -> None:
    camera = CameraDeliveringFramesOfTheTest(
        has_unread_frame=True, accepts_frames=False
    )

    read = CameraFrameReader(camera_interface=camera).read_new_frame(world=World())

    assert read is FrameNotRead.REJECTED
