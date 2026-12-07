"""
Tests for :meth:`.CameraInterface.read_new_frame`, which reads the unread frame of a
camera into a fresh CAS and otherwise tells why it read none.
"""

from __future__ import annotations

# %% Imports

from semantic_digital_twin.world import World

from robokudo.cas import CAS
from robokudo.io.camera_interface import FrameNotRead

from .dataset.camera_mimics import CameraDeliveringFramesOfTheTest

# %% reading a frame


def test_a_camera_reads_its_unread_frame_into_a_fresh_cas() -> None:
    camera = CameraDeliveringFramesOfTheTest(has_unread_frame=True)

    read = camera.read_new_frame(world=World())

    assert isinstance(read, CAS)
    assert [read] == camera.filled_cas_instances


def test_a_camera_reads_nothing_new_while_it_holds_no_unread_frame() -> None:
    camera = CameraDeliveringFramesOfTheTest()

    read = camera.read_new_frame(world=World())

    assert read is FrameNotRead.NOTHING_NEW
    assert camera.filled_cas_instances == []


def test_a_camera_tells_a_frame_it_rejected_from_no_new_frame() -> None:
    camera = CameraDeliveringFramesOfTheTest(
        has_unread_frame=True, accepts_frames=False
    )

    read = camera.read_new_frame(world=World())

    assert read is FrameNotRead.REJECTED
