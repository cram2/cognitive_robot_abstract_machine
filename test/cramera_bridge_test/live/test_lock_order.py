"""
The order the publisher takes its lock and the world's own in, and what it answers while
another thread holds the world.

semantic_digital_twin announces state and model changes while it holds the world's lock;
a thread holding the publisher's lock that then touches the world must not wait for the
world while the announcement waits for the publisher. Every test runs the threads it
starts with a timeout, so a deadlock fails the test instead of hanging it.
"""

from __future__ import annotations

import threading
import time

import pytest
from typing_extensions import Any, Callable, List

from cramera.http.messages import HttpMethod
from cramera_bridge.export.assets import FileWork
from cramera_bridge.live.bundles import WorldSignature
from cramera_bridge.live.publisher import LivePublisher
from cramera_protocol.bundle.index import ReservedSceneName
from cramera_protocol.live import LiveRoute
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.semantic_annotations import Table
from semantic_digital_twin.world_description.geometry import Box, Scale

from ..recording.threads import (
    DEADLOCK_SECONDS,
    OVERLAP_SECONDS,
    PROBE_SECONDS,
    answered,
    finished,
    held_elsewhere,
    is_free,
)
from .conftest import live_request

# %% world changes


def announce_a_state_change(kitchen) -> None:
    """
    :param kitchen: The kitchen world.
    """
    kitchen.world.notify_state_change()


def announce_a_model_change(kitchen) -> None:
    """
    :param kitchen: The kitchen world.
    """
    with kitchen.world.modify_world():
        kitchen.world.add_semantic_annotation(
            semantic_annotation=Table(
                name=PrefixedName(name="kitchen_table"), root=kitchen.table
            )
        )


def redraw_the_table(kitchen) -> None:
    """
    Change the model so that its signature changes.

    :param kitchen: The kitchen world.
    """
    with kitchen.world.modify_world():
        kitchen.table.visual.shapes[0] = Box(scale=Scale(x=2.0, y=0.6, z=0.05))


# %% lock order


def test_the_publishers_lock_holds_the_worlds_lock_too(publisher, kitchen):
    with publisher.world_lock:
        assert not is_free(kitchen.world.state.world_lock)
    assert is_free(kitchen.world.state.world_lock)


@pytest.mark.parametrize("announce", [announce_a_state_change, announce_a_model_change])
def test_a_request_holding_the_publisher_does_not_deadlock_with_the_simulation(
    publisher, kitchen, announce
):
    handler_holds, simulation_holds = threading.Event(), threading.Event()

    def handle_request() -> None:
        with publisher.world_lock:
            handler_holds.set()
            simulation_holds.wait(OVERLAP_SECONDS)
            with kitchen.world.modify_world():
                pass

    def step_simulation() -> None:
        handler_holds.wait(DEADLOCK_SECONDS)
        with kitchen.world.state.world_lock:
            simulation_holds.set()
            announce(kitchen)

    assert finished(handle_request, step_simulation)


def test_a_timed_acquisition_gives_up_while_another_thread_holds_the_world(
    publisher, kitchen
):
    with held_elsewhere(kitchen.world.state.world_lock):
        assert publisher.world_lock.acquire(timeout=PROBE_SECONDS) is False
        assert is_free(publisher.world_lock.own)
    assert is_free(publisher.world_lock)


def test_a_thread_waiting_while_a_world_is_attached_takes_its_lock_first(
    locations, kitchen
):
    publisher = LivePublisher(locations=locations)
    world_lock = kitchen.world.state.world_lock
    held: List[bool] = []

    def wait_for_the_publisher() -> None:
        with publisher.world_lock:
            held.append(not is_free(world_lock))

    waiter = threading.Thread(target=wait_for_the_publisher, daemon=True)
    with publisher.world_lock:
        waiter.start()
        time.sleep(PROBE_SECONDS)
        publisher.attach(kitchen.world)
    waiter.join(DEADLOCK_SECONDS)
    assert held == [True]


# %% answering while the world is busy


def test_the_information_is_answered_while_another_thread_holds_the_publisher(
    publisher, kitchen, answerer
):
    signature = publisher.info().bundle_signature
    with held_elsewhere(publisher.world_lock):
        assert not is_free(kitchen.world.state.world_lock)
        info = answered(publisher.info)
        answer = answered(
            lambda: answerer.answer(live_request(HttpMethod.GET, LiveRoute.INFO))
        )
    assert info.running is True
    assert info.bundle_signature == signature
    assert answer.status.is_success


def test_the_information_follows_a_body_drawn_anew_in_place(publisher, kitchen):
    before = publisher.info().bundle_signature
    redraw_the_table(kitchen)
    signature = publisher.info().bundle_signature
    assert signature != before
    assert (
        signature == WorldSignature(publisher.model, publisher.selected_robot).digest()
    )


def test_the_information_follows_a_model_change_while_the_world_is_busy(
    publisher, kitchen
):
    before = publisher.info().bundle_signature
    with kitchen.world.modify_world():
        kitchen.world.remove_connection(connection=kitchen.cup.parent_connection)
        kitchen.world.remove_kinematic_structure_entity(
            kinematic_structure_entity=kitchen.cup
        )
    with held_elsewhere(kitchen.world.state.world_lock):
        signature = answered(publisher.info).bundle_signature
    assert signature != before
    assert (
        signature == WorldSignature(publisher.model, publisher.selected_robot).digest()
    )


def test_the_state_is_answered_while_another_thread_holds_the_publisher(
    publisher, kitchen
):
    newest = publisher.current_state().sequence_number
    with held_elsewhere(publisher.world_lock):
        assert answered(publisher.current_state).sequence_number == newest


# %% bundles written outside the lock


def probe_the_file_work(monkeypatch, check: Callable[[], Any]) -> List[Any]:
    """
    :param monkeypatch: Replaces how set-aside file work is done.
    :param check: Called on the writing thread right before a bundle's files are written.
    :return: What each call returned, appended as bundles are written.
    """
    seen: List[Any] = []
    finish = FileWork.finish

    def checked_finish(work: FileWork) -> None:
        seen.append(check())
        finish(work)

    monkeypatch.setattr(FileWork, "finish", checked_finish)
    return seen


def test_the_live_bundle_is_written_while_the_world_goes_on(
    publisher, kitchen, monkeypatch
):
    def world_goes_on() -> tuple:
        return (
            is_free(kitchen.world.state.world_lock),
            is_free(publisher.world_lock),
            finished(lambda: announce_a_state_change(kitchen)),
            answered(publisher.info).bundle_signature,
        )

    seen = probe_the_file_work(monkeypatch, world_goes_on)
    assert publisher.live_scene().scene == ReservedSceneName.LIVE
    assert seen == [(True, True, True, publisher.info().bundle_signature)]


def test_the_recording_bundle_is_written_while_the_world_goes_on(
    publisher, kitchen, monkeypatch
):
    publisher.observe_state_change()
    seen = probe_the_file_work(
        monkeypatch, lambda: is_free(kitchen.world.state.world_lock)
    )
    assert publisher.finish_recording().scene_name == ReservedSceneName.RECORDING
    assert seen == [True]


def test_a_bundle_drafted_before_one_written_since_is_dropped(
    publisher, kitchen, locations
):
    writer = publisher.bundle_writer
    with publisher.world_lock:
        older = writer.live_draft(publisher.model, publisher.selected_robot)
    redraw_the_table(kitchen)
    assert publisher.live_scene().scene == ReservedSceneName.LIVE
    writer.write(older)
    assert writer.shows(publisher.info().bundle_signature)
    assert not writer.shows(older.signature)
