"""
The publisher's lock, which takes the attached world's own lock before its own.

A stand-in world carries its lock where semantic_digital_twin's world does, so these
tests need no CRAM workspace.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from typing_extensions import List, Tuple

from cramera_bridge.live.world_lock import WorldFirstLock

from .threads import (
    DEADLOCK_SECONDS,
    OVERLAP_SECONDS,
    PROBE_SECONDS,
    finished,
    held_elsewhere,
    is_free,
)

# %% a stand-in world


@dataclass
class StandInState:
    """
    A world's state as the lock reads it.
    """

    world_lock: threading.RLock = field(default_factory=threading.RLock)
    """
    The world's own lock.
    """


@dataclass
class StandInWorld:
    """
    A world as the lock reads it.
    """

    state: StandInState = field(default_factory=StandInState)
    """
    Its state, which names the world's own lock.
    """


def attached() -> Tuple[WorldFirstLock, StandInWorld]:
    """
    :return: A lock and the world attached to it.
    """
    lock, world = WorldFirstLock(), StandInWorld()
    with lock.attaching(world):
        pass
    return lock, world


# %% lock order


def test_before_a_world_is_attached_only_the_publishers_own_lock_is_taken():
    lock, world = WorldFirstLock(), StandInWorld()
    with lock:
        assert not is_free(lock.own)
        assert is_free(world.state.world_lock)
    assert is_free(lock.own)


def test_the_lock_holds_the_attached_worlds_lock_too():
    lock, world = attached()
    with lock:
        assert not is_free(world.state.world_lock)
        assert not is_free(lock.own)
    assert is_free(world.state.world_lock)
    assert is_free(lock.own)


def test_the_lock_is_released_as_often_as_it_was_taken():
    lock, world = attached()
    with lock:
        with lock:
            pass
        assert not is_free(world.state.world_lock)
    assert is_free(world.state.world_lock)


def test_a_thread_holding_the_lock_does_not_deadlock_with_a_change_announced_in_the_worlds_lock():
    lock, world = attached()
    handler_holds, simulation_holds = threading.Event(), threading.Event()

    def handle_request() -> None:
        with lock:
            handler_holds.set()
            simulation_holds.wait(OVERLAP_SECONDS)
            with world.state.world_lock:
                pass

    def announce_a_change() -> None:
        handler_holds.wait(DEADLOCK_SECONDS)
        with world.state.world_lock:
            simulation_holds.set()
            with lock:
                pass

    assert finished(handle_request, announce_a_change)


# %% giving up


def test_an_acquisition_gives_up_while_another_thread_holds_the_world():
    lock, world = attached()
    with held_elsewhere(world.state.world_lock):
        assert lock.acquire(timeout=PROBE_SECONDS) is False
        assert lock.acquire(blocking=False) is False
        assert is_free(lock.own)
    assert lock.acquire(blocking=False) is True
    lock.release()
    assert is_free(world.state.world_lock)


def test_an_acquisition_that_gives_up_lets_go_of_the_worlds_lock():
    lock, world = attached()
    with held_elsewhere(lock.own):
        assert lock.acquire(timeout=PROBE_SECONDS) is False
        assert is_free(world.state.world_lock)


# %% attaching


def test_a_thread_waiting_while_a_world_is_attached_takes_its_lock_first():
    lock, world = WorldFirstLock(), StandInWorld()
    held: List[bool] = []

    def wait_for_the_lock() -> None:
        with lock:
            held.append(not is_free(world.state.world_lock))

    waiter = threading.Thread(target=wait_for_the_lock, daemon=True)
    with lock:
        waiter.start()
        time.sleep(PROBE_SECONDS)
        with lock.attaching(world):
            pass
    waiter.join(DEADLOCK_SECONDS)
    assert held == [True]
    assert is_free(world.state.world_lock)
    assert is_free(lock.own)


def test_a_thread_waiting_while_another_world_is_attached_takes_that_worlds_lock():
    lock, first = attached()
    second = StandInWorld()
    held: List[Tuple[bool, bool]] = []

    def wait_for_the_lock() -> None:
        with lock:
            held.append(
                (is_free(first.state.world_lock), is_free(second.state.world_lock))
            )

    waiter = threading.Thread(target=wait_for_the_lock, daemon=True)
    with lock:
        waiter.start()
        time.sleep(PROBE_SECONDS)
        with lock.attaching(second):
            pass
    waiter.join(DEADLOCK_SECONDS)
    assert held == [(True, False)]
