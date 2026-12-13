"""
Tests that Giskard announces the statechart of the running goal and notices when the
client of that goal stopped announcing it.
"""

from __future__ import annotations

import time
from uuid import uuid4

import pytest
from typing_extensions import Callable

from cramph.ros.statechart_presence import PeerAnnouncement, StatechartPresence
from giskardpy.middleware.ros2.client_presence import ClientWatchdog
from giskardpy.middleware.ros2.exceptions import NoWatchedClientError
from krrood_synchronization.messages import Sender

from ...cramph_test.test_ros.test_statechart_presence import (
    announcement_message,
    let_announcements_stop,
    stepping_presence,
)

# %% helpers


def wait_until(condition: Callable[[], bool], timeout: float = 5.0) -> bool:
    """
    Give the ros graph time to catch up with what a test just did.
    """
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(0.01)
    return condition()


def goal_of_a_client() -> PeerAnnouncement:
    """
    :return: The client and the statechart of a goal.
    """
    return PeerAnnouncement(
        statechart_id=uuid4(), peer=Sender(node_name="some_client", process_id=1234)
    )


def announce(*, presence: StatechartPresence, goal: PeerAnnouncement) -> None:
    """
    Let `presence` hear that the client of `goal` runs its statechart.
    """
    presence.receive_announcement(
        announcement_message(statechart_id=goal.statechart_id, peer=goal.peer)
    )


# %% watching the client of a goal


def test_watching_a_goal_announces_its_statechart(
    stepping_presence: StatechartPresence,
) -> None:
    goal = goal_of_a_client()

    ClientWatchdog(presence=stepping_presence).watch(goal=goal)

    assert stepping_presence.announced_statechart_ids == {goal.statechart_id}


def test_a_client_that_never_announced_itself_is_never_reported_gone(
    stepping_presence: StatechartPresence,
) -> None:
    """
    Stopping a goal because Giskard does not hear its client would break every client
    that Giskard simply cannot see.
    """
    watchdog = ClientWatchdog(presence=stepping_presence)
    watchdog.watch(goal=goal_of_a_client())

    let_announcements_stop(stepping_presence)

    assert not watchdog.is_client_gone()


def test_a_client_that_left_is_reported_gone(
    stepping_presence: StatechartPresence,
) -> None:
    goal = goal_of_a_client()
    watchdog = ClientWatchdog(presence=stepping_presence)
    watchdog.watch(goal=goal)
    announce(presence=stepping_presence, goal=goal)

    let_announcements_stop(stepping_presence)

    assert watchdog.is_client_gone()
    assert watchdog.client == goal.peer


def test_a_client_that_keeps_announcing_itself_is_not_gone(
    stepping_presence: StatechartPresence,
) -> None:
    goal = goal_of_a_client()
    watchdog = ClientWatchdog(presence=stepping_presence)
    watchdog.watch(goal=goal)
    half_a_timeout = stepping_presence.timeout.total_seconds() / 2
    announce(presence=stepping_presence, goal=goal)
    stepping_presence.clock.advance(seconds=half_a_timeout)
    announce(presence=stepping_presence, goal=goal)

    stepping_presence.clock.advance(seconds=half_a_timeout)

    assert not watchdog.is_client_gone()


def test_a_client_that_stopped_announcing_itself_is_gone_a_timeout_after_its_last_announcement(
    stepping_presence: StatechartPresence,
) -> None:
    goal = goal_of_a_client()
    watchdog = ClientWatchdog(presence=stepping_presence)
    watchdog.watch(goal=goal)
    half_a_timeout = stepping_presence.timeout.total_seconds() / 2
    announce(presence=stepping_presence, goal=goal)
    stepping_presence.clock.advance(seconds=half_a_timeout)
    announce(presence=stepping_presence, goal=goal)

    let_announcements_stop(stepping_presence)

    assert watchdog.is_client_gone()


def test_a_finished_goal_stops_being_announced_and_watched(
    stepping_presence: StatechartPresence,
) -> None:
    goal = goal_of_a_client()
    watchdog = ClientWatchdog(presence=stepping_presence)
    watchdog.watch(goal=goal)
    announce(presence=stepping_presence, goal=goal)

    watchdog.stop_watching()
    let_announcements_stop(stepping_presence)

    assert watchdog.watched_goal is None
    assert stepping_presence.announced_statechart_ids == set()
    assert not watchdog.is_client_gone()


def test_the_client_of_no_goal_cannot_be_asked_for(
    stepping_presence: StatechartPresence,
) -> None:
    watchdog = ClientWatchdog(presence=stepping_presence)

    with pytest.raises(NoWatchedClientError):
        watchdog.client
