"""
Tests that the peers of a statechart announce it while they run it and notice a peer
that stopped announcing it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import timedelta
from threading import Event
from uuid import UUID, uuid4

import rclpy
import std_msgs.msg
from rclpy.node import Node
from rclpy.timer import Timer
from typing_extensions import Iterator

import pytest
from cramph.ros.statechart_presence import PeerAnnouncement, StatechartPresence
from krrood.adapters.json_serializer import to_json
from krrood_synchronization.messages import Sender

from ..dataset.stepping_clock import SteppingClock
from ...krrood_synchronization_test.test_topic_synchronizer import (
    unique_topic,
    wait_until,
)

# %% helpers


def announcement_message(*, statechart_id: UUID, peer: Sender) -> std_msgs.msg.String:
    """
    :return: The message `peer` sends to announce that it runs `statechart_id`.
    """
    return std_msgs.msg.String(
        data=json.dumps(
            to_json(PeerAnnouncement(statechart_id=statechart_id, peer=peer))
        )
    )


def let_announcements_stop(presence: StatechartPresence) -> None:
    """
    Advance the clock of `presence` past its timeout, as if the other peers had stopped
    announcing themselves.
    """
    presence.clock.advance(seconds=presence.timeout.total_seconds() + 0.01)


@dataclass(kw_only=True)
class BusyDefaultCallbackGroup:
    """
    Keeps the default callback group of a node occupied until released, standing in for
    the stream of world updates a node applies while a motion runs.
    """

    node: Node
    """
    The node whose default callback group is kept busy.
    """

    started: Event = field(init=False, default_factory=Event)
    """
    Set once the blocking callback runs.
    """

    released: Event = field(init=False, default_factory=Event)
    """
    Set to let the blocking callback return.
    """

    timer: Timer = field(init=False)
    """
    The timer whose callback blocks.
    """

    def __post_init__(self) -> None:
        self.timer = self.node.create_timer(0.01, self.block)

    def block(self) -> None:
        """
        Occupy the default callback group until released.
        """
        self.started.set()
        self.released.wait()

    def release(self) -> None:
        """
        Let the blocking callback return and stop it from being called again.
        """
        self.released.set()
        self.node.destroy_timer(self.timer)


@dataclass(kw_only=True)
class TwoPeers:
    """
    The presences of two peers of one statechart, announcing on a topic of their own.
    """

    statechart_id: UUID
    """
    The statechart both run.
    """

    watching: StatechartPresence
    """
    The presence of the peer that watches the other.
    """

    announcing: StatechartPresence
    """
    The presence of the peer that announces itself, on a node nobody spins.
    """


@pytest.fixture
def two_peers(rclpy_node: Node) -> Iterator[TwoPeers]:
    topic_name = unique_topic(scenario="statechart_presence")
    announcing_node = rclpy.create_node("announcing_peer")
    watching = StatechartPresence(
        node=rclpy_node,
        peer=Sender(node_name=rclpy_node.get_name(), process_id=1),
        topic_name=topic_name,
    )
    announcing = StatechartPresence(
        node=announcing_node,
        peer=Sender(node_name=announcing_node.get_name(), process_id=2),
        topic_name=topic_name,
        period=timedelta(milliseconds=10),
    )
    yield TwoPeers(statechart_id=uuid4(), watching=watching, announcing=announcing)
    announcing.stop()
    watching.stop()
    announcing_node.destroy_node()


@pytest.fixture
def stepping_presence(rclpy_node: Node) -> Iterator[StatechartPresence]:
    """
    A presence whose clock only the test moves, on a topic of its own.
    """
    presence = StatechartPresence(
        node=rclpy_node,
        peer=Sender(node_name="this_peer", process_id=1),
        topic_name=unique_topic(scenario="statechart_presence"),
        clock=SteppingClock(),
    )
    yield presence
    presence.stop()


def other_peer(*, node_name: str = "other_peer") -> Sender:
    """
    :return: A peer other than the one of :func:`stepping_presence`.
    """
    return Sender(node_name=node_name, process_id=7)


# %% announcing a statechart


def test_a_peer_hears_the_announcement_of_another(two_peers: TwoPeers) -> None:
    two_peers.watching.start_announcing(statechart_id=two_peers.statechart_id)

    two_peers.announcing.start_announcing(statechart_id=two_peers.statechart_id)

    assert wait_until(
        condition=lambda: (
            PeerAnnouncement(
                statechart_id=two_peers.statechart_id, peer=two_peers.announcing.peer
            )
            in two_peers.watching.last_announcements
        )
    )


def test_a_peer_that_stopped_announcing_departs(two_peers: TwoPeers) -> None:
    two_peers.watching.start_announcing(statechart_id=two_peers.statechart_id)
    two_peers.announcing.start_announcing(statechart_id=two_peers.statechart_id)
    two_peers.watching.timeout = timedelta(milliseconds=200)
    assert wait_until(
        condition=lambda: (
            PeerAnnouncement(
                statechart_id=two_peers.statechart_id, peer=two_peers.announcing.peer
            )
            in two_peers.watching.last_announcements
        )
    )

    two_peers.announcing.stop_announcing(statechart_id=two_peers.statechart_id)

    assert wait_until(
        condition=lambda: (
            two_peers.watching.departed_peers(statechart_id=two_peers.statechart_id)
            == [two_peers.announcing.peer]
        )
    )


def test_a_peer_does_not_watch_itself(
    stepping_presence: StatechartPresence,
) -> None:
    statechart_id = uuid4()
    stepping_presence.start_announcing(statechart_id=statechart_id)
    stepping_presence.receive_announcement(
        announcement_message(statechart_id=statechart_id, peer=stepping_presence.peer)
    )

    let_announcements_stop(stepping_presence)

    assert stepping_presence.departed_peers(statechart_id=statechart_id) == []


# %% which peers departed


def test_a_peer_that_keeps_announcing_stays(
    stepping_presence: StatechartPresence,
) -> None:
    statechart_id = uuid4()
    stepping_presence.start_announcing(statechart_id=statechart_id)

    for _ in range(5):
        stepping_presence.receive_announcement(
            announcement_message(statechart_id=statechart_id, peer=other_peer())
        )
        stepping_presence.clock.advance(
            seconds=stepping_presence.timeout.total_seconds()
        )

    assert stepping_presence.departed_peers(statechart_id=statechart_id) == []


def test_a_peer_that_never_announced_never_departs(
    stepping_presence: StatechartPresence,
) -> None:
    """
    A peer that cannot see the others' announcements must not cancel what they run.
    """
    statechart_id = uuid4()
    stepping_presence.start_announcing(statechart_id=statechart_id)

    let_announcements_stop(stepping_presence)

    assert stepping_presence.departed_peers(statechart_id=statechart_id) == []


def test_announcing_one_statechart_says_nothing_about_another(
    stepping_presence: StatechartPresence,
) -> None:
    statechart_id = uuid4()
    stepping_presence.start_announcing(statechart_id=statechart_id)
    stepping_presence.receive_announcement(
        announcement_message(statechart_id=uuid4(), peer=other_peer())
    )

    let_announcements_stop(stepping_presence)

    assert stepping_presence.departed_peers(statechart_id=statechart_id) == []


def test_a_peer_of_an_earlier_run_of_the_statechart_is_forgotten(
    stepping_presence: StatechartPresence,
) -> None:
    """
    A statechart compiled again keeps its id, and the peers of its last run stopped
    announcing it while it did not run.
    """
    statechart_id = uuid4()
    stepping_presence.receive_announcement(
        announcement_message(statechart_id=statechart_id, peer=other_peer())
    )
    let_announcements_stop(stepping_presence)

    stepping_presence.start_announcing(statechart_id=statechart_id)

    assert stepping_presence.departed_peers(statechart_id=statechart_id) == []


def test_a_peer_heard_just_before_this_one_started_announcing_is_watched(
    stepping_presence: StatechartPresence,
) -> None:
    """
    A client announces the statechart before Giskard accepts its goal, and a client that
    dies right after must still be noticed.
    """
    statechart_id = uuid4()
    stepping_presence.receive_announcement(
        announcement_message(statechart_id=statechart_id, peer=other_peer())
    )
    stepping_presence.start_announcing(statechart_id=statechart_id)

    let_announcements_stop(stepping_presence)

    assert stepping_presence.departed_peers(statechart_id=statechart_id) == [
        other_peer()
    ]


# %% announcing while the node is busy or not spun


@dataclass(kw_only=True)
class BusyPeerAndAnother:
    """
    A peer whose node is busy and another peer, both announcing one statechart.
    """

    statechart_id: UUID
    """
    The statechart both announce.
    """

    busy: BusyDefaultCallbackGroup
    """
    Keeps the node of :attr:`busy_peer` busy.
    """

    busy_peer: StatechartPresence
    """
    The presence of the peer whose node is busy.
    """

    other: StatechartPresence
    """
    The presence of the peer whose node is free.
    """


@pytest.fixture
def busy_peer_and_another(rclpy_node: Node) -> Iterator[BusyPeerAndAnother]:
    topic_name = unique_topic(scenario="statechart_presence")
    other_node = rclpy.create_node("free_peer")
    busy = BusyDefaultCallbackGroup(node=rclpy_node)
    busy_peer = StatechartPresence(
        node=rclpy_node,
        peer=Sender(node_name=rclpy_node.get_name(), process_id=1),
        topic_name=topic_name,
        period=timedelta(milliseconds=10),
    )
    other = StatechartPresence(
        node=other_node,
        peer=Sender(node_name=other_node.get_name(), process_id=2),
        topic_name=topic_name,
        period=timedelta(milliseconds=10),
    )
    statechart_id = uuid4()
    busy_peer.start_announcing(statechart_id=statechart_id)
    other.start_announcing(statechart_id=statechart_id)
    yield BusyPeerAndAnother(
        statechart_id=statechart_id, busy=busy, busy_peer=busy_peer, other=other
    )
    busy.release()
    busy_peer.stop()
    other.stop()
    other_node.destroy_node()


def test_a_peer_announces_and_hears_while_its_node_is_busy(
    busy_peer_and_another: BusyPeerAndAnother,
) -> None:
    """
    A busy callback of a peer's node does not make it look gone, nor the others.
    """
    peers = busy_peer_and_another
    assert wait_until(condition=peers.busy.started.is_set)

    assert wait_until(
        condition=lambda: (
            PeerAnnouncement(statechart_id=peers.statechart_id, peer=peers.other.peer)
            in peers.busy_peer.last_announcements
            and PeerAnnouncement(
                statechart_id=peers.statechart_id, peer=peers.busy_peer.peer
            )
            in peers.other.last_announcements
        )
    )


# %% the statecharts other peers run


def test_the_current_announcements_name_the_statecharts_other_peers_run(
    stepping_presence: StatechartPresence,
) -> None:
    """
    A presence that announces nothing itself, as an inspector's, still hears the others.
    """
    statechart_id = uuid4()

    stepping_presence.receive_announcement(
        announcement_message(statechart_id=statechart_id, peer=other_peer())
    )

    assert stepping_presence.current_announcements() == [
        PeerAnnouncement(statechart_id=statechart_id, peer=other_peer())
    ]


def test_an_announcement_older_than_the_timeout_is_not_current(
    stepping_presence: StatechartPresence,
) -> None:
    stepping_presence.receive_announcement(
        announcement_message(statechart_id=uuid4(), peer=other_peer())
    )

    let_announcements_stop(stepping_presence)

    assert stepping_presence.current_announcements() == []


# %% stopping


def test_a_stopped_presence_leaves_no_thread_behind(
    stepping_presence: StatechartPresence,
) -> None:
    stepping_presence.stop()

    assert not stepping_presence.heartbeat_node.thread.is_alive()


def test_stopping_does_nothing_the_second_time(
    stepping_presence: StatechartPresence,
) -> None:
    stepping_presence.stop()

    stepping_presence.stop()


def test_an_announcement_due_after_stop_is_dropped(
    stepping_presence: StatechartPresence,
) -> None:
    """
    The timer may already have handed an announcement to the thread when the peer stops,
    and a callback that raises there stops that thread for good.
    """
    stepping_presence.start_announcing(statechart_id=uuid4())
    stepping_presence.stop()

    stepping_presence.announce()
