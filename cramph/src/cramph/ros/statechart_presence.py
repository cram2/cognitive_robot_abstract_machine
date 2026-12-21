"""
The presence of the peers of a statechart: every peer announces the statecharts it runs,
so that the others notice a peer that left while they still run with it.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import timedelta
from threading import Lock, Thread
from uuid import UUID

import rclpy
import std_msgs.msg
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.publisher import Publisher
from rclpy.subscription import Subscription
from rclpy.timer import Timer
from typing_extensions import Callable

from cramph.ros.statechart_topic import StatechartTopicName
from cramph.statechart_run import PeerPresence
from krrood.adapters.json_serializer import from_json, to_json
from krrood.patterns.called_positionally import called_positionally
from krrood_synchronization.messages import Sender

# %% where announcements are sent and received


@dataclass(kw_only=True)
class HeartbeatNode:
    """
    A node that carries nothing but announcements and is spun by a thread of its own.

    Announcements must keep flowing while the node they speak for is busy: its executor
    can be out of free threads for seconds, and an announcement that waits behind its
    other callbacks makes a present peer look gone.
    """

    owner: Node
    """
    The node the announcements speak for.
    """

    node: Node = field(init=False)
    """
    The node the announcements are sent and received on.
    """

    executor: SingleThreadedExecutor = field(init=False)
    """
    Executor that serves nothing but :attr:`node`.
    """

    thread: Thread = field(init=False)
    """
    Thread that spins :attr:`executor`.
    """

    def __post_init__(self) -> None:
        """
        Create :attr:`node` beside :attr:`owner` and start spinning it on
        :attr:`thread`.
        """
        self.node = rclpy.create_node(
            f"{self.owner.get_name()}_heartbeat",
            context=self.owner.context,
            namespace=self.owner.get_namespace(),
            start_parameter_services=False,
        )
        self.executor = SingleThreadedExecutor(context=self.owner.context)
        self.executor.add_node(self.node)
        self.thread = Thread(
            target=self.executor.spin,
            daemon=True,
            name=f"{self.node.get_name()} spin",
        )
        self.thread.start()

    def stop(self) -> None:
        """
        Stop the thread and destroy the node with everything created on it.

        Does nothing if already stopped.
        """
        self.executor.shutdown()
        self.thread.join()
        self.node.destroy_node()


# %% what a peer announces


@dataclass(kw_only=True, frozen=True)
class PeerAnnouncement:
    """
    A peer saying that it still runs a statechart.
    """

    statechart_id: UUID
    """
    The statechart the peer runs, see
    :attr:`~cramph.statechart.Statechart.statechart_id`.
    """

    peer: Sender
    """
    The peer, as it names itself in the updates it publishes.
    """


# %% announcing and watching the peers of a statechart


@dataclass(kw_only=True)
class StatechartPresence(PeerPresence):
    """
    Announces the statecharts :attr:`peer` runs and tells which other peers of a
    statechart stopped announcing it, on a thread of its own, over ROS.
    """

    node: Node
    """
    The node of the process of :attr:`peer`.
    """

    peer: Sender
    """
    The peer this presence announces.
    """

    period: timedelta = timedelta(seconds=1)
    """
    Time between two announcements of a statechart.
    """

    timeout: timedelta = timedelta(seconds=3)
    """
    Time without an announcement after which a peer counts as gone.

    .. warning::
        Keep it well above the :attr:`period` of the other peers: a value close to it
        turns a busy process into a cancelled statechart.
    """

    topic_name: str = StatechartTopicName.PRESENCE
    """
    The topic the announcements travel on.
    """

    clock: Callable[[], float] = field(default=time.monotonic, repr=False)
    """
    Reads the time the announcements are dated with.
    """

    announced_statechart_ids: set[UUID] = field(init=False, default_factory=set)
    """
    The statecharts :attr:`peer` runs, which it announces.
    """

    last_announcements: dict[PeerAnnouncement, float] = field(
        init=False, default_factory=dict
    )
    """
    When each other peer announced each statechart last.
    """

    heartbeat_node: HeartbeatNode = field(init=False)
    """
    Sends and receives the announcements, so none waits while :attr:`node` is busy.
    """

    publisher: Publisher = field(init=False)
    """
    Publisher the announcements go out on.
    """

    subscription: Subscription = field(init=False)
    """
    Subscription the announcements of the other peers arrive on.
    """

    timer: Timer = field(init=False)
    """
    Timer that sends the announcements.
    """

    _stopped: bool = field(init=False, default=False, repr=False)
    """
    Whether :meth:`stop` already ran, so a second call does nothing.
    """

    _lock: Lock = field(init=False, default_factory=Lock, repr=False)
    """
    Keeps announcing, receiving and :meth:`stop` apart: the timer and the subscription
    run on the thread of :attr:`heartbeat_node`, and an announcement sent on a destroyed
    publisher raises on that thread.
    """

    def __post_init__(self) -> None:
        """
        Start announcing and receiving on a :class:`HeartbeatNode` of its own.
        """
        self.heartbeat_node = HeartbeatNode(owner=self.node)
        self.publisher = self.heartbeat_node.node.create_publisher(
            std_msgs.msg.String, topic=self.topic_name, qos_profile=10
        )
        self.subscription = self.heartbeat_node.node.create_subscription(
            std_msgs.msg.String,
            topic=self.topic_name,
            callback=self.receive_announcement,
            qos_profile=10,
        )
        self.timer = self.heartbeat_node.node.create_timer(
            self.period.total_seconds(), self.announce
        )

    def start_announcing(self, *, statechart_id: UUID) -> None:
        """
        Also forgets the peers that stopped announcing `statechart_id` before, in an
        earlier run of it, see :meth:`PeerPresence.start_announcing`.
        """
        now = self.clock()
        with self._lock:
            self.announced_statechart_ids.add(statechart_id)
            self.last_announcements = {
                announcement: announced_at
                for announcement, announced_at in self.last_announcements.items()
                if announcement.statechart_id != statechart_id
                or now - announced_at <= self.timeout.total_seconds()
            }
        self.announce()

    def stop_announcing(self, *, statechart_id: UUID) -> None:
        with self._lock:
            self.announced_statechart_ids.discard(statechart_id)

    def announce(self) -> None:
        """
        Announce every statechart :attr:`peer` runs.

        Does nothing once stopped.
        """
        with self._lock:
            if self._stopped:
                return
            for statechart_id in self.announced_statechart_ids:
                announcement = PeerAnnouncement(
                    statechart_id=statechart_id, peer=self.peer
                )
                self.publisher.publish(
                    std_msgs.msg.String(data=json.dumps(to_json(announcement)))
                )

    @called_positionally
    def receive_announcement(self, message: std_msgs.msg.String) -> None:
        """
        Note that the peer that sent `message` still runs the statechart it names.
        """
        announcement = from_json(json.loads(message.data))
        if announcement.peer == self.peer:
            return
        with self._lock:
            self.last_announcements[announcement] = self.clock()

    def departed_peers(self, *, statechart_id: UUID) -> list[Sender]:
        """
        Counts as departed a peer that announced `statechart_id` while this peer ran it,
        or shortly before, but not within :attr:`timeout`, see
        :meth:`PeerPresence.departed_peers`.
        """
        now = self.clock()
        with self._lock:
            return [
                announcement.peer
                for announcement, announced_at in self.last_announcements.items()
                if announcement.statechart_id == statechart_id
                and now - announced_at > self.timeout.total_seconds()
            ]

    def current_announcements(self) -> list[PeerAnnouncement]:
        """
        :return: The announcements of the other peers heard within :attr:`timeout`,
            naming the statecharts they run now.
        """
        now = self.clock()
        with self._lock:
            return [
                announcement
                for announcement, announced_at in self.last_announcements.items()
                if now - announced_at <= self.timeout.total_seconds()
            ]

    def stop(self) -> None:
        """
        Stop announcing and receiving.

        Does nothing if already stopped.
        """
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            self.timer.cancel()
        self.heartbeat_node.stop()
