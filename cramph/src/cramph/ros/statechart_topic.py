"""
The ROS 2 topic the updates of every statechart travel on, and the synchronizers that
keep copies of a statechart in step over it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

from cramph.ros.statechart_fetching import StatechartFetchClient
from cramph.statechart import Statechart
from cramph.statechart_stream import (
    StatechartObserver,
    StatechartSynchronizer,
    TickedStatechartSynchronizer,
)
from krrood_synchronization.exceptions import DivergedFromPublisherError
from krrood_synchronization.messages import Message, Sender
from krrood_synchronization.ros.topic_connection import SharedTopicConnection

# %% the topic


class StatechartTopicName(StrEnum):
    """
    The topics shared by the peers of every statechart.
    """

    UPDATES = "/cramph/statechart_updates"
    """
    The topic the updates of every statechart travel on.
    """

    PRESENCE = "/cramph/statechart_presence"
    """
    The topic every peer announces the statecharts it runs on, see
    :class:`~cramph.ros.statechart_presence.StatechartPresence`.
    """

    RUNS = "cramph/statechart_runs"
    """
    The topic the messages about running statecharts together travel on, relative to the
    namespace of the node, so that only the peers of one robot run a statechart
    together, see :class:`~cramph.ros.statechart_runs.StatechartRunTopic`.
    """


@dataclass(kw_only=True)
class StatechartTopic(SharedTopicConnection):
    """
    A process's connection to the topic the updates of every statechart travel on.
    """

    topic_name: str = StatechartTopicName.UPDATES
    """
    The topic the updates of every statechart travel on.
    """


# %% the synchronizer


@dataclass(kw_only=True)
class StatechartSynchronizerOnTopic(StatechartSynchronizer):
    """
    Keeps a copy of a statechart in step with the copies of other processes over a
    :class:`StatechartTopic`.

    An update that cannot be applied is logged, and its publisher no longer counts as
    caught up with, see
    :meth:`~krrood_synchronization.stream_participants.StreamReceiver.divergence_from`.
    """

    topic: StatechartTopic
    """
    The connection of the process the updates travel through.
    """

    def start_synchronizing(self, *, statechart: Statechart) -> None:
        """
        Also receives the updates of `statechart` from :attr:`topic` from now on, see
        :meth:`StatechartSynchronizer.start_synchronizing`.
        """
        super().start_synchronizing(statechart=statechart)
        self.topic.follow(participant=self)

    def record_divergence(self, *, divergence: DivergedFromPublisherError) -> None:
        """
        Also logs `divergence` on the node of :attr:`topic`, see :meth:`~krr
        ood_synchronization.stream_participants.StreamReceiver.record_divergenc e`.
        """
        super().record_divergence(divergence=divergence)
        self.topic.log_divergence(divergence=divergence)


@dataclass(kw_only=True)
class TickedStatechartSynchronizerOnTopic(
    TickedStatechartSynchronizer, StatechartSynchronizerOnTopic
):
    """
    Keeps the copy of a statechart that its executor ticks in step over a
    :class:`StatechartTopic`, see :class:`TickedStatechartSynchronizer`.
    """

    def publish(self, *, message: Message) -> None:
        with self.numbering_as_next(message=message):
            self.topic.send(message=message)


@dataclass(kw_only=True)
class StatechartObserverOnTopic(StatechartObserver, StatechartSynchronizerOnTopic):
    """
    Observes a statechart other processes run over a
    :class:`StatechartTopic`, as an inspector does, see
    :class:`~cramph.statechart_stream.StatechartObserver`."""

    fetch_client: StatechartFetchClient
    """
    Fetches the snapshot a joined statechart starts from.
    """

    def join(self, *, peer: Sender, statechart_id: UUID) -> None:
        """
        Observe the statechart `statechart_id` from now on, starting from the snapshot
        `peer`, which runs it, serves, and missing none of the updates published while
        the snapshot travels.

        :raises StatechartNotServedError: If `peer` serves no snapshot in time.
        """
        self.topic.start_keeping_messages(model_id=statechart_id)
        try:
            self.start_observing(snapshot=self.fetch_client.fetch_snapshot(peer=peer))
        finally:
            self.topic.stop_keeping_messages(model_id=statechart_id)
