"""
The ROS 2 topic the updates of every statechart travel on, and the synchronizers that
keep copies of a statechart in step over it.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from enum import StrEnum
from uuid import UUID

from cramph.statechart import Statechart
from cramph.statechart_stream import StatechartSynchronizer
from krrood_synchronization.exceptions import DivergedFromPublisherError
from krrood_synchronization.messages import Message, ReceivedMessage
from krrood_synchronization.ros.topic_connection import TopicConnection

# %% the topic


class StatechartTopicName(StrEnum):
    """
    The topics statechart updates travel on.
    """

    UPDATES = "/cramph/statechart_updates"
    """
    The topic the updates of every statechart travel on.
    """


@dataclass(kw_only=True)
class StatechartTopic(TopicConnection):
    """
    A process's connection to the topic the updates of every statechart travel on. It
    hands each update to the synchronizer of the process that keeps the statechart it
    names in step, unless that synchronizer published it, and ignores the updates of the
    other statecharts.
    """

    topic_name: str = StatechartTopicName.UPDATES
    """
    The topic the updates of every statechart travel on.
    """

    _synchronizers: dict[UUID, StatechartSynchronizerOnTopic] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The synchronizers of the process, by the id of the statechart each keeps in step.
    """

    _registration_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    """
    Guards :attr:`_synchronizers`, which the thread receiving the updates reads.
    """

    def follow(self, *, synchronizer: StatechartSynchronizerOnTopic) -> None:
        """
        Hand the updates of the statechart `synchronizer` keeps in step to it from now
        on, instead of those of the statechart it kept in step before.
        """
        with self._registration_lock:
            self._synchronizers = {
                statechart_id: registered
                for statechart_id, registered in self._synchronizers.items()
                if registered is not synchronizer
            }
            self._synchronizers[synchronizer.statechart.statechart_id] = synchronizer

    def _receive(self, *, received: ReceivedMessage) -> None:
        with self._registration_lock:
            synchronizer = self._synchronizers.get(received.position.origin.model_id)
        if synchronizer is None or received.position.origin == synchronizer.origin:
            return
        self._hand_over(
            received=received, receiver=synchronizer, handle=synchronizer.receive
        )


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
        self.topic.follow(synchronizer=self)

    def record_divergence(self, *, divergence: DivergedFromPublisherError) -> None:
        """
        Also logs `divergence` on the node of :attr:`topic`, see
        :meth:`~krrood_synchronization.stream_participants.StreamReceiver.record_divergence`.
        """
        super().record_divergence(divergence=divergence)
        self.topic.log_divergence(divergence=divergence)

    def publish(self, *, message: Message) -> None:
        with self._publication_lock:
            self.assign_next_sequence_number(message=message)
            self.topic.send(message=message)
