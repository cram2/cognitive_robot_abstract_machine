"""
The ROS 2 topic the updates of every statechart travel on, and the synchronizers that
keep copies of a statechart in step over it.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from cramph.statechart import Statechart
from cramph.statechart_stream import StatechartSynchronizer
from krrood_synchronization.exceptions import DivergedFromPublisherError
from krrood_synchronization.messages import Message
from krrood_synchronization.ros.topic_connection import SharedTopicConnection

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
        Also logs `divergence` on the node of :attr:`topic`, see
        :meth:`~krrood_synchronization.stream_participants.StreamReceiver.record_divergence`.
        """
        super().record_divergence(divergence=divergence)
        self.topic.log_divergence(divergence=divergence)

    def publish(self, *, message: Message) -> None:
        with self._publication_lock:
            self.assign_next_sequence_number(message=message)
            self.topic.send(message=message)
