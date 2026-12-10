"""
Stand-ins for what carries a statechart stream between processes and for the other
streams a statechart update builds on, so that the stream is tested without ROS.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property

from cramph.statechart_stream import StatechartSynchronizer
from krrood.adapters.json_serializer import JSONData, to_json
from krrood_synchronization.messages import (
    Message,
    MessageOrigin,
    Sender,
    StreamPosition,
)
from krrood_synchronization.stream_participants import StreamParticipant

# %% carrying the statechart stream


@dataclass(kw_only=True)
class SynchronizerPublishingIntoList(StatechartSynchronizer):
    """
    Publishes the updates of a copy of a statechart into a list, as the JSON a topic
    carries.
    """

    published: list[JSONData] = field(default_factory=list)
    """
    Every update published and not taken yet, oldest first.
    """

    def publish(self, *, message: Message) -> None:
        self.assign_next_sequence_number(message=message)
        self.published.append(json.loads(json.dumps(to_json(message))))

    def take_published(self) -> list[JSONData]:
        """
        :return: Every update published since the last call, oldest first.
        """
        published = self.published
        self.published = []
        return published


# %% another stream


@dataclass(kw_only=True)
class ChangeOfAnotherModel(Message):
    """
    A change of a model other than the statechart, such as a world.
    """


@dataclass(kw_only=True)
class ParticipantOfAnotherStream(StreamParticipant):
    """
    Publishes and receives the changes of a model other than the statechart, such as the
    synchronizer of a world.
    """

    node_name: str
    """
    The name of the node that publishes the changes.
    """

    @cached_property
    def origin(self) -> MessageOrigin:
        return MessageOrigin(sender=Sender(node_name=self.node_name, process_id=0))

    def publish_change(self) -> StreamPosition:
        """
        :return: The position of a change published next in this stream.
        """
        change = ChangeOfAnotherModel(position=StreamPosition(origin=self.origin))
        self.assign_next_sequence_number(message=change)
        return change.position
