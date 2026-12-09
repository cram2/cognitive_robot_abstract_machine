"""
Stand-ins for what carries a statechart stream between processes and for the other
streams a statechart update builds on, so that the stream is tested without ROS.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import timedelta
from functools import cached_property
from uuid import UUID

from cramph.statechart import Statechart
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


# %% a statechart replaced while an update arrives


@dataclass(kw_only=True, eq=False)
class StatechartIdReplacingTheStatechart:
    """
    Stands in for the statechart id an update names, and the first time it is compared
    lets :attr:`synchronizer` follow :attr:`next_statechart` on another thread, as when
    the next statechart compiles while the update arrives.
    """

    statechart_id: UUID
    """
    The id it compares as.
    """

    synchronizer: StatechartSynchronizer
    """
    Receives the update naming this id.
    """

    next_statechart: Statechart
    """
    The statechart :attr:`synchronizer` follows from the first comparison on.
    """

    replacement_wait: timedelta = timedelta(seconds=0.2)
    """
    How long the first comparison waits for the statechart to be replaced.
    """

    replacing: threading.Thread | None = field(default=None, init=False)
    """
    Replaces the statechart; ``None`` until the first comparison.
    """

    def __eq__(self, other: object) -> bool:
        if self.replacing is None:
            self.replacing = threading.Thread(
                target=lambda: self.synchronizer.start_synchronizing(
                    statechart=self.next_statechart
                )
            )
            self.replacing.start()
            self.replacing.join(timeout=self.replacement_wait.total_seconds())
        return self.statechart_id == other

    def __hash__(self) -> int:
        return hash(self.statechart_id)
