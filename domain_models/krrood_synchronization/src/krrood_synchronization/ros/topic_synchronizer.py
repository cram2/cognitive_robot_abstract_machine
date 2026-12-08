"""
Keeping copies of a model in several processes in step over one ROS 2 topic: each copy
publishes its changes there and applies the changes the other copies publish.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cached_property
from uuid import UUID

from typing_extensions import Iterator

from krrood.adapters.json_serializer import JSONData
from krrood_synchronization.messages import (
    Message,
    MessageOrigin,
    ReceivedMessage,
    Sender,
)
from krrood_synchronization.ros.topic_connection import TopicConnection
from krrood_synchronization.stream_participants import StreamParticipant

# %% the synchronizer


@dataclass(kw_only=True)
class TopicSynchronizer(TopicConnection, StreamParticipant, ABC):
    """
    Publishes the changes of one copy of a model on a ROS topic of its own as json, and
    hands the messages of the other copies on that topic to
    :meth:`_handle_received_message`.

    Lost messages of a publisher are logged. So is a message that cannot be applied,
    after which its publisher no longer counts as caught up with until
    :meth:`forget_divergence_from` is called for it.
    """

    # %% publishing

    @property
    @abstractmethod
    def model_id(self) -> UUID:
        """
        The id of the model whose copy this synchronizer keeps in step.
        """
        raise NotImplementedError

    @cached_property
    def origin(self) -> MessageOrigin:
        return MessageOrigin(
            sender=Sender(node_name=self.node.get_name(), process_id=os.getpid()),
            model_id=self.model_id,
        )

    @contextmanager
    def publishing_in_order(self) -> Iterator[None]:
        """
        Claim the turn of the caller in the stream of publications of this copy, so that
        a message cannot overtake one that describes an earlier change.
        """
        with self._publication_lock:
            yield

    def publish(self, *, message: Message) -> None:
        """
        Publish ``message`` on the topic, stamped with its position in the stream of
        this synchronizer, once its turn in :meth:`publishing_in_order` has come.
        """
        with self.publishing_in_order():
            self.assign_next_sequence_number(message=message)
            self.send(message=message)

    # %% receiving

    def _is_own_message(self, *, content: JSONData) -> bool:
        return self.origin.is_origin_of(content=content)

    def _receive(self, *, received: ReceivedMessage) -> None:
        self._hand_over(
            received=received, receiver=self, handle=self._handle_received_message
        )

    @abstractmethod
    def _handle_received_message(self, *, received: ReceivedMessage) -> None:
        """
        Apply or keep a message of another synchronizer that this copy does not contain
        yet.

        :param received: The message, not yet built against the model.
        :raises DataclassException: If the message cannot be applied to this copy.
        """
        raise NotImplementedError
