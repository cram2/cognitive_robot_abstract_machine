"""
The messages of a stream, who sends them and where they sit in it.

A stream carries the changes of a model that several processes hold copies of, so that
every copy can follow the one its publisher changes.
"""

from __future__ import annotations

import uuid
from abc import ABC
from dataclasses import dataclass, field
from enum import StrEnum
from uuid import UUID

from typing_extensions import Any, Self

from krrood.adapters.json_serializer import (
    DataclassJSONSerializer,
    JSONData,
    SubclassJSONSerializer,
    from_json,
)
from krrood.adapters.json_field import JSONField
from krrood.patterns.caching import memoize

# %% sender, origin and position


@dataclass(kw_only=True, frozen=True)
class Sender:
    """
    A node of a process that sends messages.
    """

    node_name: str
    """
    The name of the node that sends the messages.
    """

    process_id: int
    """
    The id of the process the node runs in.
    """


@dataclass(kw_only=True, frozen=True)
class MessageOrigin(SubclassJSONSerializer):
    """
    The publisher of a stream of messages: a sender together with the copy of the model
    whose changes it publishes.

    Two messages come from the same stream exactly if their origins are equal.
    """

    sender: Sender
    """
    The node that publishes the stream.
    """

    model_id: UUID = field(default_factory=uuid.uuid4)
    """
    The id of the model whose changes the stream carries.

    The copies of a model in different processes may share this id. Several publishers of
    one process may carry the changes of the same copy.
    """

    def publishes_same_model_copy_as(self, *, other: MessageOrigin) -> bool:
        """
        :param other: Another publisher.
        :return: Whether both publish the changes of the same copy of a model, which is
            the copy of that model in the process they both run in.
        """
        return (
            self.sender.process_id == other.sender.process_id
            and self.model_id == other.model_id
        )

    def is_origin_of(self, *, content: JSONData) -> bool:
        """
        :param content: A serialized message.
        :return: Whether this publisher sent `content`, decided without building any
            part of it.
        """
        return (
            content[MessageField.POSITION][StreamPositionField.ORIGIN] == self.to_json()
        )

    @memoize
    def to_json(self, **kwargs: Any) -> dict[str, Any]:
        """
        :meth:`SubclassJSONSerializer.to_json`, computed once, since every message of
        the stream carries the same origin.
        """
        return DataclassJSONSerializer.to_json(instance=self, **kwargs)

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Self:
        """
        The inverse of :meth:`to_json`.
        """
        return DataclassJSONSerializer.from_json(data=data, clazz=cls, **kwargs)


@dataclass(kw_only=True, frozen=True)
class StreamPosition:
    """
    A position in the stream of messages that one publisher sent.

    Positions of different publishers are not comparable, which is why the publisher is
    part of the position.
    """

    origin: MessageOrigin
    """
    The publisher whose stream this position belongs to.
    """

    sequence_number: int = 0
    """
    The position in the stream of that publisher.

    Counts up by one per publication, starting at one. Zero is the start of the stream,
    before the first message.
    """


# %% messages


@dataclass(kw_only=True)
class Message(ABC):
    """
    A message of a stream.
    """

    position: StreamPosition
    """
    Where this message sits in the stream of its publisher.

    A message that was never published sits at the start of the stream.
    """

    required_positions: list[StreamPosition] = field(default_factory=list)
    """
    The positions in other streams a receiver has to have caught up with before it
    applies this message, such as the change of a world that added a body the message
    refers to.
    """


class MessageField(StrEnum):
    """
    The parts of a serialized message that are read without building it.
    """

    POSITION = "position"
    """
    Where the message sits in the stream of its publisher.
    """

    REQUIRED_POSITIONS = "required_positions"
    """
    What a receiver has to have caught up with before it applies the message.
    """


class StreamPositionField(StrEnum):
    """
    The parts of a serialized :class:`StreamPosition` that are read without building it.
    """

    ORIGIN = "origin"
    """
    The publisher whose stream the position belongs to.
    """


# %% received messages


@dataclass(kw_only=True)
class ReceivedMessage:
    """
    A message as it arrived: its positions read, everything else still json.

    The rest may refer to the model it is applied to, so the receiver builds it only when
    the message is applied, against the model as it is then.
    """

    content: JSONData
    """
    The serialized message.
    """

    position: StreamPosition
    """
    The position of the message in the stream of its publisher.
    """

    required_positions: list[StreamPosition]
    """
    See :attr:`Message.required_positions`.
    """

    @classmethod
    def from_json(cls, *, content: JSONData) -> Self:
        """
        :param content: A serialized message.
        :return: The message with its position and its required positions read.
        """
        return cls(
            content=content,
            position=from_json(content[MessageField.POSITION]),
            required_positions=[
                from_json(position)
                for position in content[MessageField.REQUIRED_POSITIONS][
                    JSONField.ITEMS
                ]
            ],
        )
