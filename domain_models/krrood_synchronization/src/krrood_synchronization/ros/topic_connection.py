"""
A process's connection to one ROS 2 topic that carries the messages of model copies as
JSON.
"""

from __future__ import annotations

import json
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import timedelta
from uuid import UUID

import std_msgs.msg
from rclpy.node import Node as RosNode
from rclpy.publisher import Publisher
from rclpy.subscription import Subscription
from typing_extensions import Callable

from krrood.adapters.json_serializer import JSONData, to_json
from krrood.patterns.called_positionally import called_positionally
from krrood_synchronization.exceptions import DivergedFromPublisherError
from krrood_synchronization.messages import Message, ReceivedMessage
from krrood_synchronization.ros.exceptions import SynchronizerNotConnectedError
from krrood_synchronization.stream_participants import (
    LostMessages,
    ReceivingParticipant,
    StreamReceiver,
)

# %% the connection


@dataclass(kw_only=True)
class TopicConnection(ABC):
    """
    Sends messages on a ROS topic as JSON and hands every message arriving on it to
    :meth:`_receive`.
    """

    node: RosNode
    """
    The node the publisher and the subscriber are created on.
    """

    topic_name: str
    """
    The topic the messages are sent on and received from.
    """

    connection_timeout: timedelta = timedelta(seconds=5)
    """
    How long to wait for the topic to become usable.
    """

    discovery_settle_time: timedelta = timedelta(seconds=0.2)
    """
    How long no subscriber may appear before the topic counts as connected.
    """

    discovery_poll_interval: timedelta = timedelta(seconds=0.02)
    """
    How long to wait between two looks at the subscribers of the topic while connecting.
    """

    message_queue_depth: int = 1000
    """
    How many messages the publisher and the subscriber keep for a receiver that has not
    taken them yet; once more are waiting, the oldest are lost.
    """

    publisher: Publisher | None = field(init=False, default=None)
    """
    Sends the messages of this process; ``None`` once closed.
    """

    subscriber: Subscription | None = field(init=False, default=None)
    """
    Receives the messages on the topic; ``None`` once closed.
    """

    def __post_init__(self) -> None:
        """
        Create the subscriber and the publisher on :attr:`topic_name`, and wait until
        the topic is usable, see :meth:`wait_until_connected`.
        """
        self.subscriber = self.node.create_subscription(
            std_msgs.msg.String,
            topic=self.topic_name,
            callback=self.subscription_callback,
            qos_profile=self.message_queue_depth,
        )
        self.publisher = self.node.create_publisher(
            std_msgs.msg.String,
            topic=self.topic_name,
            qos_profile=self.message_queue_depth,
        )
        self.wait_until_connected()

    def wait_until_connected(self) -> None:
        """
        Block until what this connection sends reaches the processes that already listen
        on its topic, which is taken to be once no further subscriber turned up for
        :attr:`discovery_settle_time`.

        :raises SynchronizerNotConnectedError: If not even the subscriber of this
            connection itself was matched in time.
        """
        deadline = time.monotonic() + self.connection_timeout.total_seconds()
        subscriber_count = self.publisher.get_subscription_count()
        settled_since = time.monotonic()
        while time.monotonic() < deadline:
            current_count = self.publisher.get_subscription_count()
            if current_count != subscriber_count:
                subscriber_count = current_count
                settled_since = time.monotonic()
            elif (
                current_count > 0
                and time.monotonic() - settled_since
                >= self.discovery_settle_time.total_seconds()
            ):
                return
            time.sleep(self.discovery_poll_interval.total_seconds())
        raise SynchronizerNotConnectedError(
            topic_name=self.topic_name, timeout=self.connection_timeout
        )

    def send(self, *, message: Message) -> None:
        """
        Send `message` on the topic as it is, already numbered by its publisher.
        """
        self.publisher.publish(std_msgs.msg.String(data=json.dumps(to_json(message))))

    # %% receiving

    @called_positionally
    def subscription_callback(self, message: std_msgs.msg.String) -> None:
        """
        Hand a message arriving on the topic to :meth:`_receive`; the echo of a message
        this connection sent is dropped unread, see :meth:`_is_own_message`.

        :param message: A serialized message as it arrived on the topic.
        """
        content = json.loads(message.data)
        if self._is_own_message(content=content):
            return
        self._receive(received=ReceivedMessage.from_json(content=content))

    @abstractmethod
    def _is_own_message(self, *, content: JSONData) -> bool:
        """
        :param content: A serialized message as it arrived on the topic.
        :return: Whether this connection sent `content`, decided without building any
            part of it.
        """

    @abstractmethod
    def _receive(self, *, received: ReceivedMessage) -> None:
        """
        Handle a message another publisher sent on the topic.

        :param received: The message, not yet built against a model.
        """

    def _hand_over(
        self,
        *,
        received: ReceivedMessage,
        receiver: StreamReceiver,
        handle: Callable[..., None],
    ) -> None:
        """
        Record that `receiver` received a message of another process, warn about the
        messages of its publisher lost before it, and handle it, see
        :meth:`_handle_reporting_divergence`.

        :param received: The message to handle.
        :param receiver: Keeps the bookkeeping of the stream of the message.
        :param handle: What to do with the message, called with ``received=``.
        """
        lost = receiver.record_received(position=received.position)
        if lost is not None:
            self._warn_about_lost_messages(lost=lost)
        self._handle_reporting_divergence(
            received=received, receiver=receiver, handle=handle
        )

    def _handle_reporting_divergence(
        self,
        *,
        received: ReceivedMessage,
        receiver: StreamReceiver,
        handle: Callable[..., None],
    ) -> None:
        """
        Handle a received message, see
        :meth:`StreamReceiver.apply_or_record_divergence`, and log it if it cannot be
        applied.

        :param received: The message to handle.
        :param receiver: Keeps the bookkeeping of the stream of the message.
        :param handle: What to do with the message, called with ``received=``.
        """
        divergence = receiver.apply_or_record_divergence(
            received=received, apply=handle
        )
        if divergence is not None:
            self.log_divergence(divergence=divergence)

    def log_divergence(
        self,
        *,
        divergence: DivergedFromPublisherError,
        error_throttle_period: float = 1.0,
    ) -> None:
        """
        Log that a message of another process could not be applied, and why.

        :param divergence: The message that could not be applied.
        :param error_throttle_period: The fewest seconds between two logged errors.
        """
        self.node.get_logger().error(
            f"{divergence.error_message()} Cause: {divergence.raised_from}",
            throttle_duration_sec=error_throttle_period,
        )

    def _warn_about_lost_messages(
        self, *, lost: LostMessages, warning_throttle_period: float = 1.0
    ) -> None:
        """
        Warn that messages of another process were lost.

        Only what changed is published, so the copy of this process may differ from the
        publisher's in what the lost messages carried.

        :param lost: The messages that never arrived.
        :param warning_throttle_period: The fewest seconds between two warnings.
        """
        self.node.get_logger().warning(
            f"Messages #{lost.first_sequence_number} to #{lost.last_sequence_number} of "
            f"'{lost.publisher.sender.node_name}' were lost, so this copy may differ "
            f"from the one of the publisher.",
            throttle_duration_sec=warning_throttle_period,
        )

    # %% closing

    def close(self) -> None:
        """
        Destroy the publisher and the subscriber; nothing is sent or received from then
        on.
        """
        if self.subscriber is not None:
            self.node.destroy_subscription(self.subscriber)
            self.subscriber = None
        if self.publisher is not None:
            self.node.destroy_publisher(self.publisher)
            self.publisher = None


# %% a connection shared by the participants of a process


@dataclass(kw_only=True)
class SharedTopicConnection(TopicConnection):
    """
    A process's connection to a topic that carries the messages of several models.

    It hands each message to the participant of the process that keeps a copy of the
    model the message names, unless that participant published it, keeps those of a
    model it was asked to keep until a participant follows it, see
    :meth:`start_keeping_messages`, and ignores the messages of the other models.
    """

    _participants: dict[UUID, ReceivingParticipant] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The participants of the process, by the id of the model each keeps a copy of.
    """

    _kept_messages: dict[UUID, list[ReceivedMessage]] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The messages received of each model no participant follows yet, by model id, in the
    order they arrived, see :meth:`start_keeping_messages`.
    """

    _registration_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    """
    Guards :attr:`_participants` and :attr:`_kept_messages`, which the thread receiving
    the messages reads.
    """

    def start_keeping_messages(self, *, model_id: UUID) -> None:
        """
        Keep the messages of the model `model_id` from now on until a participant
        follows it, so that a participant whose copy is read from a document made
        meanwhile receives those the document does not contain.
        """
        with self._registration_lock:
            self._kept_messages.setdefault(model_id, [])

    def stop_keeping_messages(self, *, model_id: UUID) -> None:
        """
        Let go of the messages kept of the model `model_id`, and keep no further ones,
        unless a participant follows the model.
        """
        with self._registration_lock:
            self._kept_messages.pop(model_id, None)

    def close(self) -> None:
        """
        Differs from :meth:`TopicConnection.close` in also letting go of the
        participants and of the messages kept for models nobody follows.
        """
        with self._registration_lock:
            self._participants.clear()
            self._kept_messages.clear()
        super().close()

    def follow(self, *, participant: ReceivingParticipant) -> None:
        """
        Hand the messages of the model `participant` keeps a copy of to it from now on,
        instead of those of the model it kept a copy of before, after the messages kept
        of that model, in the order they arrived.
        """
        model_id = participant.origin.model_id
        while True:
            with self._registration_lock:
                kept_messages = self._kept_messages.pop(model_id, [])
                if not kept_messages:
                    self._participants = {
                        followed_model_id: registered
                        for followed_model_id, registered in self._participants.items()
                        if registered is not participant
                    }
                    self._participants[model_id] = participant
                    return
                self._kept_messages[model_id] = []
            for received in kept_messages:
                self._hand_over(
                    received=received, receiver=participant, handle=participant.receive
                )

    def _is_own_message(self, *, content: JSONData) -> bool:
        with self._registration_lock:
            participants = list(self._participants.values())
        return any(
            participant.origin.is_origin_of(content=content)
            for participant in participants
        )

    def _receive(self, *, received: ReceivedMessage) -> None:
        model_id = received.position.origin.model_id
        with self._registration_lock:
            participant = self._participants.get(model_id)
            if participant is None and model_id in self._kept_messages:
                self._kept_messages[model_id].append(received)
        if participant is None:
            return
        self._hand_over(
            received=received, receiver=participant, handle=participant.receive
        )
