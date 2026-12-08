"""
Keeping copies of a model in several processes in step over one ROS 2 topic: each copy
publishes its changes there and applies the changes the other copies publish.
"""

from __future__ import annotations

import json
import os
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from functools import cached_property
from uuid import UUID

import std_msgs.msg
from rclpy.node import Node as RosNode
from rclpy.publisher import Publisher
from rclpy.subscription import Subscription
from typing_extensions import Callable, Iterator

from krrood.adapters.json_serializer import to_json
from krrood.exceptions import DataclassException
from krrood.patterns.called_positionally import called_positionally
from krrood_synchronization.exceptions import DivergedFromPublisherError
from krrood_synchronization.messages import (
    Message,
    MessageOrigin,
    ReceivedMessage,
    Sender,
    StreamPosition,
)
from krrood_synchronization.ros.exceptions import SynchronizerNotConnectedError
from krrood_synchronization.stream_participants import (
    LostMessages,
    StreamPublisher,
    StreamReceiver,
)

# %% the synchronizer


@dataclass(kw_only=True)
class TopicSynchronizer(StreamPublisher, StreamReceiver, ABC):
    """
    Publishes the changes of one copy of a model on a ROS topic as json, and hands the
    messages of the other copies on that topic to :meth:`_handle_received_message`.

    Lost messages of a publisher are logged. So is a message that cannot be applied,
    after which its publisher no longer counts as caught up with until
    :meth:`forget_divergence_from` is called for it.
    """

    node: RosNode
    """
    The node the publisher and the subscriber are created on.
    """

    topic_name: str
    """
    The topic the changes are published on and received from.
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
    Publishes the changes of this copy; ``None`` once closed.
    """

    subscriber: Subscription | None = field(init=False, default=None)
    """
    Receives the changes of the other copies; ``None`` once closed.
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
        Block until what this synchronizer publishes reaches the processes that already
        listen on its topic, which is taken to be once no further subscriber turned up
        for :attr:`discovery_settle_time`.

        :raises SynchronizerNotConnectedError: If not even the subscriber of this
            synchronizer itself was matched in time.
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
            self.publisher.publish(
                std_msgs.msg.String(data=json.dumps(to_json(message)))
            )

    # %% receiving

    @called_positionally
    def subscription_callback(self, message: std_msgs.msg.String) -> None:
        """
        Hand a message of another synchronizer to :meth:`_handle_received_message`; the
        echo of this synchronizer's own messages is dropped unread.

        :param message: A serialized message as it arrived on the topic.
        """
        content = json.loads(message.data)
        if self.origin.is_origin_of(content=content):
            return
        received = ReceivedMessage.from_json(content=content)
        lost = self.record_received(position=received.position)
        if lost is not None:
            self._warn_about_lost_messages(lost=lost)
        self._handle_reporting_divergence(
            received=received, handle=self._handle_received_message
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

    def _handle_reporting_divergence(
        self,
        *,
        received: ReceivedMessage,
        handle: Callable[..., None],
        error_throttle_period: float = 1.0,
    ) -> None:
        """
        Handle a received message this copy does not :meth:`contains` yet; log one that
        cannot be applied and stop counting its publisher as caught up with.

        .. warning:: A message that fails part-way stays applied as far as it got.

        :param received: The message to handle.
        :param handle: What to do with the message, called with ``received=``.
        :param error_throttle_period: The fewest seconds between two logged errors.
        """
        if self.contains(position=received.position):
            return
        try:
            handle(received=received)
        except DataclassException as error:
            divergence = DivergedFromPublisherError(
                position=received.position, raised_from=error
            )
            self.record_divergence(divergence=divergence)
            self.node.get_logger().error(
                f"{divergence.error_message()} Cause: {error}",
                throttle_duration_sec=error_throttle_period,
            )

    def _warn_about_lost_messages(
        self, *, lost: LostMessages, warning_throttle_period: float = 1.0
    ) -> None:
        """
        Warn that messages of another synchronizer were lost.

        Only what changed is published, so this copy may differ from the publisher's in
        what the lost messages carried.

        :param lost: The messages that never arrived.
        :param warning_throttle_period: The fewest seconds between two warnings.
        """
        self.node.get_logger().warning(
            f"Messages #{lost.first_sequence_number} to #{lost.last_sequence_number} of "
            f"'{lost.publisher.sender.node_name}' were lost, so this copy may differ "
            f"from the one of the publisher.",
            throttle_duration_sec=warning_throttle_period,
        )

    @property
    def contained_positions(self) -> list[StreamPosition]:
        """
        The position of the last change of each publisher this copy contains: its own
        publications and what it applied of the others.
        """
        positions = self.applied_positions
        if self.published_sequence_number > 0:
            positions.append(self.latest_published_position)
        return positions

    # %% closing

    def close(self) -> None:
        """
        Destroy the publisher and the subscriber; nothing is published or received from
        then on.
        """
        if self.subscriber is not None:
            self.node.destroy_subscription(self.subscriber)
            self.subscriber = None
        if self.publisher is not None:
            self.node.destroy_publisher(self.publisher)
            self.publisher = None
