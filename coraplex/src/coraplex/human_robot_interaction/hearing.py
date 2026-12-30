"""
The statechart nodes with which the robot listens to people and understands what they
say.

:class:`Hear` interprets what was heard; its subclasses say where the utterances come
from, such as a speech recognition publishing on a topic.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from rclpy.node import Node
from rclpy.subscription import Subscription
from typing_extensions import Generic, Self, TypeVar

from coraplex.human_robot_interaction.exceptions import (
    HearingFailure,
    NothingHeard,
    NothingUnderstood,
    RobotWithoutSpeechRecognitionTopic,
)
from coraplex.human_robot_interaction.interpreters import ContentT, Interpreter
from coraplex.ticked_node import CoraplexTickedNode
from cramph.context import ContextExtension
from cramph.data_types import ObservationStateValue
from cramph.node import FailsOnObservingFalse, SucceedsOnObservingTrue
from giskardpy.motion_statechart.ros_context import RosContextExtension
from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.classproperty import classproperty
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from semantic_digital_twin.robots.robot_parts import AbstractRobot

MessageType = TypeVar("MessageType")

# %% what is heard


@dataclass(kw_only=True)
class Utterance:
    """
    A sentence the speech recognition recognized as completely spoken.
    """

    text: str
    """
    The words recognized.
    """

    confidence: float | None = None
    """
    How sure the speech recognition is of :attr:`text`, from 0 to 1, ``None`` if it
    does not say.
    """


# %% hearing


@dataclass(eq=False, repr=False, kw_only=True)
class Hear(
    CoraplexTickedNode,
    SucceedsOnObservingTrue,
    FailsOnObservingFalse,
    Generic[ContentT],
    SubClassSafeGeneric,
    ABC,
):
    """
    Listens from the moment it starts until it understood an utterance with
    :attr:`interpreter`, and then succeeds.

    It fails once it listened for :attr:`listening_time` seconds of statechart time
    without understanding anything, keeping why in :attr:`failure`.
    """

    interpreter: Interpreter[ContentT]
    """
    Turns each utterance heard into the value it means; an utterance it recognizes no
    meaning in is not understood.
    """

    listening_time: float
    """
    How many seconds the node listens before it gives up.
    """

    minimum_confidence: float = 0.0
    """
    How sure the speech recognition has to be of an utterance for it to be interpreted;
    an utterance it is less sure of is not understood. An utterance without a
    confidence is always interpreted.
    """

    understood_utterance: Utterance | None = field(init=False, default=None)
    """
    The first utterance heard that :attr:`interpreter` gave a meaning to and that the
    speech recognition was at least :attr:`minimum_confidence` sure of, or gave no
    confidence for; ``None`` until one was.
    """

    content: ContentT | None = field(init=False, default=None)
    """
    What :attr:`understood_utterance` means, ``None`` until an utterance was understood.
    """

    utterances_not_understood: list[Utterance] = field(init=False, default_factory=list)
    """
    The utterances heard since the node started that were not understood in the sense
    of :attr:`understood_utterance`, in the order they were spoken.
    """

    failure: HearingFailure | None = field(init=False, default=None)
    """
    Why the node failed, ``None`` unless it did.
    """

    _start_tick: int = field(init=False, default=0, repr=False)
    """
    The tick the node started at.
    """

    @classmethod
    @abstractmethod
    def from_robot(
        cls,
        *,
        robot: AbstractRobot,
        interpreter: Interpreter[ContentT],
        listening_time: float,
    ) -> Self:
        """
        :param robot: The robot that hears.
        :param interpreter: How an utterance heard is understood.
        :param listening_time: How many seconds the node listens before it gives up.
        :return: A new node hearing through the speech recognition of `robot`.
        """

    @abstractmethod
    def start_listening(self) -> None:
        """
        Begin to collect what is said from now on.
        """

    @abstractmethod
    def take_utterances(self) -> list[Utterance]:
        """
        :return: The utterances heard since the previous call, or since listening
            started, in the order they were spoken.
        """

    def stop_listening(self) -> None:
        """
        Stop collecting what is said; does nothing if the node does not listen.
        """
        return None

    def on_start(self) -> None:
        """
        Forget what an earlier start heard and start listening.
        """
        self.understood_utterance = None
        self.content = None
        self.utterances_not_understood = []
        self.failure = None
        self._start_tick = self.context.tick_count
        self.start_listening()

    def on_tick(self) -> ObservationStateValue:
        """
        Interpret the utterances heard since the previous tick.

        :return: ``TRUE`` once an utterance was understood, ``FALSE`` once
            :attr:`listening_time` passed without one, ``UNKNOWN`` while listening.
        """
        if self.understood_utterance is not None:
            return ObservationStateValue.TRUE
        for utterance in self.take_utterances():
            content = self._understand(utterance=utterance)
            if content is not None:
                self.understood_utterance = utterance
                self.content = content
                return ObservationStateValue.TRUE
            self.utterances_not_understood.append(utterance)
        if self._has_listened_long_enough():
            self.failure = self._create_failure()
            return ObservationStateValue.FALSE
        return ObservationStateValue.UNKNOWN

    def on_end(self) -> None:
        """
        Stop listening.
        """
        self.stop_listening()

    def cleanup(self) -> None:
        """
        Stop listening, if the node still does.
        """
        self.stop_listening()

    def _understand(self, *, utterance: Utterance) -> ContentT | None:
        """
        :return: What the utterance means, ``None`` if the speech recognition is less
            sure of it than :attr:`minimum_confidence` or :attr:`interpreter` does
            not understand it.
        """
        if (
            utterance.confidence is not None
            and utterance.confidence < self.minimum_confidence
        ):
            return None
        return self.interpreter.interpret(sentence=utterance.text)

    def _has_listened_long_enough(self) -> bool:
        """
        :return: Whether :attr:`listening_time` seconds of statechart time passed since
            the node started.
        """
        ticks_listened = self.context.tick_count - self._start_tick
        return (
            ticks_listened * self.context.require_tick_duration() >= self.listening_time
        )

    def _create_failure(self) -> HearingFailure:
        """
        :return: :class:`NothingUnderstood` if utterances were heard, otherwise
            :class:`NothingHeard`.
        """
        if self.utterances_not_understood:
            return NothingUnderstood(
                listening_time=self.listening_time,
                utterances=list(self.utterances_not_understood),
            )
        return NothingHeard(listening_time=self.listening_time)


# %% hearing what a speech recognition publishes on a topic


@dataclass(eq=False, repr=False, kw_only=True)
class HearOnTopic(Hear[ContentT], Generic[ContentT, MessageType], ABC):
    """
    Hears what a speech recognition publishes on :attr:`topic_name`.

    Subclasses name the type of the messages by binding the second generic parameter
    and say how such a message becomes an :class:`Utterance`.
    """

    topic_name: str
    """
    The topic the speech recognition publishes on, such as the
    :attr:`~semantic_digital_twin.robots.robot_parts.AbstractRobot.speech_recognition_topic`
    of the robot.
    """

    _subscription: Subscription | None = field(init=False, default=None, repr=False)
    """
    The subscription to :attr:`topic_name` while the node listens.
    """

    _received_utterances: list[Utterance] = field(
        init=False, default_factory=list, repr=False
    )
    """
    The utterances received and not taken yet.
    """

    _received_utterances_lock: threading.Lock = field(
        init=False, default_factory=threading.Lock, repr=False
    )
    """
    Keeps the thread receiving messages from adding an utterance while the utterances
    received are taken.
    """

    @classproperty
    def required_context_extensions(cls) -> tuple[type[ContextExtension], ...]:
        """
        Extends :meth:`~cramph.node.StatechartNode.required_context_extensions` by the
        :class:`~giskardpy.motion_statechart.ros_context.RosContextExtension` whose node
        subscribes to :attr:`topic_name`.
        """
        return super().required_context_extensions + (RosContextExtension,)

    @classproperty
    def queue_depth(cls) -> int:
        """
        :return: How many messages the subscription keeps before dropping the oldest.
        """
        return 10

    @classmethod
    def message_type(cls) -> type[MessageType]:
        """
        :return: The type of the messages published on :attr:`topic_name`.
        """
        return cls.get_type_of_generic_parameter(parameter=MessageType)

    @classmethod
    def from_robot(
        cls,
        *,
        robot: AbstractRobot,
        interpreter: Interpreter[ContentT],
        listening_time: float,
    ) -> Self:
        """
        :raises RobotWithoutSpeechRecognitionTopic: If `robot` names no
            :attr:`~semantic_digital_twin.robots.robot_parts.AbstractRobot.speech_recognition_topic`.
        """
        topic_name = robot.speech_recognition_topic
        if topic_name is None:
            raise RobotWithoutSpeechRecognitionTopic(robot=robot)
        return cls(
            interpreter=interpreter,
            listening_time=listening_time,
            topic_name=topic_name,
        )

    @abstractmethod
    def to_utterance(self, *, message: MessageType) -> Utterance | None:
        """
        :param message: A message received on :attr:`topic_name`.
        :return: What the message says was spoken, ``None`` if it does not report a
            completely spoken sentence.
        """

    def start_listening(self) -> None:
        with self._received_utterances_lock:
            self._received_utterances = []
        self._subscription = self._ros_node.create_subscription(
            self.message_type(), self.topic_name, self.receive, self.queue_depth
        )

    def take_utterances(self) -> list[Utterance]:
        with self._received_utterances_lock:
            utterances, self._received_utterances = self._received_utterances, []
        return utterances

    def stop_listening(self) -> None:
        """
        Unsubscribe from :attr:`topic_name`; does nothing if the node does not listen.
        """
        if self._subscription is None:
            return
        self._ros_node.destroy_subscription(self._subscription)
        self._subscription = None

    @called_positionally
    def receive(self, message: MessageType) -> None:
        """
        Keep what `message` says was spoken until it is taken.

        :param message: A message received on :attr:`topic_name`.
        """
        utterance = self.to_utterance(message=message)
        if utterance is None:
            return
        with self._received_utterances_lock:
            self._received_utterances.append(utterance)

    @property
    def _ros_node(self) -> Node:
        """
        :return: The ROS node of the context, which subscribes to :attr:`topic_name`.
        """
        return self.context.require_extension(
            extension_type=RosContextExtension
        ).ros_node


# %% hearing scripted utterances


@dataclass(eq=False, repr=False, kw_only=True)
class HearScriptedUtterances(Hear[ContentT]):
    """
    Hears :attr:`utterances` as soon as it listens, standing in for a person and a
    speech recognition in tests and simulation.
    """

    utterances: list[Utterance] = field(default_factory=list)
    """
    What is said while the node listens, in order; empty for silence.
    """

    _utterances_not_taken: list[Utterance] = field(
        init=False, default_factory=list, repr=False
    )
    """
    The utterances of :attr:`utterances` not taken yet.
    """

    @classmethod
    def from_robot(
        cls,
        *,
        robot: AbstractRobot,
        interpreter: Interpreter[ContentT],
        listening_time: float,
    ) -> Self:
        return cls(interpreter=interpreter, listening_time=listening_time)

    def start_listening(self) -> None:
        self._utterances_not_taken = list(self.utterances)

    def take_utterances(self) -> list[Utterance]:
        utterances, self._utterances_not_taken = self._utterances_not_taken, []
        return utterances
