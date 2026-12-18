"""
The statechart nodes with which the robot speaks to people.

:class:`Say` speaks a sentence; its subclasses say how the sentence is spoken, such as
through a text to speech of the robot.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

from typing_extensions import Self

from coraplex.ticked_node import CoraplexTickedNode
from cramph.data_types import ObservationStateValue
from cramph.node import FailsOnObservingFalse, SucceedsOnObservingTrue
from semantic_digital_twin.robots.robot_parts import AbstractRobot

logger = logging.getLogger(__name__)

# %% saying


@dataclass(eq=False, repr=False, kw_only=True)
class Say(
    CoraplexTickedNode,
    SucceedsOnObservingTrue,
    FailsOnObservingFalse,
    ABC,
):
    """
    Speaks :attr:`sentence` from the moment it starts, and succeeds once the sentence
    was spoken.
    """

    sentence: str
    """
    The words the robot speaks.
    """

    @classmethod
    @abstractmethod
    def from_robot(cls, *, robot: AbstractRobot, sentence: str) -> Self:
        """
        :param robot: The robot that speaks.
        :param sentence: The words to speak.
        :return: A new node speaking `sentence` through the text to speech of `robot`.
        """

    @abstractmethod
    def start_speaking(self) -> None:
        """
        Begin to speak :attr:`sentence`.
        """

    def stop_speaking(self) -> None:
        """
        Stop speaking :attr:`sentence`; does nothing if the node does not speak.
        """
        return None

    @abstractmethod
    def on_tick(self) -> ObservationStateValue:
        """
        Differs from :meth:`~cramph.node.StatechartNode.on_tick` in that every subclass
        has to observe the speaking.

        :return: Whether :attr:`sentence` was spoken: ``UNKNOWN`` while it is spoken,
            ``FALSE`` once it cannot be.
        """

    def on_start(self) -> None:
        """
        Start speaking.
        """
        self.start_speaking()

    def on_end(self) -> None:
        """
        Stop speaking.
        """
        self.stop_speaking()

    def cleanup(self) -> None:
        """
        Stop speaking, if the node still does.
        """
        self.stop_speaking()


# %% saying into the log


@dataclass(eq=False, repr=False, kw_only=True)
class SayInLog(Say):
    """
    Writes :attr:`sentence` to the log instead of speaking it, and succeeds at once,
    standing in for a text to speech in tests and simulation.
    """

    @classmethod
    def from_robot(cls, *, robot: AbstractRobot, sentence: str) -> Self:
        return cls(sentence=sentence)

    def start_speaking(self) -> None:
        logger.info(self.sentence)

    def on_tick(self) -> ObservationStateValue:
        return ObservationStateValue.TRUE
