"""
The exceptions raised while the robot interacts with people.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import TYPE_CHECKING

from coraplex.plans.failures import PlanFailure
from krrood.exceptions import DataclassException

if TYPE_CHECKING:
    from coraplex.human_robot_interaction.hearing import Utterance
    from semantic_digital_twin.robots.robot_parts import AbstractRobot

# %% hearing


@dataclass(kw_only=True)
class HearingFailure(PlanFailure):
    """
    Raised when the robot listened for as long as it was told to without understanding
    anything.
    """

    listening_time: float
    """
    How many seconds the robot listened.
    """


@dataclass(kw_only=True)
class NothingHeard(HearingFailure):
    """
    Raised when no utterance was heard while the robot listened.
    """

    def error_message(self) -> str:
        """
        :return: How long the robot listened without hearing anything.
        """
        return f"Heard nothing within {self.listening_time} s."

    def suggest_correction(self) -> str:
        """
        :return: How to make the robot hear someone.
        """
        return (
            "check that someone is speaking to the robot and that the speech "
            "recognition runs, or listen longer."
        )


@dataclass(kw_only=True)
class NothingUnderstood(HearingFailure):
    """
    Raised when utterances were heard while the robot listened, but none of them was
    understood.
    """

    utterances: list[Utterance]
    """
    The utterances heard, in the order they were spoken.
    """

    def error_message(self) -> str:
        """
        :return: The sentences heard but not understood.
        """
        sentences = ", ".join(repr(utterance.text) for utterance in self.utterances)
        return f"Understood none of {sentences}."

    def suggest_correction(self) -> str:
        """
        :return: How to get an utterance that is understood.
        """
        return "ask again, or extend the interpreter to understand these sentences."


# %% robots that cannot hear


@dataclass(kw_only=True)
class RobotWithoutSpeechRecognitionTopic(DataclassException):
    """
    Raised when a node is to hear on the topic of a robot's speech recognition, but the
    robot names none.
    """

    robot: AbstractRobot
    """
    The robot that names no speech recognition topic.
    """

    def error_message(self) -> str:
        """
        :return: Which robot names no speech recognition topic.
        """
        return f"{type(self.robot).__name__} names no speech recognition topic."

    def suggest_correction(self) -> str:
        """
        :return: How to let the robot hear on a topic.
        """
        return (
            "set speech_recognition_topic of the robot's class, or hear through a "
            "node that does not listen on a topic."
        )


# %% robots that cannot speak


@dataclass(kw_only=True)
class RobotWithoutTextToSpeechActionServer(DataclassException):
    """
    Raised when a node is to speak through the action server of a robot's text to
    speech, but the robot names none.
    """

    robot: AbstractRobot
    """
    The robot that names no text to speech action server.
    """

    def error_message(self) -> str:
        """
        :return: Which robot names no text to speech action server.
        """
        return f"{type(self.robot).__name__} names no text to speech action server."

    def suggest_correction(self) -> str:
        """
        :return: How to let the robot speak through an action server.
        """
        return (
            "set text_to_speech_action_server of the robot's class, or speak through "
            "a node that does not call an action server."
        )
