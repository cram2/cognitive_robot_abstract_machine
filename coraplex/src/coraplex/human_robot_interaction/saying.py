"""
The statechart nodes with which the robot speaks to people.

:class:`Say` speaks a sentence; its subclasses say how the sentence is spoken, such as
through a text to speech of the robot.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass

from communication_skills.action import Say as SaySkill
from std_skills.msg import Result as SkillResult
from typing_extensions import Self

from coraplex.human_robot_interaction.exceptions import (
    RobotWithoutTextToSpeechActionServer,
)
from coraplex.ticked_node import CoraplexTickedNode
from cramph.data_types import ObservationStateValue
from cramph.node import FailsOnObservingFalse, SucceedsOnObservingTrue
from giskardpy.motion_statechart.ros2_nodes.action_servers import ActionServerTask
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


# %% saying through an action server


@dataclass(eq=False, repr=False, kw_only=True)
class SayThroughActionServer(Say, ActionServerTask[SaySkill]):
    """
    Speaks :attr:`sentence` through the ROS4HRI say skill served at
    :attr:`action_topic`, and fails if the skill rejects the sentence or reports an
    error.
    """

    @classmethod
    def from_robot(cls, *, robot: AbstractRobot, sentence: str) -> Self:
        """
        :raises RobotWithoutTextToSpeechActionServer: If `robot` names no
            :attr:`~semantic_digital_twin.robots.robot_parts.AbstractRobot.text_to_speech_action_server`.
        """
        action_server_name = robot.text_to_speech_action_server
        if action_server_name is None:
            raise RobotWithoutTextToSpeechActionServer(robot=robot)
        return cls(sentence=sentence, action_topic=action_server_name)

    def build_action_goal(self) -> None:
        self._action_goal = SaySkill.Goal(input=self.sentence)

    def is_goal_reached(self, *, result: SaySkill.Result) -> bool:
        return result.result.error_code == SkillResult.ROS_ENOERR

    def start_speaking(self) -> None:
        self.align_goal_with_life_cycle()

    def stop_speaking(self) -> None:
        """
        Differs from :meth:`Say.stop_speaking` in cancelling the sentence sent to the
        skill.
        """
        self.cancel_goal()

    def on_tick(self) -> ObservationStateValue:
        return ActionServerTask.on_tick(self)
