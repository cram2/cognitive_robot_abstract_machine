"""
Tests for the nodes with which the robot speaks to people:
:class:`~coraplex.human_robot_interaction.saying.Say`,
:class:`~coraplex.human_robot_interaction.saying.SayInLog` and
:class:`~coraplex.human_robot_interaction.saying.SayThroughActionServer`.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field

import pytest
from communication_skills.action import Say as SaySkill
from rclpy.action import ActionServer
from rclpy.action.server import ServerGoalHandle
from rclpy.node import Node
from std_skills.msg import Result as SkillResult
from typing_extensions import Self

from coraplex.human_robot_interaction import saying
from coraplex.human_robot_interaction.exceptions import (
    RobotWithoutTextToSpeechActionServer,
)
from coraplex.human_robot_interaction.saying import (
    Say,
    SayInLog,
    SayThroughActionServer,
)
from cramph.data_types import LifeCycleValue, ObservationStateValue
from giskardpy.motion_statechart.ros_context import RosContextExtension
from krrood.adapters.json_serializer import from_json, to_json
from krrood.patterns.called_positionally import called_positionally
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.robots.tiago import Tiago
from semantic_digital_twin.world import World

from .statechart_of_one_node import compile_alone, run_until_end, tick_until

# %% a text to speech that is speaking until stopped


@dataclass(eq=False, repr=False, kw_only=True)
class SayUntilStopped(Say):
    """
    Speaks from the moment it starts until it is stopped, and reports the sentence
    spoken on the first tick.
    """

    is_speaking: bool = field(init=False, default=False)
    """
    Whether the node started speaking and was not stopped since.
    """

    @classmethod
    def from_robot(cls, *, robot: AbstractRobot, sentence: str) -> Self:
        return cls(sentence=sentence)

    def start_speaking(self) -> None:
        self.is_speaking = True

    def stop_speaking(self) -> None:
        """
        Differs from :meth:`Say.stop_speaking` in recording that the speaking stopped.
        """
        self.is_speaking = False

    def on_tick(self) -> ObservationStateValue:
        return ObservationStateValue.TRUE


# %% speaking


def test_a_node_that_ended_stopped_speaking() -> None:
    say = SayUntilStopped(sentence="Hello.")

    run_until_end(node=say)

    assert say.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert not say.is_speaking


def test_saying_into_the_log_writes_the_sentence_to_the_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    say = SayInLog(sentence="I am going to the kitchen.")

    with caplog.at_level(logging.INFO, logger=saying.logger.name):
        run_until_end(node=say)

    assert say.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == saying.logger.name
    ] == [say.sentence]


# %% a say skill recording what it speaks


@dataclass(kw_only=True)
class RecordingSaySkill:
    """
    Serves the ROS4HRI say skill, records the sentences it is asked to speak and answers
    each with :attr:`error_code`.
    """

    error_code: int = SkillResult.ROS_ENOERR
    """
    The error code the skill answers every sentence with.
    """

    spoken_sentences: list[str] = field(default_factory=list)
    """
    The sentences the skill was asked to speak, in order.
    """

    @called_positionally
    def speak(self, goal_handle: ServerGoalHandle) -> SaySkill.Result:
        """
        Record the sentence of `goal_handle` and answer it with :attr:`error_code`.
        """
        self.spoken_sentences.append(goal_handle.request.input)
        goal_handle.succeed()
        return SaySkill.Result(result=SkillResult(error_code=self.error_code))

    def serve(self, *, node: Node, action_server_name: str) -> ActionServer:
        """
        :return: The action server serving the skill as `action_server_name` on `node`.
        """
        return ActionServer(node, SaySkill, action_server_name, self.speak)


def say_through_skill(
    *, skill: RecordingSaySkill, sentence: str, rclpy_node: Node
) -> SayThroughActionServer:
    """
    :return: A node that spoke `sentence` through `skill` until it succeeded or failed.
    """
    action_server_name = f"/test_saying/say_{uuid.uuid4().hex[:8]}"
    action_server = skill.serve(node=rclpy_node, action_server_name=action_server_name)
    say = SayThroughActionServer(sentence=sentence, action_topic=action_server_name)
    try:
        executor = compile_alone(
            node=say,
            tick_duration=0.01,
            extensions=[RosContextExtension(ros_node=rclpy_node)],
        )
        tick_until(executor=executor, condition=executor.statechart.is_ended)
    finally:
        action_server.destroy()
    return say


# %% speaking through an action server


def test_a_sentence_is_spoken_through_the_say_skill(rclpy_node: Node) -> None:
    skill = RecordingSaySkill()

    say = say_through_skill(skill=skill, sentence="Hello.", rclpy_node=rclpy_node)

    assert say.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert skill.spoken_sentences == [say.sentence]


def test_a_sentence_the_say_skill_cannot_speak_fails(rclpy_node: Node) -> None:
    skill = RecordingSaySkill(error_code=SkillResult.ROS_ENOTSUP)

    say = say_through_skill(skill=skill, sentence="Hello.", rclpy_node=rclpy_node)

    assert say.life_cycle_state == LifeCycleValue.FAILED


def test_a_node_created_for_a_robot_speaks_through_its_action_server(
    _tiago_world_setup: World,
) -> None:
    tiago = _tiago_world_setup.get_semantic_annotations_by_type(
        semantic_annotation_type=Tiago
    )[0]

    say = SayThroughActionServer.from_robot(robot=tiago, sentence="Hello.")

    assert say.action_topic == tiago.text_to_speech_action_server


def test_a_robot_without_text_to_speech_cannot_speak_through_an_action_server(
    simple_pr2_context,
) -> None:
    _, pr2, _ = simple_pr2_context

    with pytest.raises(RobotWithoutTextToSpeechActionServer):
        SayThroughActionServer.from_robot(robot=pr2, sentence="Hello.")


# %% serialization


def test_a_json_round_trip_keeps_the_sentence() -> None:
    say = SayInLog(sentence="Hello.")

    copy = from_json(to_json(say))

    assert type(copy) is SayInLog
    assert copy.sentence == say.sentence


def test_a_json_round_trip_keeps_the_action_server() -> None:
    say = SayThroughActionServer(sentence="Hello.", action_topic="/skill/say")

    copy = from_json(to_json(say))

    assert type(copy) is SayThroughActionServer
    assert (copy.sentence, copy.action_topic) == (say.sentence, say.action_topic)
