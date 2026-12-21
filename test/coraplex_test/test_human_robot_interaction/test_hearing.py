"""
Tests for the nodes with which the robot listens to people and understands what they
say: :class:`~coraplex.human_robot_interaction.hearing.Hear`, tested through
:class:`~coraplex.human_robot_interaction.hearing.HearScriptedUtterances`, and
:class:`~coraplex.human_robot_interaction.hearing.HearOnTopic`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import timedelta

import pytest
from rclpy.node import Node
from std_msgs.msg import String
from typing_extensions import Any, Callable

from coraplex.human_robot_interaction.exceptions import (
    NothingHeard,
    NothingUnderstood,
    RobotWithoutSpeechRecognitionTopic,
)
from coraplex.human_robot_interaction.hearing import (
    Hear,
    HearOnTopic,
    HearScriptedUtterances,
    Utterance,
)
from coraplex.human_robot_interaction.interpreters import (
    AgreeingWord,
    AgreementInterpreter,
    ContentT,
    RefusingWord,
)
from cramph.data_types import LifeCycleValue
from cramph.executor import StatechartExecutor
from giskardpy.motion_statechart.ros_context import RosContextExtension
from krrood.adapters.json_serializer import from_json, to_json
from semantic_digital_twin.robots.tiago import Tiago
from semantic_digital_twin.world import World

from .statechart_of_one_node import compile_alone, run_until_end

# %% a speech recognition publishing plain text


@dataclass(eq=False, repr=False, kw_only=True)
class HearPlainText(HearOnTopic[ContentT, String]):
    """
    Hears a speech recognition that publishes each recognized sentence as plain text.
    """

    def to_utterance(self, *, message: String) -> Utterance:
        return Utterance(text=message.data)


# %% listening for agreement


def hear_agreement(
    *, utterances: list[Utterance], listening_time: float = 1.0, **kwargs: Any
) -> HearScriptedUtterances[bool]:
    """
    :param utterances: What is said while the node listens.
    :param listening_time: How many seconds the node listens.
    :param kwargs: The other fields of the node.
    :return: A node listening for agreement.
    """
    return HearScriptedUtterances[bool](
        interpreter=AgreementInterpreter(),
        listening_time=listening_time,
        utterances=utterances,
        **kwargs,
    )


# %% understanding


@pytest.mark.parametrize(
    ("sentence", "agreed"),
    [(f"{AgreeingWord.YES}, please", True), (f"{RefusingWord.NO}, thanks", False)],
)
def test_an_understood_utterance_makes_the_node_succeed_with_its_content(
    sentence: str, agreed: bool
) -> None:
    utterance = Utterance(text=sentence)
    hear = hear_agreement(utterances=[utterance])

    run_until_end(node=hear)

    assert hear.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert hear.content is agreed
    assert hear.understood_utterance == utterance


def test_utterances_before_the_understood_one_are_kept_as_not_understood() -> None:
    mumbled = Utterance(text="hm")
    agreeing = Utterance(text=AgreeingWord.SURE)
    hear = hear_agreement(utterances=[mumbled, agreeing])

    run_until_end(node=hear)

    assert hear.utterances_not_understood == [mumbled]
    assert hear.understood_utterance == agreeing


def test_an_utterance_below_the_minimum_confidence_is_not_understood() -> None:
    unsure = Utterance(text=AgreeingWord.YES, confidence=0.4)
    sure = Utterance(text=RefusingWord.NO, confidence=0.6)
    hear = hear_agreement(utterances=[unsure, sure], minimum_confidence=0.5)

    run_until_end(node=hear)

    assert hear.utterances_not_understood == [unsure]
    assert hear.understood_utterance == sure


def test_an_utterance_without_confidence_is_interpreted() -> None:
    utterance = Utterance(text=AgreeingWord.YES)
    hear = hear_agreement(utterances=[utterance], minimum_confidence=0.5)

    run_until_end(node=hear)

    assert hear.understood_utterance == utterance


# %% failing


def test_silence_makes_the_node_fail_as_nothing_heard() -> None:
    hear = hear_agreement(utterances=[])

    run_until_end(node=hear)

    assert hear.life_cycle_state == LifeCycleValue.FAILED
    assert hear.failure == NothingHeard(listening_time=hear.listening_time)


def test_only_utterances_not_understood_make_the_node_fail_as_nothing_understood() -> (
    None
):
    mumbled = Utterance(text="hm")
    hear = hear_agreement(utterances=[mumbled])

    run_until_end(node=hear)

    assert hear.life_cycle_state == LifeCycleValue.FAILED
    assert hear.failure == NothingUnderstood(
        listening_time=hear.listening_time, utterances=[mumbled]
    )


# %% hearing on a topic


def tick_until(
    *,
    executor: StatechartExecutor,
    condition: Callable[[], bool],
    timeout: timedelta = timedelta(seconds=10),
) -> None:
    """
    Tick until `condition` holds, giving the ROS executor time to deliver messages.

    :raises TimeoutError: If it does not hold within `timeout`.
    """
    deadline = time.monotonic() + timeout.total_seconds()
    while not condition():
        if time.monotonic() > deadline:
            raise TimeoutError()
        executor.tick()
        time.sleep(0.01)


def test_a_sentence_published_on_the_topic_is_heard(rclpy_node: Node) -> None:
    hear = HearPlainText[bool](
        interpreter=AgreementInterpreter(),
        listening_time=100.0,
        topic_name="/test_hearing/speech",
    )
    executor = compile_alone(
        node=hear,
        tick_duration=0.01,
        extensions=[RosContextExtension(ros_node=rclpy_node)],
    )
    publisher = rclpy_node.create_publisher(String, hear.topic_name, 10)
    tick_until(
        executor=executor, condition=lambda: publisher.get_subscription_count() > 0
    )

    publisher.publish(String(data=AgreeingWord.YES))
    tick_until(executor=executor, condition=executor.statechart.is_ended)

    assert hear.understood_utterance == Utterance(text=AgreeingWord.YES)


def test_a_node_created_for_a_robot_hears_on_its_speech_recognition_topic(
    _tiago_world_setup: World,
) -> None:
    tiago = _tiago_world_setup.get_semantic_annotations_by_type(
        semantic_annotation_type=Tiago
    )[0]

    hear = HearPlainText[bool].from_robot(
        robot=tiago, interpreter=AgreementInterpreter(), listening_time=1.0
    )

    assert hear.topic_name == tiago.speech_recognition_topic


def test_a_robot_without_speech_recognition_topic_cannot_hear_on_a_topic(
    simple_pr2_context,
) -> None:
    _, pr2, _ = simple_pr2_context

    with pytest.raises(RobotWithoutSpeechRecognitionTopic):
        HearPlainText[bool].from_robot(
            robot=pr2, interpreter=AgreementInterpreter(), listening_time=1.0
        )


# %% serialization


def test_a_json_round_trip_keeps_what_the_node_listens_for() -> None:
    hear = HearPlainText[bool](
        interpreter=AgreementInterpreter(),
        listening_time=2.0,
        minimum_confidence=0.5,
        topic_name="/test_hearing/speech",
    )

    copy = from_json(to_json(hear))

    assert type(copy) is HearPlainText
    assert isinstance(copy.interpreter, AgreementInterpreter)
    assert (copy.listening_time, copy.minimum_confidence, copy.topic_name) == (
        hear.listening_time,
        hear.minimum_confidence,
        hear.topic_name,
    )
