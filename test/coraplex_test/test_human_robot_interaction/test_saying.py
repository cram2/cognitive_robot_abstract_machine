"""
Tests for the nodes with which the robot speaks to people:
:class:`~coraplex.human_robot_interaction.saying.Say` and
:class:`~coraplex.human_robot_interaction.saying.SayInLog`.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pytest
from typing_extensions import Self

from coraplex.human_robot_interaction import saying
from coraplex.human_robot_interaction.saying import Say, SayInLog
from cramph.data_types import LifeCycleValue, ObservationStateValue
from krrood.adapters.json_serializer import from_json, to_json
from semantic_digital_twin.robots.robot_parts import AbstractRobot

from .statechart_of_one_node import run_until_end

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


# %% serialization


def test_a_json_round_trip_keeps_the_sentence() -> None:
    say = SayInLog(sentence="Hello.")

    copy = from_json(to_json(say))

    assert type(copy) is SayInLog
    assert copy.sentence == say.sentence
