"""
Tests for :class:`~coraplex.human_robot_interaction.asking.Ask`, run on the
simulated PR2 with scripted answers.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest

from coraplex.human_robot_interaction.exceptions import NothingHeard
from coraplex.human_robot_interaction.hearing import (
    HearScriptedUtterances,
    Utterance,
)
from coraplex.human_robot_interaction.interpreters import (
    AgreeingWord,
    AgreementInterpreter,
    RefusingWord,
)
from coraplex.human_robot_interaction.asking import Ask
from coraplex.human_robot_interaction.saying import Say
from coraplex.plans.plan_transformation import (
    ConfigurationTransformation,
    PlanRewriting,
)
from cramph.context import ContextExtension
from cramph.data_types import LifeCycleValue

from ...plan_running import run_plan, simulated_executor, statechart_of

# %% someone answering


@dataclass(eq=False, repr=False, kw_only=True)
class HearAgreement(HearScriptedUtterances):
    """
    Hears someone agree.
    """

    utterances: list[Utterance] = field(
        default_factory=lambda: [Utterance(text=AgreeingWord.YES)]
    )
    """
    An agreeing word.
    """


@dataclass(eq=False, repr=False, kw_only=True)
class HearRefusal(HearScriptedUtterances):
    """
    Hears someone refuse.
    """

    utterances: list[Utterance] = field(
        default_factory=lambda: [Utterance(text=RefusingWord.NO)]
    )
    """
    A refusing word.
    """


@dataclass(kw_only=True)
class LetSomeoneAnswer(ConfigurationTransformation[Ask]):
    """
    Lets every question be heard with :attr:`hear_type`.
    """

    hear_type: type[HearScriptedUtterances]
    """
    The kind of node hearing what is answered to every question.
    """

    def is_applicable(self, *, plan_node: Ask) -> bool:
        return True

    def apply(self, *, plan_node: Ask) -> None:
        plan_node.hear_type = self.hear_type


def answered_with(
    *, extensions: list[ContextExtension], hear_type: type[HearScriptedUtterances]
) -> list[ContextExtension]:
    """
    :return: `extensions`, with every question heard with `hear_type`.
    """
    return [
        *extensions,
        PlanRewriting(transformations=[LetSomeoneAnswer(hear_type=hear_type)]),
    ]


def ask_whether_to_come_along() -> Ask[bool]:
    """
    :return: A yes or no question.
    """
    return Ask[bool](
        question="Do you want to come along?",
        interpreter=AgreementInterpreter(),
        listening_time=1.0,
    )


# %% asking


@pytest.mark.parametrize(
    ("hear_type", "agreed"), [(HearAgreement, True), (HearRefusal, False)]
)
def test_the_answer_heard_is_understood(
    simple_pr2_context, hear_type: type[HearScriptedUtterances], agreed: bool
) -> None:
    _, _, extensions = simple_pr2_context
    ask = ask_whether_to_come_along()

    run_plan(
        ask,
        answered_with(extensions=extensions, hear_type=hear_type),
    )

    assert ask.life_cycle_state == LifeCycleValue.SUCCEEDED
    assert ask.hearing.content is agreed


def test_the_question_is_spoken_before_the_answer_is_heard(
    simple_pr2_context,
) -> None:
    _, _, extensions = simple_pr2_context
    ask = ask_whether_to_come_along()

    run_plan(
        ask,
        answered_with(extensions=extensions, hear_type=HearAgreement),
    )

    say, hearing = ask.nodes
    assert isinstance(say, Say)
    assert say.sentence == ask.question
    assert hearing is ask.hearing


def test_a_question_nobody_answers_fails_as_nothing_heard(simple_pr2_context) -> None:
    _, _, extensions = simple_pr2_context
    ask = ask_whether_to_come_along()
    executor = simulated_executor(extensions)
    executor.compile(statechart=statechart_of(executor, ask))

    outcome = executor.attempt()

    assert not outcome.succeeded
    assert ask.life_cycle_state == LifeCycleValue.FAILED
    assert ask.hearing.failure == NothingHeard(listening_time=ask.listening_time)
