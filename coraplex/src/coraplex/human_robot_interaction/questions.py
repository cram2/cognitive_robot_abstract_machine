"""
The actions with which the robot asks people something and understands their answer.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from typing_extensions import Generic

from coraplex.human_robot_interaction.hearing import Hear, HearScriptedUtterances
from coraplex.human_robot_interaction.interpretations import ContentT, Interpretation
from coraplex.human_robot_interaction.saying import Say, SayInLog
from coraplex.robot_plans.actions.base import SequentialAction
from cramph.node import StatechartNode, expanded_child_field
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

# %% asking


@dataclass(eq=False, repr=False, kw_only=True)
class AskAction(SequentialAction, Generic[ContentT], SubClassSafeGeneric):
    """
    Speaks :attr:`question` and then hears the answer, so the robot does not hear its
    own question.

    It succeeds once an answer was understood, whatever it means: a refusal is an
    answer, not a failure. It fails as its :attr:`hearing` does.
    """

    question: str
    """
    The words the robot asks.
    """

    interpretation: Interpretation[ContentT]
    """
    How the answer is understood.
    """

    listening_time: float
    """
    How many seconds the robot waits for an answer after it asked.
    """

    say_type: type[Say] = field(init=False, default=SayInLog)
    """
    The kind of node speaking :attr:`question`, as set by the plan transformations
    configuring the action.
    """

    hear_type: type[Hear] = field(init=False, default=HearScriptedUtterances)
    """
    The kind of node hearing the answer, as set by the plan transformations configuring
    the action; nobody answers unless one does.
    """

    hearing: Hear[ContentT] | None = expanded_child_field(default=None)
    """
    The step hearing the answer, ``None`` until the action was expanded.
    """

    @property
    def answer(self) -> ContentT | None:
        """
        :return: What the answer means, ``None`` until an answer was understood.
        """
        if self.hearing is None:
            return None
        return self.hearing.content

    def create_steps(self) -> list[StatechartNode]:
        self.hearing = self.hear_type.from_robot(
            robot=self.robot,
            interpretation=self.interpretation,
            listening_time=self.listening_time,
        )
        return [
            self.say_type.from_robot(robot=self.robot, sentence=self.question),
            self.hearing,
        ]
