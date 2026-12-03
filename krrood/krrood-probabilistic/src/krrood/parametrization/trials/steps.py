"""
Trials that record the steps they went through, as parts the relational models learn a
template for, alongside statistics of how many steps of each kind a trial had.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from typing_extensions import Generic, TypeVar

from krrood.entity_query_language.factories import variable
from krrood.parametrization.feature_extraction.aggregations import (
    AggregationStatistic,
    aggregation_statistic,
)
from krrood.parametrization.trials.exceptions import StepPositionsNotConsecutive
from krrood.parametrization.trials.records import (
    MeasurementsTypeVar,
    ParametersTypeVar,
    Trial,
)
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

# %% one step of a trial

StepKindTypeVar = TypeVar("StepKindTypeVar", bound=Enum)
"""
The kinds of step a behaviour is made of.
"""


@dataclass(kw_only=True)
class TrialStep(Generic[StepKindTypeVar], SubClassSafeGeneric):
    """
    One step of a trial, such as winding up before a throw.

    A subclass binds the kinds of step of its behaviour and declares, as its own fields,
    the step parameters every kind shares.
    """

    kind: StepKindTypeVar
    """
    What the step does.
    """

    position: int
    """
    When the step ran among the steps of its trial, counted from ``0``.
    """


StepTypeVar = TypeVar("StepTypeVar", bound=TrialStep)
"""
A step of a trial.
"""

# %% a trial made of steps


@dataclass(kw_only=True)
class TrialWithSteps(
    Trial[ParametersTypeVar, MeasurementsTypeVar],
    Generic[ParametersTypeVar, MeasurementsTypeVar, StepTypeVar],
):
    """
    A trial that records the steps it went through.

    The steps are exchangeable parts: the order they ran in is their
    :attr:`TrialStep.position`, not their order in :attr:`steps`.
    """

    steps: list[StepTypeVar]
    """
    The steps the trial went through.
    """

    def __post_init__(self) -> None:
        """
        :raises StepPositionsNotConsecutive: If the positions of the steps do not
            number them from ``0`` on, each once.
        """
        positions = [step.position for step in self.steps]
        if sorted(positions) != list(range(len(positions))):
            raise StepPositionsNotConsecutive(positions=positions)


TrialWithStepsTypeVar = TypeVar("TrialWithStepsTypeVar", bound=TrialWithSteps)
"""
A trial that records the steps it went through.
"""

# %% statistics of the steps of a trial


@dataclass(kw_only=True, eq=False)
class TrialStepAggregations(AggregationStatistic[TrialWithStepsTypeVar]):
    """
    The statistics of the steps of a trial that the trial's own model holds.

    A subclass binds the type of the trials and declares, for each kind of step, an
    :func:`~krrood.parametrization.feature_extraction.aggregations.aggregation_statistic`
    that returns its :meth:`count_of_kind`.
    """

    @aggregation_statistic(variable(TrialWithSteps, domain=[]).steps)
    def step_count(self) -> int:
        """
        How many steps the trial went through.
        """
        return len(self.steps)

    def count_of_kind(self, *, kind: Enum) -> int:
        """
        :param kind: A kind of step.
        :return: How many steps of that kind the trial went through.
        """
        return sum(step.kind == kind for step in self.steps)
