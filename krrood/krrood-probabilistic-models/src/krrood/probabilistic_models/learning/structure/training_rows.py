"""
The training rows of a top down structure learner, with what the steps of the learning
derive from all of them once, and samples drawn from some of them.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import numpy.typing as npt
from krrood.random_events.variable import HasVariables, Integer
from sortedcontainers import SortedSet

from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    HostSampleArray,
    SampleLevels,
    SampleRows,
    VariableValues,
)

# %% training rows


@dataclass(kw_only=True)
class TrainingRows(HasVariables):
    """
    The rows a circuit is learned from, encoded as the circuits read them.
    """

    data: HostSampleArray
    """
    The rows, one column per variable.
    """

    variables: SortedSet
    """
    The variables, one per column of the rows.
    """

    mutual_information: BinnedMutualInformation = field(
        default_factory=BinnedMutualInformation
    )
    """
    The discretization of the rows into :attr:`levels`, and the counting of the levels.
    """

    @cached_property
    def levels(self) -> SampleLevels:
        """
        :return: The rows, discretized.
        """
        return self.mutual_information.discretize_rows(
            variables=self.variables, data=self.data
        )

    @cached_property
    def smallest_values(self) -> VariableValues:
        """
        :return: The smallest value of every variable.
        """
        return self.data.min(axis=0)

    @cached_property
    def largest_values(self) -> VariableValues:
        """
        :return: The largest value of every variable.
        """
        return self.data.max(axis=0)

    @cached_property
    def integer_candidates(self) -> dict[int, npt.NDArray[np.float64]]:
        """
        :return: The sorted values the rows hold, per integer column.
        """
        return {
            column: np.unique(self.data[:, column])
            for column, variable in enumerate(self.variables)
            if isinstance(variable, Integer)
        }


# %% samples of rows


@dataclass(kw_only=True)
class RowSample:
    """
    At most a number of rows drawn without replacement from more, on which a step of the
    learning is computed instead of on all of them.
    """

    most_rows: int | None = None
    """
    The most rows drawn; every row is kept if ``None``.
    """

    def drawn(
        self, *, rows: SampleRows, random_number_generator: np.random.Generator
    ) -> SampleRows:
        """
        :param rows: The indices of the rows.
        :param random_number_generator: The source of the draw.
        :return: The sorted indices of the drawn rows, all of them if they are not more
            than :attr:`most_rows`.
        """
        if self.most_rows is None or len(rows) <= self.most_rows:
            return rows
        return np.sort(
            random_number_generator.choice(rows, size=self.most_rows, replace=False)
        )
