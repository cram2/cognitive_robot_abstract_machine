"""
The finitely many states the variables of rows are split into, each the support of a
leaf of its own: the domain of a symbolic variable, intervals of a continuous one.
"""

from __future__ import annotations

# %% imports
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from krrood.random_events.interval import closed, closed_open
from krrood.random_events.variable import Continuous, Symbolic, Variable
from sortedcontainers import SortedSet
from typing_extensions import Generic, TypeVar

from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

from krrood.probabilistic_models.distributions.distributions import (
    SymbolicDistribution,
    UnivariateDistribution,
)
from krrood.probabilistic_models.distributions.uniform import UniformDistribution
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.discrete_layer import (
    SymbolicLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.uniform_layer import (
    UniformLayer,
)
from krrood.probabilistic_models.learning.structure.exceptions import (
    UnsupportedStructureVariableError,
    ValueOutsideDomainError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.symbolic_encoding import (
    SymbolicEncoding,
)
from krrood.probabilistic_models.utils import MissingDict


# %% states of the variables

VariableType = TypeVar("VariableType", bound=Variable)


@dataclass(kw_only=True)
class VariableStates(Generic[VariableType], SubClassSafeGeneric, ABC):
    """
    The finitely many states a variable is split on, each the support of a leaf of its
    own, which together cover every value the variable takes.
    """

    variable: VariableType
    """
    The variable.
    """

    @property
    @abstractmethod
    def number_of_states(self) -> int:
        """
        :return: The number of states.
        """

    @abstractmethod
    def states_of_values(
        self, *, values: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.int64]:
        """
        :param values: Values of the variable, encoded as the circuits read them.
        :return: The state of every value, minus one for a value no state holds.
        """

    @abstractmethod
    def leaf_distribution(self, *, state: int) -> UnivariateDistribution:
        """
        :param state: A state.
        :return: The distribution of the variable given the state, zero outside it.
        """

    @abstractmethod
    def leaf_layer(
        self, *, variable_index: int, states: npt.NDArray[np.int64]
    ) -> Layer:
        """
        :param variable_index: The index of the variable among the circuit's variables.
        :param states: States of the variable.
        :return: The layer whose node ``i`` is the leaf distribution of state ``i``.
        """


@dataclass(kw_only=True)
class SymbolicStates(VariableStates[Symbolic]):
    """
    The elements of the domain of a symbolic variable, each a state of its own.
    """

    @property
    def number_of_states(self) -> int:
        return len(self.variable.domain.simple_sets)

    def states_of_values(
        self, *, values: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.int64]:
        return SymbolicEncoding(variable=self.variable).indices_of_hashes(values=values)

    def leaf_distribution(self, *, state: int) -> SymbolicDistribution:
        element = SymbolicEncoding(variable=self.variable).elements[state]
        return SymbolicDistribution(
            variable=self.variable,
            probabilities=MissingDict(float, {hash(element): 1.0}),
        )

    def leaf_layer(
        self, *, variable_index: int, states: npt.NDArray[np.int64]
    ) -> SymbolicLayer:
        return SymbolicLayer.from_distributions(
            variable_index=variable_index,
            distributions=[
                self.leaf_distribution(state=state) for state in states.tolist()
            ],
        )


@dataclass(kw_only=True)
class IntervalStates(VariableStates[Continuous]):
    """
    Consecutive intervals of a continuous variable, each a state with a uniform
    distribution over it.
    """

    bounds: npt.NDArray[np.float64]
    """
    The increasing bounds of the intervals; every interval but the last excludes its
    upper bound.
    """

    @classmethod
    def from_training_values(
        cls,
        *,
        variable: Continuous,
        values: npt.NDArray[np.float64],
        number_of_intervals: int,
        support_margin: float,
    ) -> IntervalStates:
        """
        :param variable: The variable.
        :param values: The training values of the variable.
        :param number_of_intervals: The most intervals, fewer where quantiles coincide.
        :param support_margin: The share of the range of the values by which the outer
            intervals reach past them, the width itself for a single value.
        :return: The intervals between the quantiles of the values.
        """
        bounds = np.unique(
            np.quantile(values, np.linspace(0.0, 1.0, number_of_intervals + 1))
        )
        margin = support_margin * (bounds[-1] - bounds[0] if len(bounds) > 1 else 1.0)
        bounds = np.concatenate(
            [[bounds[0] - margin], bounds[1:-1], [bounds[-1] + margin]]
        )
        return cls(variable=variable, bounds=bounds)

    @property
    def number_of_states(self) -> int:
        return len(self.bounds) - 1

    def states_of_values(
        self, *, values: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.int64]:
        """
        :return: The interval of every value, a value outside all of them in the
            nearest one, see :meth:`VariableStates.states_of_values`.
        """
        return np.searchsorted(self.bounds[1:-1], values, side="right").astype(np.int64)

    def leaf_distribution(self, *, state: int) -> UniformDistribution:
        lower, upper = float(self.bounds[state]), float(self.bounds[state + 1])
        interval = (
            closed(lower, upper)
            if state == self.number_of_states - 1
            else closed_open(lower, upper)
        )
        return UniformDistribution(
            variable=self.variable, interval=interval.simple_sets[0]
        )

    def leaf_layer(
        self, *, variable_index: int, states: npt.NDArray[np.int64]
    ) -> UniformLayer:
        return UniformLayer.from_distributions(
            variable_index=variable_index,
            distributions=[
                self.leaf_distribution(state=state) for state in states.tolist()
            ],
        )


# %% discretization of rows


@dataclass(kw_only=True)
class StateDiscretization:
    """
    Splits every variable of rows into states: the domain of a symbolic variable, the
    intervals between quantiles of the training values of a continuous one.
    """

    number_of_intervals: int = 20
    """
    The most intervals between quantiles of its training values that a continuous
    variable is split into, each with a uniform leaf.
    """

    support_margin: float = 0.1
    """
    The share of the range of a continuous variable's training values by which its outer
    intervals reach past them.
    """

    def variable_states_of_training_rows(
        self, *, variables: SortedSet, data: npt.NDArray[np.float64]
    ) -> list[VariableStates]:
        """
        :param variables: The variables, one per column of the rows.
        :param data: The training rows, encoded as the circuits read them.
        :return: The states of every variable: the domain of a symbolic one, intervals
            of a continuous one.
        :raises UnsupportedStructureVariableError: If a variable is neither symbolic nor
            continuous.
        """
        result = []
        for column, variable in enumerate(variables):
            if isinstance(variable, Symbolic):
                result.append(SymbolicStates(variable=variable))
                continue
            if not isinstance(variable, Continuous):
                raise UnsupportedStructureVariableError(variable=variable)
            result.append(
                IntervalStates.from_training_values(
                    variable=variable,
                    values=data[:, column],
                    number_of_intervals=self.number_of_intervals,
                    support_margin=self.support_margin,
                )
            )
        return result

    def states_of_rows(
        self,
        *,
        variable_states: list[VariableStates],
        data: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.int64]:
        """
        :param variable_states: The states of every variable, one per column.
        :param data: Rows encoded as the circuits read them.
        :return: The state of every value.
        :raises ValueOutsideDomainError: If no state holds a value.
        """
        # Column-major, so that :meth:`DistinctStates.from_states` reads every column
        # without copying the rows.
        result = np.stack(
            [
                states.states_of_values(values=data[:, column])
                for column, states in enumerate(variable_states)
            ]
        ).T
        outside_rows, outside_columns = np.nonzero(result < 0)
        if len(outside_rows):
            raise ValueOutsideDomainError(
                variable=variable_states[int(outside_columns[0])].variable,
                row=int(outside_rows[0]),
            )
        return result
