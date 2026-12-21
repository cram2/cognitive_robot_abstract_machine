"""
Greedy structure searches over structured deterministic circuits that record their
operations, score every step on validation rows and keep the circuit of the best step.
"""

from __future__ import annotations

# %% imports
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import numpy.typing as npt
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from sortedcontainers import SortedSet
from typing_extensions import Generic, TypeVar

from krrood.probabilistic_models.adapters.circuit_representations import (
    CircuitRepresentations,
)
from krrood.probabilistic_models.learning.structure.exceptions import (
    NoRowsToFitError,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
    MutualInformationEstimator,
)
from krrood.probabilistic_models.learning.structure.structured_deterministic_circuit import (
    DistinctStates,
    StructuredDeterministicCircuit,
)
from krrood.probabilistic_models.learning.structure.variable_states import (
    StateDiscretization,
    VariableStates,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)

OperationType = TypeVar("OperationType")
StartingPointType = TypeVar("StartingPointType")
StructureType = TypeVar("StructureType")


# %% search history


@dataclass(kw_only=True)
class SearchHistory(Generic[OperationType], SubClassSafeGeneric):
    """
    The operations of a search and the validation log-likelihoods they led to.
    """

    operations: list[OperationType] = field(default_factory=list)
    """
    The operations made, in order.
    """

    mean_validation_log_likelihoods: list[float] = field(default_factory=list)
    """
    The mean log-likelihood of the validation rows before the first operation and after
    every operation.
    """

    def best_operations(self) -> list[OperationType]:
        """
        :return: The operations up to the one after which the validation log-likelihood
            was highest, none if it was highest before the first.
        """
        return self.operations[: int(np.argmax(self.mean_validation_log_likelihoods))]


@dataclass(kw_only=True)
class StructureSearchRun:
    """
    The circuit a greedy structure search learned and the validation log-likelihoods of
    its search.
    """

    circuit: LayeredProbabilisticCircuit
    """
    The circuit after the operation with the highest validation log-likelihood, numpy
    parameters.
    """

    mean_validation_log_likelihoods: list[float]
    """
    The mean log-likelihood of the validation rows before the first operation and after
    every operation of the search.
    """


# %% greedy structure search


@dataclass(kw_only=True)
class GreedyStructureSearch(
    Generic[StartingPointType, StructureType, OperationType],
    SubClassSafeGeneric,
    StateDiscretization,
    ABC,
):
    """
    Learns a structured deterministic circuit by growing one built from a starting point
    the training rows give, one recorded operation at a time, and keeps the circuit of
    the operation with the best validation log-likelihood.
    """

    mutual_information: MutualInformationEstimator = field(
        default_factory=BinnedMutualInformation
    )
    """
    The estimator of the mutual information the starting point is built from.
    """

    pseudocount: float = 1.0
    """
    The count added to every edge of a sum unit when its weights are estimated.
    """

    maximum_units: int = 150_000
    """
    The number of units of the circuit at which the search stops.
    """

    maximum_duration: timedelta | None = None
    """
    The time after which the search makes no further operation, no limit if ``None``.
    """

    patience: int = 100
    """
    The number of operations after the best validation log-likelihood so far that the
    search makes before it stops.
    """

    def learn(
        self,
        *,
        variables: SortedSet,
        data: npt.NDArray[np.float64],
        validation_data: npt.NDArray[np.float64],
    ) -> StructureSearchRun:
        """
        :param variables: The symbolic and continuous variables, one per column of the
            rows.
        :param data: The training rows, encoded as the circuits read them.
        :param validation_data: The validation rows, encoded the same way.
        :return: The circuit with the best validation log-likelihood of the search.
        :raises UnsupportedStructureVariableError: If a variable is neither symbolic nor
            continuous.
        :raises NoRowsToFitError: If the training or validation rows are empty.
        """
        if len(data) == 0 or len(validation_data) == 0:
            raise NoRowsToFitError()
        variable_states = self.variable_states_of_training_rows(
            variables=variables, data=data
        )
        states = DistinctStates.from_states(
            states=self.states_of_rows(variable_states=variable_states, data=data)
        )
        validation_states = DistinctStates.from_states(
            states=self.states_of_rows(
                variable_states=variable_states, data=validation_data
            )
        )
        starting_point = self.starting_point(variables=variables, data=data)
        searched = self.initial_structure(
            starting_point=starting_point, variable_states=variable_states
        )
        history = SearchHistory()
        self.search(
            structure=searched,
            states=states,
            validation_states=validation_states,
            history=history,
        )
        best_operations = history.best_operations()
        if len(best_operations) != len(history.operations):
            searched = self.initial_structure(
                starting_point=starting_point, variable_states=variable_states
            )
            for operation in best_operations:
                self.replay(operation=operation, structure=searched)
            self.deterministic_circuit(structure=searched).fit(
                states=states, pseudocount=self.pseudocount
            )
        return StructureSearchRun(
            circuit=CircuitRepresentations().convert(
                circuit=self.deterministic_circuit(structure=searched).circuit,
                representation=LayeredProbabilisticCircuit,
            ),
            mean_validation_log_likelihoods=history.mean_validation_log_likelihoods,
        )

    def has_reached_limits(
        self, *, structure: StructureType, elapsed: timedelta
    ) -> bool:
        """
        :param structure: The structure searched.
        :param elapsed: The time the search has taken so far.
        :return: Whether the circuit has reached :attr:`maximum_units` or
            :attr:`maximum_duration` has passed.
        """
        return len(
            self.deterministic_circuit(structure=structure).circuit.graph
        ) >= self.maximum_units or (
            self.maximum_duration is not None and elapsed >= self.maximum_duration
        )

    def has_run_out_of_patience(self, *, history: SearchHistory) -> bool:
        """
        :param history: The history of the search so far.
        :return: Whether :attr:`patience` operations have passed since the best
            validation log-likelihood so far.
        """
        scores = history.mean_validation_log_likelihoods
        return len(scores) - 1 - int(np.argmax(scores)) >= self.patience

    @abstractmethod
    def starting_point(
        self, *, variables: SortedSet, data: npt.NDArray[np.float64]
    ) -> StartingPointType:
        """
        :param variables: The variables, one per column of the rows.
        :param data: The training rows.
        :return: What the initial structure is built from.
        """

    @abstractmethod
    def initial_structure(
        self,
        *,
        starting_point: StartingPointType,
        variable_states: list[VariableStates],
    ) -> StructureType:
        """
        :param starting_point: What the structure is built from.
        :param variable_states: The states of every variable, one per column.
        :return: A new structure the search starts from.
        """

    @abstractmethod
    def search(
        self,
        *,
        structure: StructureType,
        states: DistinctStates,
        validation_states: DistinctStates,
        history: SearchHistory[OperationType],
    ) -> None:
        """
        Grow the structure until the search stops, its parameters estimated from the
        training rows after the last operation.

        :param structure: The initial structure, changed in place.
        :param states: The distinct training rows.
        :param validation_states: The distinct validation rows.
        :param history: Extended by every operation and the validation log-likelihood
            before the first operation and after every operation.
        """

    @abstractmethod
    def replay(self, *, operation: OperationType, structure: StructureType) -> None:
        """
        Make a recorded operation again.

        :param operation: An operation of the search.
        :param structure: The structure the operations before it were replayed on,
            changed in place.
        """

    @abstractmethod
    def deterministic_circuit(
        self, *, structure: StructureType
    ) -> StructuredDeterministicCircuit:
        """
        :param structure: A structure of the search.
        :return: Its circuit and supports.
        """
