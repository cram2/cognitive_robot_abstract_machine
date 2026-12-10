"""
The multinomial distribution, a joint probability table over several discrete variables.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from typing_extensions import Self, Any, Iterable

from krrood.patterns.dataclass_deep_copy import DataclassDeepcopyMixin
from krrood.probabilistic_models.exceptions import ShapeMismatchError
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    SymbolicDistribution,
    ProductUnit,
    SumUnit,
    ProbabilisticCircuit,
    leaf,
)
from krrood.probabilistic_models.probabilistic_model import ProbabilisticModel
from krrood.probabilistic_models.query_results import (
    LogConditioning,
    LogMode,
    LogTruncation,
)
from krrood.probabilistic_models.utils import MissingDict
from krrood.random_events.product_algebra import SimpleEvent, Event
from krrood.random_events.variable import Symbolic, Variable


@dataclass(kw_only=True)
class MultinomialDistribution(ProbabilisticModel, DataclassDeepcopyMixin):
    """
    A multinomial distribution over symbolic random variables.
    """

    distribution_variables: tuple[Symbolic, ...]
    """
    The variables of the distribution.
    """

    probabilities: npt.NDArray | None = field(default=None)
    """
    The probability mass function.

    The dimensions correspond to the variables in the same order. The first dimension
    indexes over the first variable and so on. If no probabilities are provided in the
    constructor, the probabilities are initialized with ones.
    """

    def __post_init__(self):
        """
        Make all outcomes equally likely if no probabilities are given.

        :raises ShapeMismatchError: If the probabilities do not match the variable
            domains.
        """
        shape = tuple(len(variable.domain.simple_sets) for variable in self.variables)

        if self.probabilities is None:
            self.probabilities = np.ones(shape)
            self.probabilities /= self.probabilities.sum()

        if shape != self.probabilities.shape:
            raise ShapeMismatchError(
                received_shape=self.variables, expected_shape=self.probabilities.shape
            )

    @property
    def variables(self) -> tuple[Symbolic, ...]:
        return tuple(self.distribution_variables)

    @property
    def support(self) -> Event:
        raise NotImplementedError

    def sample(self, *, amount: int) -> npt.NDArray:
        return None

    def marginal(self, *, variables: Iterable[Symbolic]) -> Self:
        """
        See :meth:`ProbabilisticModel.marginal`.

        :param variables: The variables to keep.
        :return: The distribution over those variables.
        """
        # calculate which variables to marginalize over as the difference between variables and self.variables
        axis = tuple(
            self.variables.index(variable)
            for variable in self.variables
            if variable not in variables
        )

        # marginalize the probabilities over the axis
        probabilities = np.sum(self.probabilities, axis=axis)

        result = MultinomialDistribution(
            distribution_variables=variables, probabilities=probabilities
        )
        result.normalize()
        return result

    def log_mode(self) -> LogMode:
        likelihood = np.max(self.probabilities)
        indices_of_maximum = np.transpose(
            np.asarray(self.probabilities == likelihood).nonzero()
        )

        hash_map_variable_values = {
            variable: list(variable.domain.hash_map.values())
            for variable in self.variables
        }

        mode = None
        for index_of_maximum in indices_of_maximum:
            current_mode = SimpleEvent.from_data(
                {
                    variable: hash_map_variable_values[variable][value]
                    for variable, value in zip(self.variables, index_of_maximum)
                }
            ).as_composite_set()
            if mode is None:
                mode = current_mode
            else:
                mode |= current_mode

        return LogMode(event=mode, log_likelihood=np.log(likelihood))

    def log_conditional(self, *, point: dict[Variable, Any]) -> LogConditioning[Self]:
        event = SimpleEvent.from_data(point)
        event.fill_missing_variables(variables=self.variables)
        truncation = self.log_truncated(event=event.as_composite_set())
        return LogConditioning(
            distribution=truncation.distribution,
            log_likelihood=truncation.log_probability,
        )

    def __eq__(self, other: Self) -> bool:
        """
        Compare self with other and return the boolean result.

        Two discrete random variables are equal only if the probability mass functions
        are equal and the order of dimensions are equal.
        """
        return (
            isinstance(other, self.__class__)
            and self.variables == other.variables
            and self.probabilities.shape == other.probabilities.shape
            and np.allclose(self.probabilities, other.probabilities)
        )

    def __str__(self):
        return "P({}): \n".format(", ".join(var.name for var in self.variables)) + str(
            self.probabilities
        )

    def to_tabulate(self) -> list[list[str]]:
        """
        :return: a pretty table of the distribution.
        """
        columns = [[var.name for var in self.variables] + ["P"]]
        events = list(
            list(event)
            for event in itertools.product(
                *[
                    [simple_set.element for simple_set in var.domain.simple_sets]
                    for var in self.variables
                ]
            )
        )
        events = np.concatenate(
            (events, self.probabilities.reshape(-1, 1)), axis=1
        ).tolist()
        table = columns + events
        return table

    def probability_of_simple_event(self, *, event: SimpleEvent) -> float:
        indices = self.indices_from_simple_event(event=event)
        return self.probabilities[np.ix_(*indices)].sum()

    def log_likelihood(self, *, events: npt.NDArray) -> npt.NDArray:
        return np.log(self.probabilities[tuple(events.T)])

    def log_truncated(
        self, *, event: Event, singleton_allowed: bool = False
    ) -> LogTruncation[Self]:
        probabilities = np.zeros_like(self.probabilities)

        for simple_event in event.simple_sets:
            probabilities += self.probabilities_from_simple_event(event=simple_event)

        sum_of_probabilities = probabilities.sum()
        if sum_of_probabilities == 0:
            return LogTruncation.impossible()

        result = MultinomialDistribution(
            distribution_variables=self.variables, probabilities=probabilities
        )
        result.normalize()
        return LogTruncation(
            distribution=result, log_probability=np.log(sum_of_probabilities)
        )

    def indices_from_simple_event(self, *, event: SimpleEvent) -> tuple[list[int], ...]:
        """
        Calculate the indices that can be used to access the underlying probability
        array from a simple event.

        :param event: The simple event.
        :return: The indices.
        """
        hash_map_variable_keys = {
            variable: list(variable.domain.hash_map) for variable in self.variables
        }
        return tuple(
            [
                hash_map_variable_keys[variable].index(hash(simple_set))
                for simple_set in event[variable]
            ]
            for variable in self.variables
        )

    def probabilities_from_simple_event(self, *, event: SimpleEvent) -> npt.NDArray:
        """
        Calculate the probabilities array for a simple event.

        :param event: The simple event.
        :return: The array of probabilities that apply to this event.
        """
        indices = np.ix_(*self.indices_from_simple_event(event=event))
        probabilities = np.zeros_like(self.probabilities)
        probabilities[indices] = self.probabilities[indices]
        return probabilities

    def normalize(self):
        """
        Normalize the distribution inplace.
        """
        normalized_probabilities = self.probabilities / np.sum(self.probabilities)
        self.probabilities = normalized_probabilities

    def as_probabilistic_circuit(self) -> SumUnit:
        """
        Convert this distribution to a probabilistic circuit.

        A deterministic sum unit with decomposable children is used to describe every
        state. The size of the circuit is equal to the size of `self.probabilities`.

        :return: The distribution as a probabilistic circuit.
        """
        pc = ProbabilisticCircuit()

        # initialize the result as a deterministic sum unit
        result = SumUnit(probabilistic_circuit=pc)

        # iterate through all states of this distribution
        for event in itertools.product(
            *[
                list(range(len(variable.domain.simple_sets)))
                for variable in self.variables
            ]
        ):
            # create a product unit for the current state
            product_unit = ProductUnit(probabilistic_circuit=pc)

            # iterate through all variables
            for variable, value in zip(self.variables, event):
                # create probabilities for the current variables state as one hot encoding
                weights = MissingDict(float)
                weights[hash(value)] = 1.0

                # create a distribution for the current variable
                distribution = SymbolicDistribution(
                    variable=variable, probabilities=weights
                )

                # mount the distribution to the product unit
                product_unit.add_subcircuit(subcircuit=leaf(distribution, pc))

            # calculate the probability of the current state
            probability = self.likelihood(events=np.array([event]))[0]

            # mount the product unit to the result
            result.add_subcircuit(
                subcircuit=product_unit, log_weight=np.log(probability)
            )

        return result

    def encode_full_evidence_event(self, *, event: Iterable) -> list[int]:
        """
        Encode a full evidence event into a list of integers.

        :param event: The event to encode.
        :return: The encoded event.
        """
        return [
            variable.encode(value) for variable, value in zip(self.variables, event)
        ]

    def fit(self, *, data: npt.NDArray) -> Self:
        """
        Fit the distribution to the data.

        :param data: The data to fit the distribution to.
        :return: The fitted distribution.
        """
        self.probabilities = np.zeros_like(self.probabilities)
        uniques, counts = np.unique(data, return_counts=True, axis=0)
        self.probabilities[tuple(uniques.astype(int).T)] = counts
        self.normalize()
        return self
