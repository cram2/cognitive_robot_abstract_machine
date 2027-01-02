"""
Univariate distributions: continuous, discrete, symbolic, integer and Dirac delta
distributions.
"""

from __future__ import annotations

import os
from abc import abstractmethod
from dataclasses import dataclass, field
from typing_extensions import (
    Union,
    Iterable,
    Any,
    Hashable,
    Self,
    Dict,
    List,
    Tuple,
    Optional,
    Set as PythonSet,
)

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
from krrood.patterns.dataclass_deep_copy import DataclassDeepcopyMixin
from krrood.probabilistic_models.exceptions import UndefinedOperationError
from krrood.random_events.interval import (
    Interval,
    SimpleInterval,
    Bound,
    singleton,
    closed,
)
from krrood.random_events.product_algebra import Event, SimpleEvent, VariableMap

from krrood.probabilistic_models.constants import SCALING_FACTOR_FOR_EXPECTATION_IN_PLOT
from krrood.probabilistic_models.probabilistic_model import (
    ProbabilisticModel,
    OrderType,
    MomentType,
    CenterType,
)
from krrood.probabilistic_models.query_results import (
    LogConditioning,
    LogMode,
    LogTruncation,
    UnivariateLogMode,
)
from krrood.probabilistic_models.utils import (
    MissingDict,
    interval_as_array,
    simple_interval_as_array,
)
from krrood.random_events.set import SetElement, Set
from krrood.random_events.sigma_algebra import AbstractCompositeSet
from krrood.random_events.variable import Variable, Continuous, Symbolic, Integer


@dataclass(kw_only=True)
class UnivariateDistribution(ProbabilisticModel, DataclassDeepcopyMixin):
    """
    Abstract Base class for Univariate distributions.
    """

    variable: Variable

    @property
    def variables(self) -> tuple[Variable, ...]:
        return (self.variable,)

    @property
    def support(self) -> Event:
        return SimpleEvent.from_data(
            {self.variable: self.univariate_support}
        ).as_composite_set()

    @property
    @abstractmethod
    def univariate_support(self) -> AbstractCompositeSet:
        """
        :return: The univariate support of the distribution. This is not an Event.
        """
        raise NotImplementedError

    def log_mode(self) -> LogMode:
        univariate_mode = self.univariate_log_mode()
        return LogMode(
            event=SimpleEvent.from_data(
                {self.variable: univariate_mode.assignment}
            ).as_composite_set(),
            log_likelihood=univariate_mode.log_likelihood,
        )

    @abstractmethod
    def univariate_log_mode(self) -> UnivariateLogMode:
        """
        :return: The most likely values of the variable and their log-likelihood.
        """
        raise NotImplementedError

    def marginal(self, *, variables: Iterable[Variable]) -> Self | None:
        """
        See :meth:`ProbabilisticModel.marginal`.

        :param variables: The variables to keep.
        :return: This distribution, or ``None`` if its variable is not among them.
        """
        if self.variable in variables:
            return self
        else:
            return None

    def composite_set_from_event(self, *, event: Event) -> AbstractCompositeSet:
        """
        Extract the composite set from the event that is relevant for this distribution.

        :param event: The event
        :return: The composite set
        """
        return event.marginal(variables=set(self.variables)).simple_sets[0][
            self.variable
        ]

    @abstractmethod
    def log_conditional_of_composite_set(
        self, *, event: AbstractCompositeSet, singleton_allowed: bool = False
    ) -> LogTruncation[UnivariateDistribution]:
        """
        :param event: The values of the variable to keep.
        :param singleton_allowed: Whether a single value is conditioned on, for a
            distribution that gives single values no probability.
        :return: The distribution restricted to the values and renormalized, and the
            log-probability of the values; impossible where they have none.
        """

    def log_likelihood_of_value(self, *, value: Any) -> float:
        """
        :param value: A value of the variable.
        :return: The log-likelihood that :meth:`log_conditional` gives the value.
        """
        return self.log_conditional(point={self.variable: value}).log_likelihood

    @property
    def abbreviated_symbol(self) -> str:
        return "P"


@dataclass(eq=False, kw_only=True)
class ContinuousDistribution(UnivariateDistribution):
    """
    Abstract base class for continuous distributions.
    """

    variable: Continuous = field(kw_only=True)

    @property
    @abstractmethod
    def univariate_support(self) -> Interval:
        raise NotImplementedError

    def cumulative_distribution_function(self, *, events: npt.NDArray) -> npt.NDArray:
        """
        Calculate the cumulative distribution function at the events.

        :param events: The data
        :return: The cumulative distribution function at x
        """
        raise NotImplementedError

    def probability_of_simple_event(self, *, event: SimpleEvent) -> float:
        interval: Interval = event[self.variable]
        points = interval_as_array(interval)
        upper_bound_cdf = self.cumulative_distribution_function(events=points[:, (1,)])
        lower_bound_cdf = self.cumulative_distribution_function(events=points[:, (0,)])
        return (upper_bound_cdf - lower_bound_cdf).sum()

    def log_truncated(
        self, *, event: Event, singleton_allowed: bool = False
    ) -> LogTruncation[ContinuousDistribution]:
        if event.is_empty():
            return LogTruncation.impossible()
        return self.log_conditional_of_composite_set(
            event=self.composite_set_from_event(event=event),
            singleton_allowed=singleton_allowed,
        )

    def log_conditional_of_composite_set(
        self, *, event: Interval, singleton_allowed: bool = False
    ) -> LogTruncation[ContinuousDistribution]:
        if event.is_empty():
            return LogTruncation.impossible()
        if len(event.simple_sets) > 1:
            raise UndefinedOperationError(model=self)
        return self.log_conditional_from_simple_interval(
            interval=event.simple_sets[0], singleton_allowed=singleton_allowed
        )

    def log_conditional(
        self, *, point: dict[Variable, Any]
    ) -> LogConditioning[DiracDeltaDistribution]:
        value = point[self.variable]
        log_pdf_value = self.log_likelihood(events=np.array([[value]]))[0]

        if log_pdf_value == -np.inf:
            return LogConditioning.impossible()

        return LogConditioning(
            distribution=DiracDeltaDistribution(
                variable=self.variable,
                location=value,
                density_cap=np.exp(log_pdf_value),
            ),
            log_likelihood=log_pdf_value,
        )

    def log_conditional_from_simple_interval(
        self, *, interval: SimpleInterval, singleton_allowed: bool = False
    ) -> LogTruncation[ContinuousDistribution]:
        """
        Calculate the truncated distribution given a simple interval.

        :param interval: The simple interval
        :param singleton_allowed: Whether the simple interval is allowed to be a
            singleton.
        :return: The truncated distribution and the log-probability of the interval.
        """
        if singleton_allowed and interval.is_singleton():
            log_likelihood = self.log_likelihood(events=np.array([[interval.lower]]))[0]
            if log_likelihood == -np.inf:
                return LogTruncation.impossible()

            return LogTruncation(
                distribution=DiracDeltaDistribution(
                    variable=self.variable,
                    location=interval.lower,
                    density_cap=1.0,
                ),
                log_probability=log_likelihood,
            )
        else:
            return self.log_conditional_from_simple_interval_if_not_singleton(
                interval=interval
            )

    @abstractmethod
    def log_conditional_from_simple_interval_if_not_singleton(
        self, *, interval: SimpleInterval
    ) -> LogTruncation[ContinuousDistribution]:
        """
        Calculate the truncated distribution given a simple interval that is not a
        singleton.

        :param interval: The simple interval
        :return: The truncated distribution and the log-probability of the interval.
        """


@dataclass(eq=False, kw_only=True)
class ContinuousDistributionWithConstrainedSupport(ContinuousDistribution):
    """
    Abstract base class for continuous distributions with constrained support.
    """

    interval: SimpleInterval
    """
    The interval of the distribution.
    """

    @property
    def lower(self) -> float:
        return self.interval.lower

    @property
    def upper(self) -> float:
        return self.interval.upper

    @property
    def univariate_support(self) -> Interval:
        return self.interval.as_composite_set()

    def left_included_condition(self, *, x: npt.NDArray) -> npt.NDArray:
        """
        Check if x is included in the left bound of the interval.

        :param x: The data
        :return: A boolean array
        """
        return (
            self.interval.lower <= x
            if self.interval.left == Bound.CLOSED
            else self.interval.lower < x
        )

    def right_included_condition(self, *, x: npt.NDArray) -> npt.NDArray:
        """
        Check if x is included in the right bound of the interval.

        :param x: The data
        :return: A boolean array
        """
        return (
            x < self.interval.upper
            if self.interval.right == Bound.OPEN
            else x <= self.interval.upper
        )

    def included_condition(self, *, x: npt.NDArray) -> npt.NDArray:
        """
        Check if x is included in interval.

        :param x: The data
        :return: A boolean array
        """
        return self.left_included_condition(x=x) & self.right_included_condition(x=x)

    def log_likelihood(self, *, events: npt.NDArray) -> npt.NDArray:
        result = np.full(events.shape[:-1], -np.inf)
        include_condition = self.included_condition(x=events)
        filtered_x = events[include_condition].reshape(-1, 1)
        result[include_condition[:, 0]] = self.log_likelihood_without_bounds_check(
            x=filtered_x
        )
        return result

    @abstractmethod
    def log_likelihood_without_bounds_check(self, *, x: npt.NDArray) -> npt.NDArray:
        """
        Evaluate the logarithmic likelihood function at `x` without checking the
        inclusion into the interval.

        :param x: x where p(x) > 0
        :return: log(p(x))
        """
        raise NotImplementedError

    def apply_translation(self, *, translation: dict[Variable, float]) -> None:
        """
        Moves the :attr:`interval` by the translation of the variable.
        """
        new_interval = SimpleInterval.from_data(
            lower=self.interval.lower + translation[self.variable],
            upper=self.interval.upper + translation[self.variable],
            left=self.interval.left,
            right=self.interval.right,
        )
        self.interval = new_interval

    def apply_scaling(self, *, scaling: dict[Variable, float]) -> None:
        """
        Multiplies the bounds of the :attr:`interval` by the scaling of the variable.
        """
        new_interval = SimpleInterval.from_data(
            lower=self.interval.lower * scaling[self.variable],
            upper=self.interval.upper * scaling[self.variable],
            left=self.interval.left,
            right=self.interval.right,
        )
        self.interval = new_interval


@dataclass(eq=False, kw_only=True)
class DiscreteDistribution(UnivariateDistribution):
    """
    Abstract base class for univariate discrete distributions.
    """

    variable: Symbolic | Integer = field(kw_only=True)

    probabilities: MissingDict = field(
        kw_only=True, default_factory=lambda: MissingDict(float)
    )
    """
    The probability of every value of the variable as an event holds it: the integer
    itself, or the position of a symbol in the domain of its variable.
    """

    def __post_init__(self):
        if not isinstance(self.probabilities, MissingDict):
            self.probabilities = MissingDict(float, self.probabilities)

    def log_likelihood(self, *, events: npt.NDArray) -> npt.NDArray:
        keys = np.array([int(value) for value in events[:, 0]])
        result = np.full(len(keys), -np.inf)
        for key, probability in self.probabilities.items():
            result[keys == key] = np.log(probability)
        return result

    def fit(self, *, data: npt.NDArray) -> Self:
        """
        Fit the distribution to the data.

        The probabilities are set equal to the frequencies in the data. The data
        contains the indices of the domain elements (if symbolic) or the values (if
        integer).

        :param data: The data.
        :return: The fitted distribution
        """
        unique, counts = np.unique(data, return_counts=True)
        probabilities = MissingDict(float)
        for value, count in zip(unique, counts):
            probabilities[int(value)] = count / len(data)
        self.probabilities = probabilities
        return self

    @abstractmethod
    def probabilities_for_plotting(self) -> dict[int | str, float]:
        """
        :return: The probabilities as dict that can be plotted.
        """
        raise NotImplementedError

    def plot(self, **kwargs) -> list[go.Bar]:
        """
        Plot the distribution.
        """
        probabilities = self.probabilities_for_plotting()
        max_likelihood = max(probabilities.values())
        non_mode_trace = {x: p for x, p in probabilities.items() if p != max_likelihood}
        traces = [
            go.Bar(
                x=list(non_mode_trace.keys()),
                y=list(non_mode_trace.values()),
                name="Probability",
            )
        ]

        mode = [key for key, value in probabilities.items() if value == max_likelihood]
        traces.append(go.Bar(x=mode, y=[max_likelihood] * len(mode), name="Mode"))
        return traces

    def normalize(self):
        """
        Normalize the distribution.
        """
        total = sum(self.probabilities.values())
        for key in self.probabilities:
            self.probabilities[key] /= total

    def log_truncated(
        self, *, event: Event, singleton_allowed: bool = False
    ) -> LogTruncation[Self]:
        # construct event
        condition = self.composite_set_from_event(event=event)
        return self.log_conditional_of_composite_set(event=condition)

    def log_conditional(self, *, point: dict[Variable, Any]) -> LogConditioning[Self]:
        truncation = self.log_conditional_of_composite_set(
            event=self.variable.make_value(value=point[self.variable])
        )
        return LogConditioning(
            distribution=truncation.distribution,
            log_likelihood=truncation.log_probability,
        )

    def log_conditional_of_composite_set(
        self, *, event: AbstractCompositeSet, singleton_allowed: bool = False
    ) -> LogTruncation[Self]:
        # calculate new probabilities
        new_probabilities = MissingDict(float)
        for x, p_x in self.probabilities.items():
            if x in event:
                new_probabilities[x] = p_x

        return self._log_truncated_to(probabilities=new_probabilities)

    def _log_truncated_to(self, *, probabilities: MissingDict) -> LogTruncation[Self]:
        """
        :param probabilities: The probabilities of the values that remain possible.
        :return: The distribution over those values and the log-probability of them, or
            an impossible truncation if they have none.
        """
        probability = sum(probabilities.values())

        if probability == 0:
            return LogTruncation.impossible()

        result = self.__class__(variable=self.variable, probabilities=probabilities)
        result.normalize()
        return LogTruncation(distribution=result, log_probability=np.log(probability))

    def __repr__(self):
        return f"P({self.variable.name})"

    def _log_probability_of_key(self, *, key: int) -> float:
        """
        :param key: A key of the probabilities.
        :return: The log of its probability.
        """
        probability = self.probabilities.get(key, 0.0)
        return float(np.log(probability)) if probability > 0 else -np.inf

    def sample(self, *, number_of_samples: int) -> npt.NDArray:
        sample_space = np.array(list(self.probabilities.keys()))
        sample_probabilities = np.array(
            [value for value in self.probabilities.values()]
        )
        return np.random.choice(
            sample_space,
            size=(number_of_samples, 1),
            replace=True,
            p=sample_probabilities,
        )


@dataclass(eq=False, kw_only=True)
class SymbolicDistribution(DiscreteDistribution):
    """
    Class for symbolic (categorical) distributions.
    """

    variable: Symbolic = field(kw_only=True)

    @classmethod
    def from_probabilities_of_elements(
        cls, *, variable: Symbolic, probabilities: dict[Hashable, float]
    ) -> Self:
        """
        :param variable: The variable of the distribution.
        :param probabilities: The probability of every element of the domain, by
            element; an element left out has probability zero.
        :return: The distribution with those probabilities.
        """
        element_indices = variable.domain.element_indices
        return cls(
            variable=variable,
            probabilities=MissingDict(
                float,
                {
                    element_indices[element]: probability
                    for element, probability in probabilities.items()
                },
            ),
        )

    @classmethod
    def uniform_over_values(cls, *, variable: Symbolic, values: Set) -> Self:
        """
        :param variable: The variable of the distribution.
        :param values: The values the variable may take; those outside its domain
            cannot occur.
        :return: The distribution that gives each of the values the same probability.
        """
        set_elements = variable.make_value(value=values).simple_sets
        return cls(
            variable=variable,
            probabilities=MissingDict(
                float,
                {
                    set_element.element_index: 1 / len(set_elements)
                    for set_element in set_elements
                },
            ),
        )

    def univariate_log_mode(self) -> UnivariateLogMode:
        max_likelihood = max(self.probabilities.values())
        all_elements = self.variable.domain.all_elements
        mode = self.variable.make_value(
            value={
                all_elements[key]
                for key, value in self.probabilities.items()
                if value == max_likelihood
            }
        )
        return UnivariateLogMode(assignment=mode, log_likelihood=np.log(max_likelihood))

    def log_conditional_of_composite_set(
        self, *, event: AbstractCompositeSet, singleton_allowed: bool = False
    ) -> LogTruncation[Self]:
        """
        Like :meth:`DiscreteDistribution.log_conditional_of_composite_set`, reading the
        event as a set of domain elements.
        """
        new_probabilities = MissingDict(float)
        for set_element in self.variable.make_value(value=event).simple_sets:
            key = set_element.element_index
            if self.probabilities[key] > 0:
                new_probabilities[key] = self.probabilities[key]

        return self._log_truncated_to(probabilities=new_probabilities)

    def log_likelihood_of_value(self, *, value: Any) -> float:
        """
        See :meth:`UnivariateDistribution.log_likelihood_of_value`; reads the
        probability of the value without conditioning.
        """
        element_indices = self.variable.domain.element_indices
        if not isinstance(value, Hashable) or value not in element_indices:
            return super().log_likelihood_of_value(value=value)
        return self._log_probability_of_key(key=element_indices[value])

    def probabilities_for_plotting(self) -> dict[int | str, float]:
        return {
            str(element): self.probabilities[element.element_index]
            for element in self.variable.domain.simple_sets
        }

    @property
    def univariate_support(self) -> Set:
        all_elements = self.variable.domain.all_elements
        return self.variable.make_value(
            value=[
                all_elements[key]
                for key, value in self.probabilities.items()
                if value > 0
            ]
        )

    def probability_of_simple_event(self, *, event: SimpleEvent) -> float:
        return sum(
            self.probabilities[set_element.element_index]
            for set_element in self.variable.make_value(
                value=event[self.variable]
            ).simple_sets
        )

    @property
    def representation(self):
        return f"Nominal({self.variable.name})"


@dataclass(kw_only=True)
class IntegerDistribution(ContinuousDistribution, DiscreteDistribution):
    """
    Abstract base class for integer distributions.

    Integer distributions also implement the methods of continuous distributions.
    """

    variable: Integer = field(kw_only=True)

    def log_likelihood_of_value(self, *, value: Any) -> float:
        """
        See :meth:`UnivariateDistribution.log_likelihood_of_value`; reads the
        probability of the value without conditioning.
        """
        return self._log_probability_of_key(key=int(value))

    def log_conditional_of_composite_set(
        self, *, event: AbstractCompositeSet, singleton_allowed: bool = False
    ) -> LogTruncation[DiscreteDistribution]:
        """
        Unlike :meth:`ContinuousDistribution.log_conditional_of_composite_set`, keeps a
        probability per integer, as
        :meth:`DiscreteDistribution.log_conditional_of_composite_set` does.
        """
        return DiscreteDistribution.log_conditional_of_composite_set(
            self, event=event, singleton_allowed=singleton_allowed
        )

    def univariate_log_mode(self) -> UnivariateLogMode:
        max_likelihood = max(self.probabilities.values())
        mode = Interval()
        for key, value in self.probabilities.items():
            if value == max_likelihood:
                mode |= singleton(key)
        return UnivariateLogMode(assignment=mode, log_likelihood=np.log(max_likelihood))

    def probabilities_for_plotting(self) -> dict[int | str, float]:
        return {x: p_x for x, p_x in self.probabilities.items() if p_x > 0}

    def log_conditional_from_simple_interval_if_not_singleton(
        self, *, interval: SimpleInterval
    ) -> LogTruncation[ContinuousDistribution]:
        raise UndefinedOperationError(model=self)

    @property
    def univariate_support(self) -> Interval:
        result = Interval()
        for key, value in self.probabilities.items():
            if value > 0:
                result |= singleton(key)
        return result

    def cumulative_distribution_function(self, *, events: npt.NDArray) -> npt.NDArray:
        """
        See :meth:`ContinuousDistribution.cumulative_distribution_function`.

        :param events: The events, one per row.
        :return: The probability of a value up to that of every event.
        """
        result = np.zeros((len(events),))
        maximum_value = max(events)
        for value, p in self.probabilities.items():
            if value > maximum_value:
                break
            else:
                result[events[:, 0] >= value] += p

        return result

    def probability_of_simple_event(self, *, event: SimpleEvent) -> float:
        """
        :param event: The event.
        :return: The summed probability of the integers the event contains.
        """
        interval: Interval = event[self.variable]
        result = 0

        for x, p_x in self.probabilities.items():
            if x in interval:
                result += p_x

        return result

    @property
    def representation(self):
        return f"Ordinal({self.variable.name})"

    def moment(self, *, order: OrderType, center: CenterType) -> MomentType:
        """
        See :meth:`ProbabilisticModel.moment`.

        :param order: The order of the moment of the variable.
        :param center: The center of the moment of the variable.
        :return: The moment of the variable.
        """
        order = order[self.variable]
        center = center[self.variable]
        result = sum(
            [p_x * (x - center) ** order for x, p_x in self.probabilities.items()]
        )
        return VariableMap({self.variable: result})

    def plot(self, **kwargs) -> list[go.Bar]:
        """
        See :meth:`DiscreteDistribution.plot`.

        The expectation is drawn too.
        """
        height = (
            max(self.probabilities.values()) * SCALING_FACTOR_FOR_EXPECTATION_IN_PLOT
        )
        return super().plot() + [self.univariate_expectation_trace(height=height)]

    def apply_translation(self, *, translation: dict[Variable, int]) -> None:
        """
        Moves every value that has a probability by the translation of the variable.
        """
        new_probabilities = MissingDict(float)
        for key, value in self.probabilities.items():
            new_probabilities[key + translation[self.variable]] = value
        self.probabilities = new_probabilities

    def apply_scaling(self, *, scaling: dict[Variable, int]) -> None:
        """
        Multiplies every value that has a probability by the scaling of the variable.
        """
        new_probabilities = MissingDict(float)
        for key, value in self.probabilities.items():
            new_probabilities[key * scaling[self.variable]] = value
        self.probabilities = new_probabilities


@dataclass(kw_only=True)
class DiracDeltaDistribution(ContinuousDistribution):
    """
    Class for Dirac delta distributions.

    The Dirac measure is used whenever evidence is given as a singleton instance.

    https://en.wikipedia.org/wiki/Dirac_delta_function
    """

    variable: Continuous = field(kw_only=True)

    location: float
    """
    The location of the Dirac delta distribution.
    """

    density_cap: float = field(default=np.inf)
    """
    The density cap of the Dirac delta distribution.

    This value will be used to replace infinity in likelihood.
    """

    tolerance: float = field(default=1e-6, compare=False)
    """
    The tolerance of deviations of the `location` of the Dirac delta distribution.

    This is used during calculations to take precision problems into account.
    """

    def log_likelihood(self, *, events: npt.NDArray) -> npt.NDArray:
        result = np.full(len(events), -np.inf)
        # Check if the event is within the tolerance of the location
        within_tolerance = np.abs(events[:, 0] - self.location) < self.tolerance
        # If it is, set the log likelihood to the log of the density cap
        result[within_tolerance] = np.log(self.density_cap)
        return result

    def cumulative_distribution_function(self, *, events: npt.NDArray) -> npt.NDArray:
        """
        See :meth:`ContinuousDistribution.cumulative_distribution_function`.

        :param events: The events, one per row.
        :return: One for every event at or above the location within the tolerance, else
            zero.
        """
        result = np.zeros((len(events),))
        result[events[:, 0] >= self.location - self.tolerance] = 1.0
        return result

    @property
    def abbreviated_symbol(self) -> str:
        return "δ"

    @property
    def univariate_support(self) -> Interval:
        return singleton(self.location)

    def log_conditional_from_simple_interval_if_not_singleton(
        self, *, interval: SimpleInterval
    ) -> LogTruncation[Self]:
        if self._reaches(interval=interval.as_composite_set()):
            return LogTruncation(distribution=self, log_probability=0.0)
        else:
            return LogTruncation.impossible()

    def probability_of_simple_event(self, *, event: SimpleEvent) -> float:
        """
        :param event: The event.
        :return: One if the event reaches the location within the tolerance, else zero.
        """
        return 1.0 if self._reaches(interval=event[self.variable]) else 0.0

    def _reaches(self, *, interval: Interval) -> bool:
        """
        :param interval: An assignment of the variable of this distribution.
        :return: Whether the assignment reaches this distribution's mass, up to
            :attr:`tolerance`.
        """
        window = closed(self.location - self.tolerance, self.location + self.tolerance)
        return not (window & interval).is_empty()

    def univariate_log_mode(self) -> UnivariateLogMode:
        return UnivariateLogMode(
            assignment=self.univariate_support, log_likelihood=np.log(self.density_cap)
        )

    def sample(self, *, number_of_samples: int) -> npt.NDArray:
        return np.full((number_of_samples, 1), self.location)

    def moment(self, *, order: OrderType, center: CenterType) -> MomentType:
        """
        See :meth:`ProbabilisticModel.moment`.

        :param order: The order of the moment of the variable.
        :param center: The center of the moment of the variable.
        :return: The moment of the variable.
        """
        order = order[self.variable]
        center = center[self.variable]

        if order == 0:
            moment = 1.0
        elif order == 1:
            moment = self.location - center
        else:
            moment = 0.0

        return VariableMap({self.variable: moment})

    @property
    def representation(self):
        return f"δ({self.location}, {self.density_cap})"

    def __repr__(self):
        return f"δ({self.variable.name})"

    def plot(self, **kwargs) -> list:
        lower_border = self.location - 1
        upper_border = self.location + 1
        pdf_trace = go.Scatter(
            x=[lower_border, self.location, self.location, self.location, upper_border],
            y=[0, 0, self.density_cap, 0, 0],
            mode="lines",
            name="PDF",
        )
        cdf_trace = go.Scatter(
            x=[lower_border, self.location, self.location, upper_border],
            y=[0, 0, 1, 1],
            mode="lines",
            name="CDF",
        )
        expectation_trace = go.Scatter(
            x=[self.location, self.location],
            y=[0, self.density_cap * SCALING_FACTOR_FOR_EXPECTATION_IN_PLOT],
            mode="lines+markers",
            name="Expectation",
        )
        mode_trace = go.Scatter(
            x=[self.location, self.location],
            y=[0, self.density_cap * SCALING_FACTOR_FOR_EXPECTATION_IN_PLOT],
            mode="lines+markers",
            name="Mode",
        )
        return [pdf_trace, cdf_trace, expectation_trace, mode_trace]

    def apply_translation(self, *, translation: VariableMap[Variable, float]) -> None:
        """
        Moves the :attr:`location` by the translation of the variable.
        """
        self.location += translation[self.variable]

    def apply_scaling(self, *, scaling: VariableMap[Variable, float]) -> None:
        """
        Multiplies the :attr:`location` by the scaling of the variable.
        """
        self.location *= scaling[self.variable]
