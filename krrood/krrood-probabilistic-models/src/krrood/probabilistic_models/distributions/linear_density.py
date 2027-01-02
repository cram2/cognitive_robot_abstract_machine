"""
The distribution over an interval whose density is a straight line, the piece of a
piecewise linear density.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import plotly.graph_objects as go
from krrood.patterns.interface import Interface
from krrood.random_events.interval import SimpleInterval, singleton
from krrood.random_events.product_algebra import VariableMap
from typing_extensions import TYPE_CHECKING, Any, Self

from krrood.probabilistic_models.constants import PDF_TRACE_COLOR, PDF_TRACE_NAME
from krrood.probabilistic_models.distributions.distributions import (
    ContinuousDistributionWithConstrainedSupport,
)
from krrood.probabilistic_models.distributions.exceptions import NegativeDensityError
from krrood.probabilistic_models.probabilistic_model import (
    CenterType,
    MomentType,
    OrderType,
)
from krrood.probabilistic_models.query_results import LogTruncation, UnivariateLogMode
from krrood.probabilistic_models.utils import simple_interval_as_array

if TYPE_CHECKING:
    from krrood.random_events.variable import Variable

# %% linear density


class LineOnInterval(Interface):
    """
    Interface of a line on an interval, or of several at once, each an entry of the
    attributes: :math:`h + b (x - r)` with :math:`r` the :attr:`anchor`, :math:`h` the
    :attr:`height` and :math:`b` the :attr:`slope`.
    """

    lower: npt.NDArray | float
    """
    The lower bound of the interval.
    """

    upper: npt.NDArray | float
    """
    The upper bound of the interval.
    """

    anchor: npt.NDArray | float
    """
    The value the line is given at.
    """

    height: npt.NDArray | float
    """
    The line at the anchor.
    """

    slope: npt.NDArray | float
    """
    The change of the line per unit.
    """

    @property
    def normalizing_constant(self) -> npt.NDArray | float:
        """
        :return: The integral of the line over the interval.
        """
        return self.mass_from_lower(values=self.upper)

    def mass_from_lower(self, *, values: npt.NDArray | float) -> npt.NDArray | float:
        """
        :param values: Values within the interval, a row per sample for several lines.
        :return: The integral of the line from the lower bound to every value.
        """
        return (
            self.height * (values - self.lower)
            + self.slope
            * ((values - self.anchor) ** 2 - (self.lower - self.anchor) ** 2)
            / 2
        )

    def antiderivative_of_moment_at(
        self, *, bound: npt.NDArray | float, order: int, center: float
    ) -> npt.NDArray | float:
        """
        :param bound: A bound of the interval.
        :param order: The order of the moment.
        :param center: The center of the moment.
        :return: The antiderivative of ``line * (value - center) ** order`` at the
            bound, which splits the line into its height at the center and its slope.
        """
        shifted = bound - center
        return (self.height + self.slope * (center - self.anchor)) * shifted ** (
            order + 1
        ) / (order + 1) + self.slope * shifted ** (order + 2) / (order + 2)


@dataclass(eq=False, kw_only=True)
class LinearDensityDistribution(
    LineOnInterval, ContinuousDistributionWithConstrainedSupport
):
    """
    The distribution whose density on its interval is proportional to
    :math:`h + b (x - r)`, with :math:`r` the :attr:`anchor`, :math:`h` the
    :attr:`height` and :math:`b` the :attr:`slope`, and zero elsewhere.

    The line is not normalized: truncated to a smaller interval, the distribution
    keeps its line and only narrows its interval.
    """

    anchor: float
    """
    The value of the variable the line is given at, near the interval so that the
    computations on the line do not cancel.
    """

    height: float
    """
    The value of the unnormalized density at the anchor.
    """

    slope: float
    """
    The change of the unnormalized density per unit of the variable.
    """

    def __post_init__(self) -> None:
        """
        :raises NegativeDensityError: If the line is negative at a bound of the
            interval, beyond a rounding error, or zero on all of it.
        """
        at_bounds = self.unnormalized_density(values=np.array([self.lower, self.upper]))
        rounding_error = 1e-9 * np.abs(at_bounds).max()
        if np.any(at_bounds < -rounding_error) or self.normalizing_constant <= 0:
            raise NegativeDensityError(
                anchor=self.anchor,
                height=self.height,
                slope=self.slope,
                interval=self.interval,
            )

    def unnormalized_density(self, *, values: npt.NDArray) -> npt.NDArray:
        """
        :param values: Values of the variable.
        :return: The value of the line at every value.
        """
        return self.height + self.slope * (values - self.anchor)

    def log_likelihood_without_bounds_check(self, *, x: npt.NDArray) -> npt.NDArray:
        with np.errstate(divide="ignore"):
            return np.log(
                np.maximum(self.unnormalized_density(values=x[:, 0]), 0.0)
                / self.normalizing_constant
            )

    def cumulative_distribution_function(self, *, events: npt.NDArray) -> npt.NDArray:
        """
        See :meth:`ContinuousDistribution.cumulative_distribution_function`.

        :param events: The events, one per row.
        :return: The cumulative probability of every event.
        """
        values = np.clip(events[:, 0], self.lower, self.upper)
        return np.clip(
            self.mass_from_lower(values=values) / self.normalizing_constant, 0.0, 1.0
        )

    def log_conditional_from_simple_interval_if_not_singleton(
        self, *, interval: SimpleInterval
    ) -> LogTruncation[Self]:
        intersection = self.interval.intersection_with(other=interval)
        if intersection.is_empty():
            return LogTruncation.impossible()
        cumulative = self.cumulative_distribution_function(
            events=simple_interval_as_array(intersection).reshape(-1, 1)
        )
        probability = cumulative[1] - cumulative[0]
        if probability <= 0.0:
            return LogTruncation.impossible()
        return LogTruncation(
            distribution=self.__class__(
                variable=self.variable,
                interval=intersection,
                anchor=self.anchor,
                height=self.height,
                slope=self.slope,
            ),
            log_probability=np.log(probability),
        )

    def univariate_log_mode(self) -> UnivariateLogMode:
        """
        The mode is the interval if the line is flat, else the bound where the line is
        highest.

        .. note::
            If that bound is open, it is the supremum of the density rather than a value
            the distribution holds, as for the pieces of a piecewise linear density.
        """
        lower_density, upper_density = self.unnormalized_density(
            values=np.array([self.lower, self.upper])
        )
        log_likelihood = float(
            np.log(max(lower_density, upper_density) / self.normalizing_constant)
        )
        if self.slope == 0:
            assignment = self.interval.as_composite_set()
        else:
            assignment = singleton(self.upper if self.slope > 0 else self.lower)
        return UnivariateLogMode(assignment=assignment, log_likelihood=log_likelihood)

    def sample(self, *, number_of_samples: int) -> npt.NDArray:
        """
        Draws by inverting the cumulative distribution function, a quadratic in the
        value.
        """
        probabilities = np.random.uniform(0.0, 1.0, number_of_samples)
        density_at_lower = self.height + self.slope * (self.lower - self.anchor)
        mass = probabilities * self.normalizing_constant
        root = np.sqrt(np.maximum(density_at_lower**2 + 2 * self.slope * mass, 0.0))
        with np.errstate(divide="ignore", invalid="ignore"):
            offset = np.where(mass > 0, 2 * mass / (density_at_lower + root), 0.0)
        return (self.lower + offset).reshape(-1, 1)

    def moment(self, *, order: OrderType, center: CenterType) -> MomentType:
        """
        See :meth:`ProbabilisticModel.moment`.

        :param order: The order of the moment of the variable.
        :param center: The center of the moment of the variable.
        :return: The moment of the variable.
        """
        own_order = order[self.variable]
        own_center = center[self.variable]
        result = (
            self.antiderivative_of_moment_at(
                bound=self.upper, order=own_order, center=own_center
            )
            - self.antiderivative_of_moment_at(
                bound=self.lower, order=own_order, center=own_center
            )
        ) / self.normalizing_constant
        return VariableMap({self.variable: result})

    def apply_translation(self, *, translation: dict[Variable, float]) -> None:
        """
        Moves the :attr:`interval` and the line by the translation of the variable.
        """
        super().apply_translation(translation=translation)
        self.anchor = self.anchor + translation[self.variable]

    def apply_scaling(self, *, scaling: dict[Variable, float]) -> None:
        """
        Stretches the :attr:`interval` and the line by the scaling of the variable.
        """
        super().apply_scaling(scaling=scaling)
        self.anchor = self.anchor * scaling[self.variable]
        self.slope = self.slope / scaling[self.variable]

    @property
    def representation(self) -> str:
        """
        :return: The variable, the line and the interval.
        """
        return (
            f"Linear({self.variable.name} | {self.height} + {self.slope} "
            f"({self.variable.name} - {self.anchor}), "
            f"{self.interval})"
        )

    @property
    def abbreviated_symbol(self) -> str:
        """
        :return: The letter of linear densities.
        """
        return "L"

    def __repr__(self) -> str:
        """
        :return: The kind of distribution and its variable.
        """
        return f"Linear({self.variable.name})"

    def __eq__(self, other: object) -> bool:
        """
        :return: Whether the other is a linear density with the same variable, interval
            and line.
        """
        return (
            isinstance(other, LinearDensityDistribution)
            and self.variable == other.variable
            and self.interval == other.interval
            and self.anchor == other.anchor
            and self.height == other.height
            and self.slope == other.slope
        )

    def __hash__(self) -> int:
        """
        :return: The hash of what :meth:`__eq__` compares.
        """
        return hash(
            (self.variable.name, self.interval, self.anchor, self.height, self.slope)
        )

    def plot(self, **kwargs: Any) -> list[go.Scatter]:
        """
        See :meth:`ProbabilisticModel.plot`; draws the density over the interval.
        """
        values = np.array([self.lower, self.upper])
        return [
            go.Scatter(
                x=values,
                y=self.unnormalized_density(values=values) / self.normalizing_constant,
                mode="lines",
                name=PDF_TRACE_NAME,
                line=dict(color=PDF_TRACE_COLOR),
            )
        ]
