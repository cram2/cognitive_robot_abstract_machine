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
from krrood.random_events.interval import SimpleInterval, singleton
from krrood.random_events.product_algebra import VariableMap
from typing_extensions import TYPE_CHECKING, Any, Self

from krrood.probabilistic_models.constants import PDF_TRACE_COLOR, PDF_TRACE_NAME
from krrood.probabilistic_models.distributions.distributions import (
    ContinuousDistributionWithConstrainedSupport,
)
from krrood.probabilistic_models.exceptions import NegativeDensityError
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


@dataclass(eq=False, kw_only=True)
class LinearDensityDistribution(ContinuousDistributionWithConstrainedSupport):
    """
    The distribution whose density on its interval is proportional to
    :math:`a + b x`, with :math:`a` the :attr:`intercept` and :math:`b` the
    :attr:`slope`, and zero elsewhere.

    The line is not normalized: truncated to a smaller interval, the distribution
    keeps its line and only narrows its interval.
    """

    intercept: float
    """
    The value of the unnormalized density at zero.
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
                intercept=self.intercept, slope=self.slope, interval=self.interval
            )

    def unnormalized_density(self, *, values: npt.NDArray) -> npt.NDArray:
        """
        :param values: Values of the variable.
        :return: The value of the line at every value.
        """
        return self.intercept + self.slope * values

    @property
    def normalizing_constant(self) -> float:
        """
        :return: The integral of the line over the interval.
        """
        return (
            self.intercept * (self.upper - self.lower)
            + self.slope * (self.upper**2 - self.lower**2) / 2
        )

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
        mass = (
            self.intercept * (values - self.lower)
            + self.slope * (values**2 - self.lower**2) / 2
        )
        return np.clip(mass / self.normalizing_constant, 0.0, 1.0)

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
                intercept=self.intercept,
                slope=self.slope,
            ),
            log_probability=np.log(probability),
        )

    def univariate_log_mode(self) -> UnivariateLogMode:
        """
        The mode is the interval if the line is flat, else the bound where the line is
        highest.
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

    def sample(self, *, amount: int) -> npt.NDArray:
        """
        Draws by inverting the cumulative distribution function, a quadratic in the
        value.
        """
        probabilities = np.random.uniform(0.0, 1.0, amount)
        density_at_lower = self.intercept + self.slope * self.lower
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

        def antiderivative(value: float) -> float:
            # the line around the center is (a + b c) + b (x - c)
            shifted = value - own_center
            return (self.intercept + self.slope * own_center) * shifted ** (
                own_order + 1
            ) / (own_order + 1) + self.slope * shifted ** (own_order + 2) / (
                own_order + 2
            )

        result = (
            antiderivative(self.upper) - antiderivative(self.lower)
        ) / self.normalizing_constant
        return VariableMap({self.variable: result})

    def apply_translation(self, *, translation: dict[Variable, float]) -> None:
        """
        Moves the :attr:`interval` and the line by the translation of the variable.
        """
        super().apply_translation(translation=translation)
        self.intercept = self.intercept - self.slope * translation[self.variable]

    def apply_scaling(self, *, scaling: dict[Variable, float]) -> None:
        """
        Stretches the :attr:`interval` and the line by the scaling of the variable.
        """
        super().apply_scaling(scaling=scaling)
        self.slope = self.slope / scaling[self.variable]

    @property
    def representation(self) -> str:
        return (
            f"Linear({self.variable.name} | {self.intercept} + {self.slope} x, "
            f"{self.interval})"
        )

    @property
    def abbreviated_symbol(self) -> str:
        return "L"

    def __repr__(self) -> str:
        return f"Linear({self.variable.name})"

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, LinearDensityDistribution)
            and self.variable == other.variable
            and self.interval == other.interval
            and self.intercept == other.intercept
            and self.slope == other.slope
        )

    def __hash__(self) -> int:
        return hash((self.variable.name, self.interval, self.intercept, self.slope))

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
