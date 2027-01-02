"""
Gaussian and truncated Gaussian distributions over one continuous variable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from numpy import nextafter
from scipy.stats import norm, truncnorm
from typing_extensions import Any, Self, TYPE_CHECKING

from krrood.probabilistic_models.distributions.distributions import (
    ContinuousDistribution,
    ContinuousDistributionWithConstrainedSupport,
    DiracDeltaDistribution,
)
from krrood.probabilistic_models.probabilistic_model import (
    OrderType,
    CenterType,
    MomentType,
)
from krrood.probabilistic_models.query_results import LogTruncation, UnivariateLogMode
from krrood.probabilistic_models.utils import simple_interval_as_array
from krrood.random_events.interval import (
    Interval,
    reals,
    singleton,
    SimpleInterval,
    Bound,
)
from krrood.random_events.product_algebra import VariableMap
from krrood.random_events.variable import Variable

if TYPE_CHECKING:
    from scipy.stats.distributions import rv_frozen


@dataclass(kw_only=True)
class GaussianDistribution(ContinuousDistribution):
    """
    Class for Gaussian distributions.
    """

    location: float
    """
    The mean of the Gaussian distribution.
    """

    scale: float
    """
    The standard deviation of the Gaussian distribution.
    """

    @property
    def univariate_support(self) -> Interval:
        return reals()

    def log_likelihood(self, *, events: npt.NDArray) -> npt.NDArray:
        return norm.logpdf(events[:, 0], loc=self.location, scale=self.scale)

    def cumulative_distribution_function(self, *, events: npt.NDArray) -> npt.NDArray:
        """
        See :meth:`ContinuousDistribution.cumulative_distribution_function`.

        :param events: The events, one per row.
        :return: The cumulative probability of every event.
        """
        return norm.cdf(events[:, 0], loc=self.location, scale=self.scale)

    def univariate_log_mode(self) -> UnivariateLogMode:
        return UnivariateLogMode(
            assignment=singleton(self.location),
            log_likelihood=self.log_likelihood(events=np.array([[self.location]]))[0],
        )

    def sample(self, *, number_of_samples: int) -> npt.NDArray:
        return norm.rvs(
            loc=self.location, scale=self.scale, size=(number_of_samples, 1)
        )

    def probability_point(self, *, value: float) -> float:
        """
        :param value: A probability.
        :return: The point below which the distribution has that probability.
        """
        return norm.ppf(value, loc=self.location, scale=self.scale)

    def raw_moment(self, *, order: int) -> float:
        r"""
        Helper method to calculate the raw moment of a Gaussian distribution.

        The raw moment is given by:

        .. math::

            E(X^n) = \sum_{j=0}^{\lfloor \frac{n}{2}\rfloor}\binom{n}{2j}\dfrac{\mu^{n-2j}\sigma^{2j}(2j)!}{j!2^j}.


        """
        raw_moment = 0  # Initialize the raw moment
        for j in range(math.floor(order / 2) + 1):
            mu_term = self.location ** (order - 2 * j)
            sigma_term = self.scale ** (2 * j)

            raw_moment += (
                math.comb(order, 2 * j)
                * mu_term
                * sigma_term
                * math.factorial(2 * j)
                / (math.factorial(j) * (2**j))
            )

        return raw_moment

    def moment(self, *, order: OrderType, center: CenterType) -> MomentType:
        r"""
        Calculate the moment of the distribution using Alessandro's (made up) Equation:

        .. math::

            E(X-center)^i = \sum_{i=0}^{order} \binom{order}{i} E[X^i] * (- center)^{(order-i)}
        """
        order = order[self.variable]
        center = center[self.variable]

        # get the raw moments from 0 to i
        raw_moments = [self.raw_moment(order=i) for i in range(order + 1)]

        moment = 0

        # Compute the desired moment:
        for order_ in range(order + 1):
            moment += (
                math.comb(order, order_)
                * raw_moments[order_]
                * (-center) ** (order - order_)
            )

        return VariableMap({self.variable: moment})

    def log_conditional_from_simple_interval_if_not_singleton(
        self, *, interval: SimpleInterval
    ) -> LogTruncation[ContinuousDistribution]:
        cdf_values = self.cumulative_distribution_function(
            events=simple_interval_as_array(interval).reshape(-1, 1)
        )
        probability: float = cdf_values[1] - cdf_values[0]
        if probability <= 0.0:
            return LogTruncation.impossible()

        if interval.as_composite_set() == reals():
            return LogTruncation(
                distribution=GaussianDistribution(
                    variable=self.variable, location=self.location, scale=self.scale
                ),
                log_probability=np.log(probability),
            )

        return LogTruncation(
            distribution=TruncatedGaussianDistribution(
                variable=self.variable,
                interval=interval,
                location=self.location,
                scale=self.scale,
            ),
            log_probability=np.log(probability),
        )

    @property
    def representation(self):
        return f"N({self.variable.name} | {self.location}, {self.scale})"

    def __repr__(self):
        return f"N({self.variable.name})"

    @property
    def abbreviated_symbol(self) -> str:
        return "N"

    def apply_translation(self, *, translation: VariableMap[Variable, float]) -> None:
        """
        Moves the :attr:`location` by the translation of the variable.
        """
        self.location += translation[self.variable]

    def apply_scaling(self, *, scaling: VariableMap[Variable, float]) -> None:
        """
        Multiplies the :attr:`location` and the :attr:`scale` by the scaling of the
        variable.
        """
        self.location *= scaling[self.variable]
        self.scale *= scaling[self.variable]


@dataclass(kw_only=True)
class TruncatedGaussianDistribution(
    ContinuousDistributionWithConstrainedSupport, GaussianDistribution
):
    """
    Class for Truncated Gaussian distributions.

    The computations are delegated to :data:`scipy.stats.truncnorm`.
    """

    @property
    def standardized_bounds(self) -> tuple[float, float]:
        """
        :return: The bounds of the interval in standard deviations from the location,
            as :data:`scipy.stats.truncnorm` expects them.
        """
        return (
            (self.lower - self.location) / self.scale,
            (self.upper - self.location) / self.scale,
        )

    @property
    def truncated_normal(self) -> rv_frozen:
        """
        :return: This distribution as a frozen :data:`scipy.stats.truncnorm` distribution.
        """
        lower, upper = self.standardized_bounds
        return truncnorm(lower, upper, loc=self.location, scale=self.scale)

    def log_likelihood_without_bounds_check(self, *, x: npt.NDArray) -> npt.NDArray:
        return self.truncated_normal.logpdf(x[:, 0])

    def cumulative_distribution_function(self, *, events: npt.NDArray) -> npt.NDArray:
        """
        See :meth:`GaussianDistribution.cumulative_distribution_function`, here within
        the truncation interval.

        :param events: The events, one per row.
        :return: The cumulative probability of every event.
        """
        return self.truncated_normal.cdf(events[:, 0])

    def univariate_log_mode(self) -> UnivariateLogMode:
        """
        :return: The point of the interval closest to the location, with its log-likelihood.
        """
        if self.interval.contains(item=self.location):
            value = self.location
        elif self.location < self.lower:
            value = self.lower
            if self.interval.left == Bound.OPEN:
                value = nextafter(value, np.inf)
        else:
            value = self.upper
            if self.interval.right == Bound.OPEN:
                value = nextafter(value, -np.inf)
        return UnivariateLogMode(
            assignment=singleton(value),
            log_likelihood=self.log_likelihood_without_bounds_check(
                x=np.array([[value]])
            )[0],
        )

    def sample(self, *, number_of_samples: int) -> npt.NDArray:
        """
        :param number_of_samples: The number of samples.
        :return: Samples within the truncation interval, one per row.
        """
        return self.truncated_normal.rvs(size=(number_of_samples, 1))

    def moment(self, *, order: OrderType, center: CenterType) -> MomentType:
        """
        Calculate the moment about the center as the raw moment of the distribution
        shifted by the center. This avoids expanding it into raw moments of the
        unshifted distribution, whose differences cancel far in the tails.

        :param order: The order of the moment for the variable of this distribution.
        :param center: The center of the moment for the variable of this distribution.
        :return: The moment for the variable of this distribution.
        """
        lower, upper = self.standardized_bounds
        moment = truncnorm.moment(
            order[self.variable],
            lower,
            upper,
            loc=self.location - center[self.variable],
            scale=self.scale,
        )
        return VariableMap({self.variable: moment})

    def log_conditional_from_simple_interval_if_not_singleton(
        self, *, interval: SimpleInterval
    ) -> LogTruncation[ContinuousDistribution]:
        """
        Truncate this distribution to the intersection of its interval and the given
        one.

        :param interval: The simple interval, which is not a singleton.
        :return: The truncated distribution and the log-probability of the interval.
        """
        intersection = self.interval.intersection_with(other=interval)
        if intersection.is_empty():
            return LogTruncation.impossible()

        return super().log_conditional_from_simple_interval_if_not_singleton(
            interval=intersection
        )

    def __eq__(self, other):
        return super().__eq__(other) and self.interval == other.interval

    @property
    def representation(self):
        return (
            f"N({self.variable.name} | {self.location}, {self.scale}, {self.interval})"
        )

    def apply_translation(self, *, translation: VariableMap[Variable, float]) -> None:
        """
        Moves the :attr:`interval` and the :attr:`location` by the translation of the
        variable.
        """
        super().apply_translation(translation=translation)
        GaussianDistribution.apply_translation(self, translation=translation)

    def apply_scaling(self, *, scaling: VariableMap[Variable, float]) -> None:
        """
        Multiplies the :attr:`interval`, the :attr:`location` and the :attr:`scale` by
        the scaling of the variable.
        """
        super().apply_scaling(scaling=scaling)
        GaussianDistribution.apply_scaling(self, scaling=scaling)
