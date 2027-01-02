"""
The uniform distribution over an interval.
"""

from __future__ import annotations

from krrood.probabilistic_models.distributions.distributions import *
from krrood.probabilistic_models.query_results import LogTruncation, UnivariateLogMode
from krrood.probabilistic_models.constants import (
    PADDING_FACTOR_FOR_X_AXIS_IN_PLOT,
    EXPECTATION_TRACE_NAME,
    MODE_TRACE_NAME,
    MODE_TRACE_COLOR,
    PDF_TRACE_NAME,
    CDF_TRACE_NAME,
    CDF_TRACE_COLOR,
    PDF_TRACE_COLOR,
)


@dataclass(eq=False, kw_only=True)
class UniformDistribution(ContinuousDistributionWithConstrainedSupport):
    """
    Class for uniform distributions over the half-open interval [lower, upper).
    """

    def log_conditional_from_simple_interval_if_not_singleton(
        self, *, interval: SimpleInterval
    ) -> LogTruncation[Self]:
        # construct new interval
        new_interval = self.interval.intersection_with(other=interval)

        if new_interval.is_empty():
            return LogTruncation.impossible()

        # the probability of the interval, computed directly from the CDF to avoid
        # constructing a SimpleEvent (the dominant cost when truncating many leaves,
        # e.g. during truncation over a composite event)
        cdf_values = self.cumulative_distribution_function(
            events=simple_interval_as_array(interval).reshape(-1, 1)
        )
        probability = cdf_values[1] - cdf_values[0]
        if probability <= 0.0:
            return LogTruncation.impossible()

        return LogTruncation(
            distribution=self.__class__(variable=self.variable, interval=new_interval),
            log_probability=np.log(probability),
        )

    def log_likelihood_without_bounds_check(self, *, x: npt.NDArray) -> npt.NDArray:
        return np.full((len(x),), self.log_probability_density_function_value())

    def cumulative_distribution_function(self, *, events: npt.NDArray) -> npt.NDArray:
        """
        See :meth:`ContinuousDistribution.cumulative_distribution_function`.

        :param events: The events, one per row.
        :return: The cumulative probability of every event.
        """
        result = (events - self.lower) / (self.upper - self.lower)
        result = np.minimum(1, np.maximum(0, result))
        return result[:, 0]

    def univariate_log_mode(self) -> UnivariateLogMode:
        return UnivariateLogMode(
            assignment=self.interval.as_composite_set(),
            log_likelihood=self.log_probability_density_function_value(),
        )

    def sample(self, *, number_of_samples: int) -> npt.NDArray:
        return np.random.uniform(self.lower, self.upper, (number_of_samples, 1))

    def probability_density_function_value(self) -> float:
        """
        Calculate the density of the uniform distribution.
        """
        return np.exp(self.log_probability_density_function_value())

    def log_probability_density_function_value(self) -> float:
        """
        Calculate the log-density of the uniform distribution.
        """
        return -np.log(self.upper - self.lower)

    def moment(self, *, order: OrderType, center: CenterType) -> MomentType:
        """
        See :meth:`ProbabilisticModel.moment`.

        :param order: The order of the moment of the variable.
        :param center: The center of the moment of the variable.
        :return: The moment of the variable.
        """
        order = order[self.variable]
        center = center[self.variable]

        def evaluate_integral_at(x) -> float:
            r"""
            Helper method to calculate

            .. math::

               \int_{-\infty}^{\infty} (x - center)^{order} pdf(x) dx = \frac{p(x-center)^(1+order)}{1+order}

            """
            return (
                self.probability_density_function_value() * (x - center) ** (order + 1)
            ) / (order + 1)

        result = evaluate_integral_at(self.upper) - evaluate_integral_at(self.lower)

        return VariableMap({self.variable: result})

    @property
    def representation(self):
        return f"U({self.variable.name} | {self.interval})"

    @property
    def abbreviated_symbol(self) -> str:
        return "U"

    def __repr__(self):
        return f"U({self.variable.name})"

    def x_axis_points_for_plotly(self) -> List[Union[None, float]]:
        interval_size = self.upper - self.lower
        x = [
            self.lower - interval_size * PADDING_FACTOR_FOR_X_AXIS_IN_PLOT,
            self.lower,
            None,
            self.lower,
            self.upper,
            None,
            self.upper,
            self.upper + interval_size * PADDING_FACTOR_FOR_X_AXIS_IN_PLOT,
        ]
        return x

    def probability_density_function_trace(self) -> go.Scatter:
        """
        Create a Plotly trace for the probability density function (PDF) of the uniform
        distribution.
        """
        probability_density_values = [
            0,
            0,
            None,
            self.probability_density_function_value(),
            self.probability_density_function_value(),
            None,
            0,
            0,
        ]
        probability_density_trace = go.Scatter(
            x=self.x_axis_points_for_plotly(),
            y=probability_density_values,
            mode="lines",
            name=PDF_TRACE_NAME,
            line=dict(color=PDF_TRACE_COLOR),
        )
        return probability_density_trace

    def cumulative_density_function_trace(self) -> go.Scatter:
        """
        Create a Plotly trace for the cumulative distribution function (CDF) of the
        uniform distribution.
        """
        x = self.x_axis_points_for_plotly()
        cumulative_density_values = [
            (
                value
                if value is None
                else self.cumulative_distribution_function(events=np.array([[value]]))[
                    0
                ]
            )
            for value in x
        ]
        cumulative_density_trace = go.Scatter(
            x=x,
            y=cumulative_density_values,
            mode="lines",
            name=CDF_TRACE_NAME,
            line=dict(color=CDF_TRACE_COLOR),
        )
        return cumulative_density_trace

    def plot(self, **kwargs) -> List:
        """
        See :meth:`ProbabilisticModel.plot`.

        Density, cumulative distribution, mode and expectation are drawn.
        """
        probability_density_trace = self.probability_density_function_trace()
        cumulative_density_trace = self.cumulative_density_function_trace()

        height = (
            self.probability_density_function_value()
            * SCALING_FACTOR_FOR_EXPECTATION_IN_PLOT
        )

        mode_trace = self.univariate_mode_traces(mode=self.mode().event, height=height)

        expectation_trace = self.univariate_expectation_trace(height=height)
        return [
            probability_density_trace,
            cumulative_density_trace,
            expectation_trace,
        ] + mode_trace

    def __hash__(self):
        return hash((self.variable.name, hash(self.interval)))
