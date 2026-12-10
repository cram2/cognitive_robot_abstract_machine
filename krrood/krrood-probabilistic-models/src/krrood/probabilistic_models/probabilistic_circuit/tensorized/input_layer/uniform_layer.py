"""
Input layers whose nodes are each a uniform distribution over an interval of a
continuous variable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from krrood.random_events.variable import Variable
from sortedcontainers import SortedSet
from typing_extensions import Self

from krrood.probabilistic_models.distributions.uniform import UniformDistribution
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    NodeIndices,
    NodeValues,
    SampleColumn,
    SampleNodeValues,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.continuous_layer_with_density import (
    ContinuousLayerWithConstrainedSupport,
)


@dataclass(eq=False, repr=False, kw_only=True)
class UniformLayer(ContinuousLayerWithConstrainedSupport):
    """
    A layer of uniform distributions over one continuous variable.
    """

    @property
    def number_of_own_parameters(self) -> int:
        return 2 * self.number_of_nodes

    def log_probability_density_function_value(self) -> NodeValues:
        """
        :return: The log-density of every node.
        """
        with np.errstate(divide="ignore"):
            return -self.namespace.log(self.upper - self.lower)

    def log_likelihood_of_nodes_from_column(
        self, *, values: SampleColumn
    ) -> SampleNodeValues:
        return self.namespace.where(
            self.included_condition(values=values),
            self.log_probability_density_function_value(),
            -np.inf,
        )

    def cumulative_distribution_of_nodes_from_column(
        self, *, values: SampleColumn
    ) -> SampleNodeValues:
        result = (self.float_column(values=values) - self.lower) / (
            self.upper - self.lower
        )
        # the clip of array_api_compat costs several times that of numpy
        return self.namespace.minimum(self.namespace.maximum(result, 0.0), 1.0)

    def moment_of_nodes_own(
        self, *, order: int, center: float, variable: Variable
    ) -> NodeValues:
        """
        Like :meth:`UnivariateInputLayer.moment_of_nodes_own`, in closed form from the
        antiderivative of the moment.
        """
        return self.antiderivative_of_moment_at(
            bound=self.upper, order=order, center=center
        ) - self.antiderivative_of_moment_at(
            bound=self.lower, order=order, center=center
        )

    def antiderivative_of_moment_at(
        self, *, bound: NodeValues, order: int, center: float
    ) -> NodeValues:
        """
        :param bound: One value per node.
        :param order: The order of the moment.
        :param center: The center of the moment.
        :return: The antiderivative of ``density * (value - center) ** order`` of every
            node at its bound.
        """
        density = self.namespace.exp(self.log_probability_density_function_value())
        return density * (bound - center) ** (order + 1) / (order + 1)

    def node_distribution(
        self, *, index: int, variable: Variable
    ) -> UniformDistribution:
        return UniformDistribution(
            variable=variable, interval=self.simple_interval_of(index=index)
        )

    @classmethod
    def from_distributions(
        cls, *, variable_index: int, distributions: list[UniformDistribution]
    ) -> Self:
        interval = np.array(
            [
                [distribution.interval.lower, distribution.interval.upper]
                for distribution in distributions
            ],
            dtype=float,
        )
        bounds = np.array(
            [
                [int(distribution.interval.left), int(distribution.interval.right)]
                for distribution in distributions
            ],
            dtype=np.int64,
        )
        return cls(
            node_variables=np.full(len(distributions), variable_index, dtype=np.int64),
            interval=interval,
            bounds=bounds,
        )

    def sample_of_nodes(
        self, *, nodes: NodeIndices, variables: SortedSet
    ) -> SampleColumn:
        """
        Like :meth:`UnivariateInputLayer.sample_of_nodes`, drawing from the uniform
        distributions of all nodes at once.
        """
        return np.random.uniform(self.lower[nodes], self.upper[nodes])
