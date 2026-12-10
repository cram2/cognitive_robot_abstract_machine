"""
Input layers whose nodes are each a multivariate Gaussian over several continuous
variables.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import numpy as np
from krrood.random_events.interval import singleton
from krrood.random_events.product_algebra import Event, SimpleEvent
from scipy.stats import multivariate_normal
from sortedcontainers import SortedSet
from typing_extensions import Any, Self

from krrood.probabilistic_models.distributions.multivariate_gaussian import (
    MultivariateGaussianDistribution,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    NodeIndices,
    NodeMask,
    NodeValues,
    NodeVariableValues,
    SampleArray,
    SampleNodeValues,
    SampleScopeValues,
    ScopeValues,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.gaussian_layer import (
    GaussianLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.multivariate_gaussian.base import (
    AbstractMultivariateGaussianLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.multivariate_gaussian.covariance_array import (
    CovarianceArray,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.multivariate_gaussian.hyperrectangle_array import (
    HyperrectangleArray,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.multivariate_gaussian.multivariate_gaussian_array import (
    MultivariateGaussianArray,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.multivariate_gaussian.truncated_multivariate_gaussian_layer import (
    TruncatedMultivariateGaussianLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.moment_query import (
    MomentQuery,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.query_cache import (
    QueryCache,
    memoized,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.structural_query import (
    LayerWithLogProbabilities,
)


@dataclass(eq=False, repr=False, kw_only=True)
class MultivariateGaussianLayer(AbstractMultivariateGaussianLayer):
    """
    A layer of Gaussians over several continuous variables at once.
    """

    def node_distribution(
        self, *, index: int, variables: SortedSet
    ) -> MultivariateGaussianDistribution:
        return self.untruncated_distribution(index=index, variables=variables)

    @classmethod
    def from_distributions(
        cls,
        *,
        variables: SortedSet,
        distributions: list[MultivariateGaussianDistribution],
    ) -> Self:
        """
        :param variables: The variables of the circuit.
        :param distributions: Gaussians over the same variables, in any order.
        :return: The layer with one node per distribution.
        """
        scope = cls.scope_of(variables=variables, distribution=distributions[0])
        gaussians = MultivariateGaussianArray.from_distributions(
            distributions=distributions, variables=[variables[index] for index in scope]
        )
        return cls(scope=scope, mean=gaussians.mean, covariance=gaussians.covariance)

    def select_nodes(self, *, mask: NodeMask) -> Self:
        return self.__class__(
            scope=self.scope.copy(),
            mean=self.mean[mask],
            covariance=self.covariance.select(indices=mask),
        )

    @classmethod
    def concatenate(cls, *, layers: list[Self]) -> Self:
        return cls(
            scope=layers[0].scope.copy(),
            mean=np.concatenate([layer.mean for layer in layers]),
            covariance=CovarianceArray.concatenate(
                arrays=[layer.covariance for layer in layers]
            ),
        )

    # %% queries

    @memoized
    def log_likelihood_of_nodes(
        self, *, events: SampleArray, cache: QueryCache | None = None
    ) -> SampleNodeValues:
        return self.untruncated_gaussians.log_density(
            values=self.values_of_scope(events=events)
        )

    @memoized
    def cumulative_distribution_of_nodes(
        self, *, events: SampleArray, cache: QueryCache | None = None
    ) -> SampleNodeValues:
        values = self.values_of_scope(events=events)
        return np.stack(
            [
                np.atleast_1d(
                    multivariate_normal(
                        self.mean[node], self.covariance.matrices[node]
                    ).cdf(values)
                )
                for node in range(self.number_of_nodes)
            ],
            axis=1,
        )

    @memoized
    def probability_of_simple_event_of_nodes(
        self,
        *,
        event: SimpleEvent,
        variables: SortedSet,
        cache: QueryCache | None = None,
    ) -> NodeValues:
        return sum(
            (
                self.untruncated_gaussians.probability_of_hyperrectangles(
                    hyperrectangles=hyperrectangle.broadcast_to(
                        number_of_hyperrectangles=self.number_of_nodes
                    )
                )
                for hyperrectangle in self.hyperrectangles_of(
                    event=event, variables=variables
                )
            ),
            np.zeros(self.number_of_nodes),
        )

    @memoized
    def log_mode_of_nodes(
        self, *, variables: SortedSet, cache: QueryCache | None = None
    ) -> tuple[list[Event], NodeValues]:
        # a Gaussian is most dense at its mean
        scope_variables = self.scope_variables(variables=variables)
        modes = [
            SimpleEvent.from_data(
                {
                    variable: singleton(float(value))
                    for variable, value in zip(scope_variables, mean)
                }
            ).as_composite_set()
            for mean in self.mean
        ]
        _, log_determinant = np.linalg.slogdet(self.covariance.matrices)
        return modes, -0.5 * (
            self.number_of_scope_variables * math.log(2 * math.pi) + log_determinant
        )

    @memoized
    def moment_of_nodes(
        self,
        *,
        query: MomentQuery,
        variables: SortedSet,
        cache: QueryCache | None = None,
    ) -> NodeVariableValues:
        # the moment of one variable is the moment of its univariate marginal
        result = np.zeros((self.number_of_nodes, query.number_of_variables))
        for position, index in enumerate(self.scope):
            if not query.requested[index]:
                continue
            marginal = GaussianLayer(
                node_variables=np.full(self.number_of_nodes, index, dtype=np.int64),
                location=self.mean[:, position],
                log_scale=0.5 * np.log(self.covariance.variances[:, position]),
            )
            result[:, index] = marginal.moment_of_nodes_own(
                order=int(query.order[index]),
                center=float(query.center[index]),
                variable=variables[index],
            )
        return result

    def samples_of_nodes(self, *, nodes: NodeIndices) -> SampleScopeValues:
        standard = np.random.standard_normal(
            (len(nodes), self.number_of_scope_variables)
        )
        cholesky = np.linalg.cholesky(self.covariance.matrices)
        return self.mean[nodes] + np.einsum("rij,rj->ri", cholesky[nodes], standard)

    # %% structural

    def type_of_layer_truncated_to_hyperrectangle(
        self, *, hyperrectangle: HyperrectangleArray
    ) -> type[Layer]:
        if hyperrectangle.is_whole_space:
            return MultivariateGaussianLayer
        return TruncatedMultivariateGaussianLayer

    def log_truncated_of_hyperrectangle(
        self, *, hyperrectangle: HyperrectangleArray
    ) -> LayerWithLogProbabilities:
        # the whole space leaves every node a Gaussian, any other hyperrectangle
        # confines it
        if (
            self.type_of_layer_truncated_to_hyperrectangle(
                hyperrectangle=hyperrectangle
            )
            is MultivariateGaussianLayer
        ):
            return LayerWithLogProbabilities(
                layer=copy.deepcopy(self),
                log_probabilities=np.zeros(self.number_of_nodes),
            )
        hyperrectangles = hyperrectangle.broadcast_to(
            number_of_hyperrectangles=self.number_of_nodes
        )
        log_probabilities = (
            self.untruncated_gaussians.log_probability_of_hyperrectangles(
                hyperrectangles=hyperrectangles
            )
        )
        return LayerWithLogProbabilities(
            layer=TruncatedMultivariateGaussianLayer(
                scope=self.scope.copy(),
                mean=self.mean.copy(),
                covariance=self.covariance.copy(),
                hyperrectangles=hyperrectangles,
                log_normalizing_constant=log_probabilities.copy(),
            ),
            log_probabilities=log_probabilities,
        )

    def log_conditional_of_values(
        self, *, fixed: NodeIndices, free: NodeIndices, values: ScopeValues
    ) -> LayerWithLogProbabilities:
        gaussians = self.untruncated_gaussians
        log_likelihood = gaussians.marginal(positions=fixed).log_density(
            values=values[None, :]
        )[0]
        if len(free) == 0:
            return LayerWithLogProbabilities(
                layer=copy.deepcopy(self), log_probabilities=log_likelihood
            )
        return LayerWithLogProbabilities(
            layer=self.over(
                positions=free,
                gaussians=gaussians.conditional(fixed=fixed, free=free, values=values),
            ),
            log_probabilities=log_likelihood,
        )

    def marginal_over(self, *, positions: NodeIndices) -> Layer:
        return self.over(
            positions=positions,
            gaussians=self.untruncated_gaussians.marginal(positions=positions),
        )

    def over(
        self, *, positions: NodeIndices, gaussians: MultivariateGaussianArray
    ) -> Self:
        """
        :param positions: Positions in the scope of this layer, ascending.
        :param gaussians: One Gaussian per node over the variables at those positions.
        :return: The layer of those Gaussians.
        """
        return self.__class__(
            scope=self.scope[positions],
            mean=gaussians.mean,
            covariance=gaussians.covariance,
        )
