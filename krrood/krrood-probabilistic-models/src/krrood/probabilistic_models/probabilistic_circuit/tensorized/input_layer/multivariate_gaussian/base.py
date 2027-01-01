"""
The base of input layers whose nodes are each a Gaussian over several continuous
variables.
"""

from __future__ import annotations

import copy
import itertools
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from krrood.random_events.product_algebra import Event, SimpleEvent
from krrood.random_events.variable import Variable
from sortedcontainers import SortedSet
from typing_extensions import Any, Self

from krrood.probabilistic_models.distributions.multivariate_gaussian import (
    MultivariateGaussianDistribution,
)
from krrood.probabilistic_models.exceptions import ShapeMismatchError
from krrood.probabilistic_models.probabilistic_model import PartialPointType
from krrood.probabilistic_models.probabilistic_circuit.disjoint_simple_events import (
    DisjointSimpleEvents,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    NodeIndices,
    NodeMask,
    NodeScopeValues,
    NodeVariableMask,
    SampleArray,
    SampleScopeValues,
    ScopeValues,
    VariableIndices,
    VariableMask,
    VariableValues,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.forward_sample_assignment import (
    ForwardSampleAssignment,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
    LeafLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer import (
    ProductLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.dirac_delta_layer import (
    DiracDeltaLayer,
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
from krrood.probabilistic_models.probabilistic_circuit.tensorized.query_cache import (
    QueryCache,
    memoized,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.structural_query import (
    LayerTruncatedToEvents,
    LayerWithLogProbabilities,
    StructuralQuery,
)


@dataclass(eq=False, repr=False, kw_only=True)
class AbstractMultivariateGaussianLayer(LeafLayer, ABC):
    """
    Abstract base class for the input layers of Gaussians over several continuous
    variables at once.

    Every node is a Gaussian over the same variables, and its mean and covariance are
    laid out in the order of those variables in the circuit.
    """

    scope: VariableIndices
    """
    The sorted indices of the variables of every node.
    """

    mean: NodeScopeValues
    """
    The mean of every node.
    """

    covariance: CovarianceArray
    """
    The covariance matrix of every node.
    """

    @property
    def variables(self) -> VariableIndices:
        return self.scope

    @property
    def number_of_nodes(self) -> int:
        return len(self.mean)

    @property
    def number_of_scope_variables(self) -> int:
        """
        :return: How many variables every node is over.
        """
        return len(self.scope)

    @property
    def number_of_own_parameters(self) -> int:
        dimension = self.number_of_scope_variables
        return self.number_of_nodes * (dimension + dimension * (dimension + 1) // 2)

    def validate_own(self):
        dimension = self.number_of_scope_variables
        if self.mean.shape != (self.number_of_nodes, dimension):
            raise ShapeMismatchError(
                received_shape=self.mean.shape,
                expected_shape=(self.number_of_nodes, dimension),
            )
        expected = (self.number_of_nodes, dimension * (dimension + 1) // 2)
        if self.covariance.lower_triangles.shape != expected:
            raise ShapeMismatchError(
                received_shape=self.covariance.lower_triangles.shape,
                expected_shape=expected,
            )

    def values_of_scope(self, *, events: SampleArray) -> SampleScopeValues:
        """
        :param events: The events with shape (#events, #variables of the circuit).
        :return: The columns of the variables of this layer.
        """
        return events[:, self.scope]

    def scope_variables(self, *, variables: SortedSet) -> list[Variable]:
        """
        :param variables: The variables of the circuit.
        :return: The variables of this layer.
        """
        return [variables[index] for index in self.scope]

    @staticmethod
    def scope_of(
        *, variables: SortedSet, distribution: MultivariateGaussianDistribution
    ) -> VariableIndices:
        """
        :param variables: The variables of the circuit.
        :param distribution: A Gaussian over some of them.
        :return: The sorted indices of the variables of the Gaussian.
        """
        return np.sort(
            [variables.index(variable) for variable in distribution.variables]
        ).astype(np.int64)

    # %% the untruncated Gaussians

    @property
    def untruncated_gaussians(self) -> MultivariateGaussianArray:
        """
        :return: The Gaussian of every node, without any hyperrectangle that confines
            it.
        """
        return MultivariateGaussianArray(mean=self.mean, covariance=self.covariance)

    def hyperrectangles_of(
        self, *, event: SimpleEvent, variables: SortedSet
    ) -> list[HyperrectangleArray]:
        """
        :param event: A simple event.
        :param variables: The variables of the circuit.
        :return: The hyperrectangles the event makes of the variables of this layer,
            one per combination of their simple intervals.
        """
        return [
            HyperrectangleArray.from_simple_intervals(intervals=intervals)
            for intervals in itertools.product(
                *(
                    event[variable].simple_sets
                    for variable in self.scope_variables(variables=variables)
                )
            )
        ]

    def untruncated_distribution(
        self, *, index: int, variables: SortedSet
    ) -> MultivariateGaussianDistribution:
        """
        :param index: The index of a node.
        :param variables: The variables of the circuit.
        :return: The untruncated Gaussian of that node.
        """
        return MultivariateGaussianDistribution(
            variables=tuple(self.scope_variables(variables=variables)),
            mean=self.mean[index].copy(),
            covariance=self.covariance.covariance_at(index=index),
        )

    # %% per node view

    @abstractmethod
    def node_distribution(self, *, index: int, variables: SortedSet) -> Any:
        """
        :param index: The index of a node.
        :param variables: The variables of the circuit.
        :return: The distribution of that node.
        """
        raise NotImplementedError

    def node_distributions(self, *, variables: SortedSet) -> list[Any]:
        """
        :param variables: The variables of the circuit.
        :return: The distribution of every node.
        """
        return [
            self.node_distribution(index=index, variables=variables)
            for index in range(self.number_of_nodes)
        ]

    @abstractmethod
    def select_nodes(self, *, mask: NodeMask) -> Self:
        """
        :param mask: A boolean mask over the nodes of this layer.
        :return: A layer that only holds the selected nodes.
        """
        raise NotImplementedError

    def has_equal_parameters(self, *, other: Self) -> bool:
        return np.array_equal(self.mean, other.mean) and np.array_equal(
            self.covariance.lower_triangles, other.covariance.lower_triangles
        )

    # %% queries

    @memoized
    def support_of_nodes(
        self, *, variables: SortedSet, cache: QueryCache | None = None
    ) -> list[Event]:
        return [
            distribution.support
            for distribution in self.node_distributions(variables=variables)
        ]

    def sample_forward(
        self,
        *,
        assignment: ForwardSampleAssignment,
        samples: SampleArray,
        variables: SortedSet,
    ):
        rows, nodes = [], []
        for node, rows_of_node in enumerate(assignment.rows_of(layer=self)):
            if rows_of_node.is_empty:
                continue
            rows.append(rows_of_node.rows)
            nodes.append(np.full(len(rows_of_node.rows), node))
        if not rows:
            return
        rows = np.concatenate(rows)
        samples[rows[:, None], self.scope[None, :]] = self.samples_of_nodes(
            nodes=np.concatenate(nodes)
        )

    @abstractmethod
    def samples_of_nodes(self, *, nodes: NodeIndices) -> SampleScopeValues:
        """
        :param nodes: The node to draw each sample from.
        :return: One sample per entry of ``nodes``.
        """
        raise NotImplementedError

    # %% structural

    @abstractmethod
    def type_of_layer_truncated_to_hyperrectangle(
        self, *, hyperrectangle: HyperrectangleArray
    ) -> type[Layer]:
        """
        :param hyperrectangle: A single hyperrectangle.
        :return: The type of the layer :meth:`log_truncated_of_hyperrectangle` returns
            for it.
        """
        raise NotImplementedError

    @abstractmethod
    def log_truncated_of_hyperrectangle(
        self, *, hyperrectangle: HyperrectangleArray
    ) -> LayerWithLogProbabilities:
        """
        Truncate every node to the same hyperrectangle.

        :param hyperrectangle: A single hyperrectangle.
        :return: The truncated layer, with as many nodes as this one, and the log-
            probability of the hyperrectangle under every node.
        """
        raise NotImplementedError

    def log_truncated_of_hyperrectangles(
        self, *, hyperrectangles: list[HyperrectangleArray]
    ) -> LayerWithLogProbabilities:
        """
        Truncate every node to the union of disjoint hyperrectangles.

        :param hyperrectangles: The hyperrectangles.
        :return: The truncated layer and the log-probabilities of its nodes. A node
            truncated to several hyperrectangles becomes a mixture of its truncations.
        """
        if not hyperrectangles:
            return LayerWithLogProbabilities(
                layer=copy.deepcopy(self),
                log_probabilities=np.full(self.number_of_nodes, -np.inf),
            )
        pieces = [
            self.log_truncated_of_hyperrectangle(hyperrectangle=hyperrectangle)
            for hyperrectangle in hyperrectangles
        ]
        if len(pieces) == 1:
            return pieces[0]
        return SumLayer.mixture_of_pieces(pieces=pieces)

    def type_of_truncated_layer(
        self, *, event: SimpleEvent, variables: SortedSet
    ) -> type[Layer]:
        """
        :param event: A simple event.
        :param variables: The variables of the circuit.
        :return: The type of the layer truncating to the event creates.
        """
        hyperrectangles = self.hyperrectangles_of(event=event, variables=variables)
        if len(hyperrectangles) > 1:
            return SumLayer
        if not hyperrectangles:
            return self.__class__
        return self.type_of_layer_truncated_to_hyperrectangle(
            hyperrectangle=hyperrectangles[0]
        )

    @memoized
    def log_truncated_of_simple_event(
        self,
        *,
        event: SimpleEvent,
        query: StructuralQuery,
        cache: QueryCache | None = None,
    ) -> LayerWithLogProbabilities:
        # a Gaussian gives every single point probability zero, so a singleton makes a
        # node impossible whether singletons are allowed or not
        return query.log_probabilities.record(
            result=self.log_truncated_of_hyperrectangles(
                hyperrectangles=self.hyperrectangles_of(
                    event=event, variables=query.variables
                )
            )
        )

    def can_truncate_in_one_batch(
        self, *, events: list[SimpleEvent], query: StructuralQuery
    ) -> bool:
        """
        Like :meth:`Layer.can_truncate_in_one_batch`, only if the truncations are all
        layers of one Gaussian type.
        """
        types = {
            self.type_of_truncated_layer(event=event, variables=query.variables)
            for event in events
        }
        return len(types) == 1 and issubclass(
            types.pop(), AbstractMultivariateGaussianLayer
        )

    @memoized
    def log_truncated_of_simple_events(
        self,
        *,
        events: DisjointSimpleEvents,
        query: StructuralQuery,
        cache: QueryCache | None = None,
    ) -> LayerTruncatedToEvents:
        variables = self.scope_variables(variables=query.variables)
        if events.is_scope_split(variables=variables):
            truncated = SumLayer.concatenation_of_pieces(
                pieces=[
                    self.log_truncated_of_hyperrectangles(
                        hyperrectangles=self.hyperrectangles_of(
                            event=event, variables=query.variables
                        )
                    )
                    for event in events.simple_events
                ]
            )
        else:
            truncated = self.log_truncated_of_hyperrectangles(
                hyperrectangles=[
                    hyperrectangle
                    for event in events.distinct_events(variables=variables)
                    for hyperrectangle in self.hyperrectangles_of(
                        event=event, variables=query.variables
                    )
                ]
            )
        return query.log_probabilities.record(
            result=LayerTruncatedToEvents(
                layer=truncated.layer,
                log_probabilities=truncated.log_probabilities,
                copies=self.node_copies(events=events, query=query, cache=cache),
            )
        )

    @memoized
    def log_conditional_of_point(
        self,
        *,
        point: PartialPointType,
        query: StructuralQuery,
        cache: QueryCache | None = None,
    ) -> LayerWithLogProbabilities:
        # the fixed variables become Dirac deltas next to the Gaussians of the others,
        # conditioned on them
        variables = self.scope_variables(variables=query.variables)
        fixed = np.array(
            [
                position
                for position, variable in enumerate(variables)
                if variable in point
            ],
            dtype=np.int64,
        )
        if len(fixed) == 0:
            return query.log_probabilities.record(
                result=LayerWithLogProbabilities(
                    layer=copy.deepcopy(self),
                    log_probabilities=np.zeros(self.number_of_nodes),
                )
            )

        values = np.array([float(point[variables[position]]) for position in fixed])
        free = np.setdiff1d(np.arange(self.number_of_scope_variables), fixed)
        conditioned = self.log_conditional_of_values(
            fixed=fixed, free=free, values=values
        )

        point_masses = [
            DiracDeltaLayer(
                node_variables=np.full(
                    self.number_of_nodes, self.scope[position], dtype=np.int64
                ),
                location=np.full(self.number_of_nodes, value),
                density_cap=np.ones(self.number_of_nodes),
            )
            for position, value in zip(fixed, values)
        ]
        factors = point_masses if len(free) == 0 else [conditioned.layer] + point_masses
        return query.log_probabilities.record(
            result=LayerWithLogProbabilities(
                layer=ProductLayer.node_wise_product_of(child_layers=factors),
                log_probabilities=conditioned.log_probabilities,
            )
        )

    @abstractmethod
    def log_conditional_of_values(
        self, *, fixed: NodeIndices, free: NodeIndices, values: ScopeValues
    ) -> LayerWithLogProbabilities:
        """
        :param fixed: The positions in the scope of the variables held at a value.
        :param free: The positions in the scope of the other variables, possibly none.
        :param values: What the fixed variables are held at.
        :return: The layer over the free variables conditioned on the values, which is
            meaningless without free variables, and the log-likelihood of the values
            under every node.
        """
        raise NotImplementedError

    def rebuild(
        self,
        *,
        needed: dict[int, NodeMask],
        rebuilt: dict[int, Layer | None],
    ) -> Layer | None:
        alive = needed[id(self)]
        if not alive.any():
            return None
        return self.select_nodes(mask=alive)

    @memoized
    def node_scopes(
        self, *, width: int, cache: QueryCache | None = None
    ) -> NodeVariableMask:
        result = np.zeros((self.number_of_nodes, width), dtype=bool)
        result[:, self.scope] = True
        return result

    def marginal(
        self, *, kept: VariableMask, cache: QueryCache | None = None
    ) -> Layer | None:
        positions = np.flatnonzero(kept[self.scope])
        if len(positions) == 0:
            return None
        if len(positions) == self.number_of_scope_variables:
            return copy.deepcopy(self)
        return self.marginal_over(positions=positions)

    @abstractmethod
    def marginal_over(self, *, positions: NodeIndices) -> Layer:
        """
        :param positions: Some, but not all, positions in the scope, ascending.
        :return: The marginal of every node over those variables.
        """
        raise NotImplementedError

    @memoized
    def remap_variables(
        self, *, remap: VariableIndices, cache: QueryCache | None = None
    ) -> None:
        remapped = remap[self.scope]
        order = np.argsort(remapped)
        self.scope = remapped[order]
        self.reorder_scope(order=order)

    def reorder_scope(self, *, order: NodeIndices) -> None:
        """
        Lay the parameters out in a new order of the variables, in place.

        :param order: The old position of every variable, in the new order.
        """
        self.mean = self.mean[:, order]
        self.covariance = self.covariance.marginal(indices=order)

    def apply_translation_own(self, *, translation: VariableValues) -> None:
        """
        Moves the mean of every node by the translation of its variables.
        """
        self.mean = self.mean + translation[self.scope]

    def apply_scaling_own(self, *, scaling: VariableValues) -> None:
        """
        Multiplies the mean of every node by the scaling of its variables and scales its
        covariance with them.
        """
        factors = scaling[self.scope]
        self.mean = self.mean * factors
        self.covariance = self.covariance.scaled(factors=factors)
