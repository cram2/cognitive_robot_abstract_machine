"""
Input layers of a layered circuit whose nodes are each a distribution over one variable.
"""

from __future__ import annotations

import copy
import functools
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from array_api_compat import array_namespace
from krrood.patterns.field_metadata import JSONMetadata
from krrood.random_events.interval import Interval
from krrood.random_events.product_algebra import Event, SimpleEvent, VariableMap
from krrood.random_events.sigma_algebra import AbstractCompositeSet
from krrood.random_events.variable import Variable
from sortedcontainers import SortedSet
from typing_extensions import Any, Self

from krrood.probabilistic_models.distributions.distributions import (
    UnivariateDistribution,
)
from krrood.probabilistic_models.probabilistic_model import PartialPointType
from krrood.probabilistic_models.probabilistic_circuit.disjoint_simple_events import (
    DisjointSimpleEvents,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    LeafValues,
    BackendArray,
    NodeIndices,
    NodeMask,
    NodeValues,
    NodeVariableMask,
    NodeVariableValues,
    SampleArray,
    SampleColumn,
    SampleNodeValues,
    VariableIndices,
    VariableMask,
    VariableValues,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.exceptions import (
    LayerOverSeveralVariablesError,
    UnsortedNodeVariablesError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.forward_sample_assignment import (
    ForwardSampleAssignment,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.has_parameter_arrays import (
    HasParameterArrays,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
    LeafLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.moment_query import (
    MomentQuery,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.structure_array_copies import (
    DerivedStructure,
    StructureArrayCopies,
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


# %% variables of the nodes


@dataclass(kw_only=True)
class NodeVariableGroups(DerivedStructure):
    """
    The variables the nodes of a layer are over, and the variable of every node as a
    position among them, so that what depends on a variable alone is computed once per
    variable.
    """

    variables: VariableIndices
    """
    The distinct variables of the nodes, ascending.
    """

    node_positions: NodeIndices
    """
    The position of the variable of every node in :attr:`variables`.
    """

    @classmethod
    def from_source(cls, *, source: VariableIndices) -> Self:
        variables, node_positions = np.unique(source, return_inverse=True)
        return cls(source=source, variables=variables, node_positions=node_positions)

    @functools.cached_property
    def nodes_per_variable(self) -> int | None:
        """
        :return: The number of nodes of every variable, which follow one another,
            ``None`` if the variables have different numbers of nodes.
        """
        counts = np.bincount(self.node_positions)
        if len(counts) == 0 or np.any(counts != counts[0]):
            return None
        return int(counts[0])


# %% univariate input layers


@dataclass(eq=False, repr=False, kw_only=True)
class UnivariateInputLayer(HasParameterArrays, LeafLayer, ABC):
    """
    Abstract base class for the input layers of a layered circuit whose nodes are
    univariate distributions of one type, every node over its own variable.

    The nodes are sorted by variable, and the numeric queries compute with the array
    backend of the parameters.
    """

    node_variables: VariableIndices
    """
    The index of the variable of every node, sorted ascending.
    """

    structure_array_copies: StructureArrayCopies = field(
        default_factory=StructureArrayCopies,
        kw_only=True,
        repr=False,
        metadata=JSONMetadata(serialize=False).as_dict(),
    )
    """
    The copies of :attr:`node_variables` on the devices of the events it selects from,
    shared by the copies of this layer with other parameters, but not by its deep copies
    or its JSON.
    """

    @property
    def variables(self) -> VariableIndices:
        return np.unique(self.node_variables)

    @property
    def node_variable_groups(self) -> NodeVariableGroups:
        """
        :return: The nodes grouped by their variable.
        """
        return self.structure_array_copies.derived(
            array=self.node_variables, structure_type=NodeVariableGroups
        )

    @property
    def node_groups_of_copies(self) -> NodeIndices:
        """
        Like :attr:`Layer.node_groups_of_copies`, with one group per variable, so that
        the copies stay sorted by variable.
        """
        return self.node_variables

    @property
    def is_over_one_variable(self) -> bool:
        """
        :return: Whether every node of this layer is over the same variable.
        """
        return len(self.node_variables) == 0 or bool(
            self.node_variables[0] == self.node_variables[-1]
        )

    @property
    def variable(self) -> int:
        """
        :return: The index of the variable every node of this layer is over.
        :raises LayerOverSeveralVariablesError: If the nodes are over several variables.
        """
        if not self.is_over_one_variable:
            raise LayerOverSeveralVariablesError(variables=self.variables)
        return int(self.node_variables[0])

    def validate_own(self) -> None:
        """
        :raises UnsortedNodeVariablesError: If the nodes are not sorted by variable.
        """
        if np.any(np.diff(self.node_variables) < 0):
            raise UnsortedNodeVariablesError(node_variables=self.node_variables)

    def groups_of_one_variable(self) -> list[Self]:
        """
        :return: One layer per variable of this layer, with the nodes over it in their
            order, the variables ascending; this layer itself if it is over one
            variable.
        """
        if self.is_over_one_variable:
            return [self]
        return [
            self.select_nodes(mask=self.node_variables == variable)
            for variable in self.variables
        ]

    @memoized
    def remap_variables(
        self, *, remap: VariableIndices, cache: QueryCache | None = None
    ) -> None:
        """
        :raises UnsortedNodeVariablesError: If the remap reorders the variables of the
            nodes.
        """
        self.node_variables = np.asarray(remap)[self.node_variables]
        self.validate_own()

    def column_of(self, *, events: SampleArray) -> LeafValues:
        """
        Select the values of the variables of the nodes from an event array.

        :param events: The events with shape (#events, #variables of the circuit).
        :return: The column of the variable of a layer over one variable, shape
            (#events,), else the value of the variable of every node, shape (#events,
            #nodes).
        """
        if self.is_over_one_variable:
            return events[:, self.variable]
        return events[
            :,
            self.structure_array_copies.placed(
                array=self.node_variables, values=events
            ),
        ]

    def values_of_variables(self, *, events: SampleArray) -> SampleArray:
        """
        :param events: The events with shape (#events, #variables of the circuit).
        :return: The values of the distinct variables of the nodes, in the order of
            :attr:`node_variable_groups`, shape (#events, #distinct variables).
        """
        return events[
            :,
            self.structure_array_copies.placed(
                array=self.node_variable_groups.variables, values=events
            ),
        ]

    def values_of_nodes(self, *, values: SampleArray) -> LeafValues:
        """
        :param values: One value per distinct variable of the nodes, shape (#events,
            #distinct variables).
        :return: The value of the variable of every node, shape (#events, #nodes), or
            the values themselves if there is one variable, which broadcast.
        """
        groups = self.node_variable_groups
        if len(groups.variables) == 1:
            return values
        if groups.nodes_per_variable is None:
            return self.structure_array_copies.values_at_positions(
                values=values, positions=groups.node_positions
            )
        namespace = array_namespace(values)
        return namespace.reshape(
            namespace.broadcast_to(
                values[..., None], tuple(values.shape) + (groups.nodes_per_variable,)
            ),
            (values.shape[0], self.number_of_nodes),
        )

    def float_column(self, *, values: LeafValues) -> BackendArray:
        """
        :param values: Values for every node, shape (#events,), or a value per node,
            shape (#events, #nodes).
        :return: The values as floats in an array of the backend of the parameters,
            shape (#events, 1) or (#events, #nodes), so that they broadcast against the
            nodes.
        """
        floats = self.namespace.asarray(
            values, dtype=self.floating_point_type, device=self.device
        )
        if floats.ndim == 2:
            return floats
        return self.namespace.reshape(floats, (-1, 1))

    def node_variable_values(self, *, values: VariableValues) -> NodeValues:
        """
        :param values: One value per variable of the circuit.
        :return: The value of the variable of every node.
        """
        return np.asarray(values)[self.node_variables]

    # %% per node view

    @abstractmethod
    def node_distribution(
        self, *, index: int, variable: Variable
    ) -> UnivariateDistribution:
        """
        Materialize one node of this layer as a univariate distribution.

        :param index: The index of the node.
        :param variable: The variable of the node.
        :return: The distribution of that node.
        """
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def from_distributions(
        cls, *, variable_index: int, distributions: list[UnivariateDistribution]
    ) -> Self:
        """
        Create a layer from a list of distributions of the type of this layer.

        :param variable_index: The index of the variable of the distributions.
        :param distributions: The distributions.
        :return: The layer, every node over that variable.
        """
        raise NotImplementedError

    @abstractmethod
    def select_nodes(self, *, mask: NodeMask) -> Self:
        """
        Create a layer that only holds the nodes selected by a mask.

        :param mask: A boolean mask over the nodes of this layer.
        :return: The reduced layer.
        """
        raise NotImplementedError

    def node_distributions(
        self, *, variables: SortedSet
    ) -> list[UnivariateDistribution]:
        """
        :param variables: The variables of the circuit.
        :return: Every node of this layer as a univariate distribution over its
            variable.
        """
        return [
            self.node_distribution(index=index, variable=variables[int(variable)])
            for index, variable in enumerate(self.node_variables)
        ]

    # %% queries

    @memoized
    def support_of_nodes(
        self, *, variables: SortedSet, cache: QueryCache | None = None
    ) -> list[Event]:
        return [
            distribution.support
            for distribution in self.node_distributions(variables=variables)
        ]

    @memoized
    def log_mode_of_nodes(
        self, *, variables: SortedSet, cache: QueryCache | None = None
    ) -> tuple[list[Event], NodeValues]:
        modes = [
            distribution.log_mode()
            for distribution in self.node_distributions(variables=variables)
        ]
        return [mode.event for mode in modes], np.array(
            [mode.log_likelihood for mode in modes], dtype=float
        )

    @memoized
    def moment_of_nodes(
        self,
        *,
        query: MomentQuery,
        variables: SortedSet,
        cache: QueryCache | None = None,
    ) -> NodeVariableValues:
        if not self.is_over_one_variable:
            return self.namespace.concat(
                [
                    group.moment_of_nodes(query=query, variables=variables)
                    for group in self.groups_of_one_variable()
                ],
                axis=0,
            )
        if not query.requested[self.variable]:
            return self.namespace.zeros(
                (self.number_of_nodes, query.number_of_variables),
                dtype=self.floating_point_type,
                device=self.device,
            )
        own_moments = self.moment_of_nodes_own(
            order=int(query.order[self.variable]),
            center=float(query.center[self.variable]),
            variable=variables[self.variable],
        )
        is_own_variable = self.namespace.asarray(
            np.arange(query.number_of_variables) == self.variable, device=self.device
        )
        return self.namespace.where(is_own_variable, own_moments[:, None], 0.0)

    def moment_of_nodes_own(
        self, *, order: int, center: float, variable: Variable
    ) -> NodeValues:
        """
        Calculate the moment of the variable of this layer for every node of a layer
        over one variable.

        The fallback evaluates the nodes one by one on the host; layers whose moment has
        a closed form override it.

        :param order: The order of the moment.
        :param center: The center of the moment.
        :param variable: The variable of this layer.
        :return: The moments with shape (#nodes,).
        """
        order_map = VariableMap({variable: order})
        center_map = VariableMap({variable: center})
        moments = np.array(
            [
                self.node_distribution(index=index, variable=variable).moment(
                    order=order_map, center=center_map
                )[variable]
                for index in range(self.number_of_nodes)
            ],
            dtype=float,
        )
        return self.namespace.asarray(
            moments, dtype=self.floating_point_type, device=self.device
        )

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
        rows, nodes = np.concatenate(rows), np.concatenate(nodes)
        if self.is_over_one_variable:
            samples[rows, self.variable] = self.sample_of_nodes(
                nodes=nodes, variables=variables
            )
            return
        first_node = 0
        for group in self.groups_of_one_variable():
            of_group = (nodes >= first_node) & (
                nodes < first_node + group.number_of_nodes
            )
            samples[rows[of_group], group.variable] = group.sample_of_nodes(
                nodes=nodes[of_group] - first_node, variables=variables
            )
            first_node += group.number_of_nodes

    def sample_of_nodes(
        self, *, nodes: NodeIndices, variables: SortedSet
    ) -> SampleColumn:
        """
        Draw one sample from the node of every entry of ``nodes``, for a layer over one
        variable.

        The fallback draws node by node through :meth:`sample_of_node`; layers that
        sample all their nodes at once override it.

        :param nodes: The node to draw each sample from.
        :param variables: The variables of the circuit.
        :return: The samples with shape (#entries of ``nodes``,).
        """
        result = np.empty(len(nodes))
        for node in np.unique(nodes):
            of_node = nodes == node
            result[of_node] = self.sample_of_node(
                node=int(node),
                number_of_samples=int(of_node.sum()),
                variables=variables,
            )
        return result

    def sample_of_node(
        self, *, node: int, number_of_samples: int, variables: SortedSet
    ) -> SampleColumn:
        """
        Draw samples from a single node of this layer.

        :param node: The index of the node.
        :param number_of_samples: The number of samples.
        :param variables: The variables of the circuit.
        :return: The samples with shape (number_of_samples,).
        """
        distribution = self.node_distribution(
            index=node, variable=variables[int(self.node_variables[node])]
        )
        return distribution.sample(number_of_samples=number_of_samples)[:, 0]

    # %% structural

    @abstractmethod
    def log_truncated_of_assignment(
        self,
        *,
        assignment: AbstractCompositeSet,
        variable: Variable,
        singleton_allowed: bool,
    ) -> LayerWithLogProbabilities:
        """
        Truncate every node of a layer over one variable to the assignment of its
        variable at once.

        :param assignment: The assignment of the variable of this layer.
        :param variable: The variable of this layer.
        :param singleton_allowed: Whether singletons are allowed.
        :return: The truncated layer, with as many nodes as this one, and the log-
            probabilities of its nodes.
        """
        raise NotImplementedError

    @abstractmethod
    def type_of_truncated_layer(
        self, *, assignment: AbstractCompositeSet, singleton_allowed: bool
    ) -> type[Layer]:
        """
        :param assignment: The assignment of the variable of this layer.
        :param singleton_allowed: Whether singletons are allowed.
        :return: The type of the layer :meth:`log_truncated_of_assignment` returns for
            that assignment.
        """
        raise NotImplementedError

    @memoized
    def log_truncated_of_simple_event(
        self,
        *,
        event: SimpleEvent,
        query: StructuralQuery,
        cache: QueryCache | None = None,
    ) -> LayerWithLogProbabilities:
        return query.log_probabilities.record(
            result=SumLayer.concatenation_of_pieces(
                pieces=[
                    group.log_truncated_of_assignment(
                        assignment=event[query.variables[group.variable]],
                        variable=query.variables[group.variable],
                        singleton_allowed=query.singleton_allowed,
                    )
                    for group in self.groups_of_one_variable()
                ]
            )
        )

    def can_truncate_in_one_batch(
        self, *, events: list[SimpleEvent], query: StructuralQuery
    ) -> bool:
        """
        The truncations to the events are joined with :meth:`concatenate`, which needs
        them all to be input layers of one type for every variable of this layer.
        """
        for group in self.groups_of_one_variable():
            variable = query.variables[group.variable]
            types = {
                group.type_of_truncated_layer(
                    assignment=event[variable],
                    singleton_allowed=query.singleton_allowed,
                )
                for event in events
            }
            if len(types) != 1 or not issubclass(types.pop(), UnivariateInputLayer):
                return False
        return True

    @memoized
    def log_truncated_of_simple_events(
        self,
        *,
        events: DisjointSimpleEvents,
        query: StructuralQuery,
        cache: QueryCache | None = None,
    ) -> LayerTruncatedToEvents:
        copies = self.node_copies(events=events, query=query, cache=cache)
        pieces = []
        for group in self.groups_of_one_variable():
            variable = query.variables[group.variable]
            assignments = (
                [event[variable] for event in events.simple_events]
                if events.is_scope_split(variables=[variable])
                else [events.allowed_values(variable=variable)]
            )
            pieces.extend(
                group.log_truncated_of_assignment(
                    assignment=assignment,
                    variable=variable,
                    singleton_allowed=query.singleton_allowed,
                )
                for assignment in assignments
            )
        result = SumLayer.concatenation_of_pieces(pieces=pieces)
        return query.log_probabilities.record(
            result=LayerTruncatedToEvents(
                layer=result.layer,
                log_probabilities=result.log_probabilities,
                copies=copies,
            )
        )

    @abstractmethod
    def log_conditional_of_value(self, *, value: Any) -> LayerWithLogProbabilities:
        """
        Condition every node of a layer over one variable on a value of its variable at
        once.

        :param value: The value.
        :return: The conditioned layer, with as many nodes as this one, and the log-
            likelihoods of the value under its nodes.
        """
        raise NotImplementedError

    @memoized
    def log_conditional_of_point(
        self,
        *,
        point: PartialPointType,
        query: StructuralQuery,
        cache: QueryCache | None = None,
    ) -> LayerWithLogProbabilities:
        pieces = []
        for group in self.groups_of_one_variable():
            variable = query.variables[group.variable]
            if variable not in point:
                pieces.append(
                    LayerWithLogProbabilities(
                        layer=group, log_probabilities=np.zeros(group.number_of_nodes)
                    )
                )
            else:
                pieces.append(group.log_conditional_of_value(value=point[variable]))
        return query.log_probabilities.record(
            result=SumLayer.concatenation_of_pieces(pieces=pieces)
        )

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
        result[np.arange(self.number_of_nodes), self.node_variables] = True
        return result

    def marginal(
        self, *, kept: VariableMask, cache: QueryCache | None = None
    ) -> Layer | None:
        over_kept = np.asarray(kept)[self.node_variables]
        if not over_kept.any():
            return None
        if over_kept.all():
            return copy.deepcopy(self)
        return self.select_nodes(mask=over_kept)


@dataclass(eq=False, repr=False, kw_only=True)
class AbstractContinuousLayer(UnivariateInputLayer, ABC):
    """
    Abstract base class for the input layers of continuous univariate distributions.
    """

    @memoized
    def log_likelihood_of_nodes(
        self, *, events: SampleArray, cache: QueryCache | None = None
    ) -> SampleNodeValues:
        values = self.float_column(values=self.values_of_variables(events=events))
        unknown_values = self.namespace.isnan(values)
        unknown = self.values_of_nodes(values=unknown_values)
        if cache.reads_known_rows:
            cache.record_known_rows(layer=self, known=~unknown)
        log_likelihoods = self.log_likelihood_of_nodes_from_column(
            values=self.values_of_nodes(
                values=self.namespace.where(unknown_values, 0.0, values)
            )
        )
        return self.namespace.where(unknown, 0.0, log_likelihoods)

    @abstractmethod
    def log_likelihood_of_nodes_from_column(
        self, *, values: LeafValues
    ) -> SampleNodeValues:
        """
        Calculate the log-likelihood of every node for values of the variables of the
        nodes.

        :param values: The values for every node, shape (#events,), or the value of
            every node, shape (#events, #nodes).
        :return: The log-likelihoods with shape (#events, #nodes).
        """
        raise NotImplementedError

    @memoized
    def probability_of_simple_event_of_nodes(
        self,
        *,
        event: SimpleEvent,
        variables: SortedSet,
        cache: QueryCache | None = None,
    ) -> NodeValues:
        if not self.is_over_one_variable:
            return self.namespace.concat(
                [
                    group.probability_of_simple_event_of_nodes(
                        event=event, variables=variables
                    )
                    for group in self.groups_of_one_variable()
                ],
                axis=0,
            )
        interval: Interval = event[variables[self.variable]]
        result = self.namespace.zeros(
            self.number_of_nodes, dtype=self.floating_point_type, device=self.device
        )
        for simple_interval in interval.simple_sets:
            values = self.cumulative_distribution_of_nodes_from_column(
                values=self.namespace.asarray(
                    [simple_interval.lower, simple_interval.upper],
                    dtype=self.floating_point_type,
                    device=self.device,
                )
            )
            result = result + (values[1] - values[0])
        return result

    @memoized
    def cumulative_distribution_of_nodes(
        self, *, events: SampleArray, cache: QueryCache | None = None
    ) -> SampleNodeValues:
        return self.cumulative_distribution_of_nodes_from_column(
            values=self.column_of(events=events)
        )

    @abstractmethod
    def cumulative_distribution_of_nodes_from_column(
        self, *, values: LeafValues
    ) -> SampleNodeValues:
        """
        Calculate the cumulative distribution function of every node for values of the
        variables of the nodes.

        :param values: The values for every node, shape (#events,), or the value of
            every node, shape (#events, #nodes).
        :return: The values with shape (#events, #nodes).
        """
        raise NotImplementedError
