"""
Input layers whose nodes are each a distribution over the states of a symbolic or an
integer variable.
"""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
from krrood.random_events.interval import Interval
from krrood.random_events.product_algebra import SimpleEvent
from krrood.random_events.set import Set
from krrood.random_events.sigma_algebra import AbstractCompositeSet
from krrood.random_events.variable import Variable
from sortedcontainers import SortedSet
from typing_extensions import TYPE_CHECKING, Any, Self

from krrood.probabilistic_models.distributions.distributions import (
    DiscreteDistribution,
    IntegerDistribution,
    SymbolicDistribution,
)
from krrood.probabilistic_models.exceptions import ShapeMismatchError
from krrood.probabilistic_models.probabilistic_circuit.tensorized.matrix_shape import (
    MatrixShape2D,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    LeafValues,
    BackendArray,
    NodeIndices,
    NodeMask,
    NodeValues,
    SampleArray,
    SampleColumn,
    LeafStateIndices,
    SampleNodeValues,
    StateMask,
    States,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.exceptions import (
    UndefinedCumulativeDistributionError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    EdgeMatrix,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.base import (
    UnivariateInputLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.probability_table import (
    DenseProbabilityTable,
    ProbabilityTable,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.query_cache import (
    QueryCache,
    QueryCacheKey,
    memoized,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.structural_query import (
    LayerWithLogProbabilities,
)
from krrood.probabilistic_models.utils import MissingDict


@dataclass(eq=False, repr=False, kw_only=True)
class DiscreteLayer(UnivariateInputLayer, ABC):
    """
    Abstract base class for the input layers of discrete univariate distributions.

    The probability of every state for every node is held by a
    :class:`~krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.probability_table.ProbabilityTable`,
    whose type decides how the probabilities are stored. Choose it with the
    ``table_type`` of :meth:`from_distributions` or with :meth:`stored_as`.
    """

    states: States
    """
    The states of the variable, sorted ascending: the columns of the table.
    """

    table: ProbabilityTable
    """
    The probability of every state for every node.
    """

    @property
    def number_of_nodes(self) -> int:
        return self.table.number_of_nodes

    @property
    def number_of_states(self) -> int:
        """
        :return: The number of states of the variable.
        """
        return len(self.states)

    @property
    def number_of_own_parameters(self) -> int:
        return self.table.number_of_stored_entries

    @property
    def parameters(self) -> list[BackendArray]:
        return self.table.parameters

    def copy_with_parameters(self, *, parameters: list[BackendArray]) -> Self:
        return dataclasses.replace(
            self, table=self.table.copy_with_parameters(parameters=parameters)
        )

    def projected_parameters(
        self, *, parameters: list[BackendArray]
    ) -> list[BackendArray]:
        """
        Like :meth:`Layer.projected_parameters`, as the :attr:`table` projects them.
        """
        return self.table.projected_parameters(parameters=parameters)

    @property
    def float_states(self) -> BackendArray:
        """
        :return: The states as floats in an array of the backend of the parameters, the
            way the layer reads the values of events.
        """
        return self.namespace.astype(
            self.structure_array_copies.placed(
                array=self.states, values=self.parameters[0]
            ),
            self.floating_point_type,
        )

    @property
    def trains_without_host_copies(self) -> bool:
        """
        :attr:`Layer.trains_without_host_copies` as the :attr:`table` reads its
        probabilities.
        """
        return self.table.trains_without_host_copies

    def validate_own(self):
        """
        :raises ShapeMismatchError: If the table does not have one column per state, in
            addition to what :meth:`Layer.validate_own` raises.
        """
        super().validate_own()
        if self.table.number_of_states != self.number_of_states:
            raise ShapeMismatchError(
                received_shape=(
                    self.table.number_of_nodes,
                    self.table.number_of_states,
                ),
                expected_shape=(self.number_of_nodes, self.number_of_states),
            )

    @abstractmethod
    def selected_states(
        self, *, assignment: AbstractCompositeSet, variable: Variable
    ) -> StateMask:
        """
        :param assignment: The assignment of the variable of this layer.
        :param variable: The variable of this layer.
        :return: The states the assignment contains.
        """
        raise NotImplementedError

    def state_indices_of(self, *, values: LeafValues) -> LeafStateIndices:
        """
        Look up the index of every value in :attr:`states`.

        :param values: The values of the variables as the layers read them: the value
            itself for an integer variable and the position of the domain element for a
            symbolic variable. One value for every node, shape (#events,), or the value
            of every node, shape (#events, #nodes).
        :return: The index of every value, in the shape of ``values``, or ``-1`` for
            values that are not a state.
        """
        values = self.float_column(values=values)
        if values.shape[1] == 1:
            values = values[:, 0]
        states = self.float_states
        positions = self.namespace.clip(
            self.namespace.searchsorted(states, values),
            max=max(self.number_of_states - 1, 0),
        )
        found = (
            self.namespace.reshape(
                self.namespace.take(states, self.namespace.reshape(positions, (-1,))),
                positions.shape,
            )
            == values
        )
        return self.namespace.where(found, positions, -1)

    def table_columns_of(self, *, values: LeafValues) -> LeafStateIndices:
        """
        :param values: Values as :meth:`state_indices_of` reads them.
        :return: The column of the :attr:`table` every value reads, in the shape of
            ``values``.
        """
        indices = self.state_indices_of(values=values)
        floats = self.float_column(values=values)
        if indices.ndim == 1:
            floats = floats[:, 0]
        return self.namespace.where(
            self.namespace.isnan(floats),
            self.table.unknown_value_column,
            self.namespace.where(indices >= 0, indices, self.table.no_state_column),
        )

    def table_columns_of_variables(self, *, events: SampleArray) -> LeafStateIndices:
        """
        :param events: The events with shape (#events, #variables of the circuit).
        :return: The column of the :attr:`table` that the value of every distinct
            variable of the nodes reads, shape (#events, #distinct variables).
        """
        return self.namespace.reshape(
            self.table_columns_of(values=self.values_of_variables(events=events)),
            (-1, len(self.node_variable_groups.variables)),
        )

    def log_likelihood_of_products(
        self, *, products: EdgeMatrix, events: SampleArray, cache: QueryCache
    ) -> SampleNodeValues | None:
        """
        :meth:`Layer.log_likelihood_of_products` as one matrix product of indicators of
        the columns of the table that the values read, unless the table does not hold
        every log-probability as one array or the pass reads or changes the log-
        likelihoods of the nodes.
        """
        key = QueryCacheKey.from_query(
            query=type(self).log_likelihood_of_nodes, layer=self
        )
        if cache.reads_known_rows or cache.changes_result(key=key):
            return None
        log_probabilities = self.table.log_probabilities_of_all_columns()
        if log_probabilities is None:
            return None
        products_of_columns = products.products_of_table_columns(
            node_positions=self.node_variable_groups.node_positions,
            number_of_columns=log_probabilities.shape[1],
        )
        if products_of_columns is None:
            return None
        return products_of_columns.log_likelihoods(
            columns=self.table_columns_of_variables(events=events),
            log_probabilities=log_probabilities,
        )

    @memoized
    def log_likelihood_of_nodes(
        self, *, events: SampleArray, cache: QueryCache | None = None
    ) -> SampleNodeValues:
        """
        :meth:`Layer.log_likelihood_of_nodes`, which looks every value up once per
        variable rather than once per node.
        """
        groups = self.node_variable_groups
        columns = self.table_columns_of_variables(events=events)
        if cache.reads_known_rows:
            cache.record_known_rows(
                layer=self,
                known=self.values_of_nodes(
                    values=columns != self.table.unknown_value_column
                ),
            )
        if groups.nodes_per_variable is None:
            return self.table.log_probabilities_of_columns(
                columns=self.values_of_nodes(values=columns)
            )
        return self.table.log_probabilities_of_groups(columns=columns)

    @memoized
    def cumulative_distribution_of_nodes(
        self, *, events: SampleArray, cache: QueryCache | None = None
    ) -> SampleNodeValues:
        raise UndefinedCumulativeDistributionError(layer_type=self.__class__)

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
        variable = variables[self.variable]
        return self.table.probability_of_states(
            selected=self.selected_states(assignment=event[variable], variable=variable)
        )

    def type_of_truncated_layer(
        self, *, assignment: AbstractCompositeSet, singleton_allowed: bool
    ) -> type[Layer]:
        return self.__class__

    def log_truncated_of_assignment(
        self,
        *,
        assignment: AbstractCompositeSet,
        variable: Variable,
        singleton_allowed: bool,
    ) -> LayerWithLogProbabilities:
        # a single state left is handled like any other set of states
        return self.renormalized_to(
            selected=self.selected_states(assignment=assignment, variable=variable)
        )

    def log_conditional_of_value(self, *, value: Any) -> LayerWithLogProbabilities:
        # the value is read like the values of events, see state_indices_of
        selected = np.zeros(self.number_of_states, dtype=bool)
        [index] = self.state_indices_of(values=np.array([value], dtype=float))
        if index >= 0:
            selected[index] = True
        return self.renormalized_to(selected=selected)

    def renormalized_to(self, *, selected: StateMask) -> LayerWithLogProbabilities:
        """
        :param selected: The states to keep.
        :return: The layer with the probability of every other state set to zero and
            renormalized, and the log-probability of the kept states under every node.
            A node without probability for the kept states keeps none and is removed by
            the prune pass.
        """
        with np.errstate(divide="ignore"):
            node_log_probabilities = np.log(
                self.table.probability_of_states(selected=selected)
            )
        return LayerWithLogProbabilities(
            layer=self.copy_with_table(
                table=self.table.restricted_to(selected=selected).normalized()
            ),
            log_probabilities=node_log_probabilities,
        )

    def normalize_own(self):
        self.table = self.table.normalized()

    def probabilities_of_node(self, *, node: int) -> MissingDict:
        """
        :param node: The index of a node.
        :return: The probability of every state with a non-zero probability.
        """
        indices, probabilities = self.table.probabilities_of_node(node=node)
        return MissingDict(
            float,
            {
                int(state): float(probability)
                for state, probability in zip(self.states[indices], probabilities)
            },
        )

    def copy_with_table(self, *, table: ProbabilityTable) -> Self:
        """
        :param table: The probability table of the new layer, over the nodes and the
            states of this one.
        :return: A layer over the same variables and states as this one with this table.
        """
        return dataclasses.replace(
            self, node_variables=self.node_variables.copy(), table=table
        )

    def stored_as(self, *, table_type: type[ProbabilityTable]) -> Self:
        """
        :param table_type: The type of table to store the probabilities in.
        :return: This layer with its probabilities stored in a table of that type.
        """
        return self.copy_with_table(table=table_type.from_table(table=self.table))

    @classmethod
    def from_distributions(
        cls,
        *,
        variable_index: int,
        distributions: list[DiscreteDistribution],
        table_type: type[ProbabilityTable] = DenseProbabilityTable,
    ) -> Self:
        """
        :param table_type: The type of table to store the probabilities in.
        """
        states, table = cls.parameters_of(
            distributions=distributions, table_type=table_type
        )
        return cls(
            node_variables=np.full(len(distributions), variable_index, dtype=np.int64),
            states=states,
            table=table,
        )

    @classmethod
    def parameters_of(
        cls,
        *,
        distributions: list[DiscreteDistribution],
        table_type: type[ProbabilityTable],
    ) -> tuple[States, ProbabilityTable]:
        """
        :param distributions: Distributions over the variable of this layer.
        :param table_type: The type of table to store the probabilities in.
        :return: The states that any of the distributions has, and the table of the
            probability of every state under every distribution.
        """
        probabilities_by_state = [
            cls.probabilities_by_state_of(distribution=distribution)
            for distribution in distributions
        ]
        states = np.array(
            sorted(
                {
                    state
                    for probabilities in probabilities_by_state
                    for state in probabilities
                }
            ),
            dtype=np.int64,
        )
        rows = np.concatenate(
            [
                np.full(len(probabilities), row, dtype=np.int64)
                for row, probabilities in enumerate(probabilities_by_state)
            ]
        )
        columns = np.searchsorted(
            states,
            np.array(
                [
                    state
                    for probabilities in probabilities_by_state
                    for state in probabilities
                ],
                dtype=np.int64,
            ),
        )
        values = np.array(
            [
                probability
                for probabilities in probabilities_by_state
                for probability in probabilities.values()
            ],
            dtype=float,
        )
        return states, table_type.from_entries(
            rows=rows,
            columns=columns,
            probabilities=values,
            shape=MatrixShape2D(
                number_of_rows=len(distributions), number_of_columns=len(states)
            ),
        )

    @classmethod
    def probabilities_by_state_of(
        cls, *, distribution: DiscreteDistribution
    ) -> dict[int, float]:
        """
        :param distribution: A distribution over the variable of this layer.
        :return: The probability of every state of the distribution, keyed by the state
            as this layer stores it.
        """
        return dict(distribution.probabilities)

    def select_nodes(self, *, mask: NodeMask) -> Self:
        return dataclasses.replace(
            self,
            node_variables=self.node_variables[mask],
            table=self.table.select_nodes(mask=mask),
        )

    @classmethod
    def concatenate(cls, *, layers: list[Self]) -> Self:
        """
        Like :meth:`LeafLayer.concatenate`; the result is over the states of any of the
        layers, a state a layer lacks having probability zero under its nodes, and is
        stored like the table of the first layer.
        """
        table_type = type(layers[0].table)
        states = np.unique(np.concatenate([layer.states for layer in layers]))
        return dataclasses.replace(
            layers[0],
            node_variables=np.concatenate([layer.node_variables for layer in layers]),
            states=states,
            table=table_type.concatenate(
                tables=[
                    table_type.from_table(table=layer.table_over(states=states))
                    for layer in layers
                ]
            ),
        )

    def table_over(self, *, states: States) -> ProbabilityTable:
        """
        :param states: Sorted states that include those of this layer.
        :return: The table of this layer over these states, a state this layer lacks
            having probability zero.
        """
        if np.array_equal(states, self.states):
            return self.table
        rows, columns, probabilities = self.table.entries()
        return type(self.table).from_entries(
            rows=rows,
            columns=np.searchsorted(states, self.states[columns]),
            probabilities=probabilities,
            shape=MatrixShape2D(
                number_of_rows=self.number_of_nodes, number_of_columns=len(states)
            ),
        )

    def has_equal_parameters(self, *, other: Self) -> bool:
        """
        Like :meth:`LeafLayer.has_equal_parameters`, but tables stored in different
        types count as different, whatever they hold.

        The states are compared too, since equal tables over different states are
        different distributions.
        """
        return (
            np.array_equal(self.states, other.states)
            and type(self.table) is type(other.table)
            and self.table.has_equal_probabilities(other=other.table)
        )

    def sample_of_nodes(
        self, *, nodes: NodeIndices, variables: SortedSet
    ) -> SampleColumn:
        """
        Like :meth:`UnivariateInputLayer.sample_of_nodes`, drawing the states from the
        :attr:`table`; a node without probability gives ``nan``.
        """
        indices = self.table.sample_state_indices(nodes=nodes)
        return np.where(
            indices >= 0, self.states[np.maximum(indices, 0)].astype(float), np.nan
        )


@dataclass(eq=False, repr=False, kw_only=True)
class SymbolicLayer(DiscreteLayer):
    """
    A layer of categorical distributions over one symbolic variable.

    The states are the positions of the domain elements.
    """

    def node_distribution(
        self, *, index: int, variable: Variable
    ) -> SymbolicDistribution:
        return SymbolicDistribution(
            variable=variable, probabilities=self.probabilities_of_node(node=index)
        )

    def selected_states(self, *, assignment: Set, variable: Variable) -> StateMask:
        """
        Like :meth:`DiscreteLayer.selected_states`; a state past the domain of the
        variable, which a layer over several variables pads, is never selected.
        """
        assigned = [
            simple_set.element_index
            for simple_set in variable.make_value(value=assignment).simple_sets
        ]
        return np.isin(self.states, assigned)


@dataclass(eq=False, repr=False, kw_only=True)
class IntegerLayer(DiscreteLayer):
    """
    A layer of distributions over one integer variable.
    """

    def node_distribution(
        self, *, index: int, variable: Variable
    ) -> IntegerDistribution:
        return IntegerDistribution(
            variable=variable, probabilities=self.probabilities_of_node(node=index)
        )

    def selected_states(self, *, assignment: Interval, variable: Variable) -> StateMask:
        return np.array(
            [state in assignment for state in self.states.tolist()], dtype=bool
        )

    @memoized
    def cumulative_distribution_of_nodes(
        self, *, events: SampleArray, cache: QueryCache | None = None
    ) -> SampleNodeValues:
        """
        Unlike :meth:`DiscreteLayer.cumulative_distribution_of_nodes`, integers are
        ordered: the result is the probability of the states up to every value.
        """
        if not self.is_over_one_variable:
            return self.namespace.concat(
                [
                    group.cumulative_distribution_of_nodes(events=events)
                    for group in self.groups_of_one_variable()
                ],
                axis=1,
            )
        reached = (
            self.float_column(values=self.column_of(events=events)) >= self.float_states
        )
        return self.table.dot(
            values=self.namespace.astype(reached, self.floating_point_type).T
        ).T

    def moment_of_nodes_own(
        self, *, order: int, center: float, variable: Variable
    ) -> NodeValues:
        """
        Like :meth:`~krrood.probabilistic_models.probabilistic_circuit.tensorized.input_
        layer.ba se.UnivariateInputLayer.moment_of_nodes_own`, as the expectation of the
        centered states under the table of every node.
        """
        return self.table.dot(values=(self.float_states - center) ** order)
