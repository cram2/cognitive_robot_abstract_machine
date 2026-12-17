"""
The probabilities of the states of the nodes of a discrete layer, stored densely or
sparsely.
"""

from __future__ import annotations

import dataclasses
import functools
from abc import ABC, abstractmethod
from dataclasses import dataclass

import array_api_compat
import numpy as np
from array_api_compat import array_namespace
from scipy.sparse import csc_array, csr_array, vstack
from typing_extensions import TYPE_CHECKING, Generic, Self, TypeVar

import krrood.adapters.sparse_array_json_serializer  # noqa: F401 registers the serializer of the stored csr_array
from krrood.probabilistic_models.probabilistic_circuit.tensorized.matrix_shape import (
    MatrixShape2D,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
    NodeIndices,
    NodeMask,
    NodeStateValues,
    NodeValues,
    LeafStateIndices,
    SampleNodeValues,
    StateIndices,
    StateMask,
    StateValues,
    TableEntryValues,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.entry_lookup import (
    EntryLookup,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    RowReduction,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.has_parameter_arrays import (
    HasParameterArrays,
)


StoredLogProbabilities = TypeVar("StoredLogProbabilities")
"""
The representation a probability table stores its log-probabilities in.
"""


class ProbabilityTable(HasParameterArrays, Generic[StoredLogProbabilities], ABC):
    """
    The probability of every state for every node of a discrete layer, a table of shape
    (#nodes, #states).

    A discrete layer answers every query through the operations of its table. A table is
    not changed after it was created; every operation that changes the probabilities
    returns a new table of the same type.
    """

    log_probabilities: StoredLogProbabilities
    """
    The log-probabilities of the table.

    Every type of table declares the representation it stores them in.
    """

    # %% construction

    @classmethod
    @abstractmethod
    def from_entries(
        cls,
        *,
        rows: NodeIndices,
        columns: StateIndices,
        probabilities: TableEntryValues,
        shape: MatrixShape2D,
    ) -> Self:
        """
        :param rows: The node of every entry.
        :param columns: The state of every entry.
        :param probabilities: The probability of every entry.
        :param shape: The number of nodes and the number of states.
        :return: The table that holds these entries and zero everywhere else.
        """
        raise NotImplementedError

    @abstractmethod
    def entries(
        self,
    ) -> tuple[NodeIndices, StateIndices, TableEntryValues]:
        """
        :return: The node, the state and the probability of every non-zero entry.
        """
        raise NotImplementedError

    @classmethod
    def from_table(cls, *, table: ProbabilityTable) -> Self:
        """
        :param table: A table of any type.
        :return: A table of this type with the same probabilities.
        """
        rows, columns, probabilities = table.entries()
        return cls.from_entries(
            rows=rows, columns=columns, probabilities=probabilities, shape=table.shape
        )

    # %% shape

    @property
    @abstractmethod
    def number_of_nodes(self) -> int:
        """
        :return: The number of nodes, the rows of the table.
        """
        raise NotImplementedError

    @property
    def trains_without_host_copies(self) -> bool:
        """
        :return: Whether looking up the log-probabilities of states during a training
            step copies nothing from the host to the device of the table.
        """
        return False

    @property
    @abstractmethod
    def number_of_states(self) -> int:
        """
        :return: The number of states, the columns of the table.
        """
        raise NotImplementedError

    @property
    def shape(self) -> MatrixShape2D:
        """
        :return: The number of nodes and of states.
        """
        return MatrixShape2D(
            number_of_rows=self.number_of_nodes, number_of_columns=self.number_of_states
        )

    @property
    def no_state_column(self) -> int:
        """
        :return: The column a value that is no state reads, of probability zero, after
            the columns of the states.
        """
        return self.number_of_states

    @property
    def unknown_value_column(self) -> int:
        """
        :return: The column an unknown value reads, of probability one, as integrating
            the variable out gives, after :attr:`no_state_column`.
        """
        return self.number_of_states + 1

    @property
    @abstractmethod
    def number_of_stored_entries(self) -> int:
        """
        :return: The number of probabilities this table stores.
        """
        raise NotImplementedError

    # %% queries

    @abstractmethod
    def log_probabilities_of_columns(
        self, *, columns: LeafStateIndices
    ) -> SampleNodeValues:
        """
        :param columns: The column every value reads for every node, shape (#values,),
            or for every value and node, shape (#values, #nodes): the index of its state,
            :attr:`no_state_column` or :attr:`unknown_value_column`.
        :return: The log-probability of every value under every node, with shape
            (#values, #nodes).
        """
        raise NotImplementedError

    def log_probabilities_of_groups(
        self, *, columns: LeafStateIndices
    ) -> SampleNodeValues:
        """
        :param columns: The column every value reads for every group of nodes, shape
            (#values, #groups), as :meth:`log_probabilities_of_columns` takes them; the
            groups are equally many nodes each, one group after another.
        :return: The log-probability of every value under every node, with shape
            (#values, #nodes).
        """
        return self.log_probabilities_of_columns(
            columns=array_namespace(columns).repeat(
                columns, self.number_of_nodes // columns.shape[1], axis=1
            )
        )

    def log_probabilities_of_all_columns(self) -> NodeStateValues | None:
        """
        :return: The log-probability of every column under every node, those of
            :attr:`no_state_column` and :attr:`unknown_value_column` last, ``None`` if
            this table does not hold them as one array.
        """
        return None

    @abstractmethod
    def probability_of_states(self, *, selected: StateMask) -> NodeValues:
        """
        :param selected: The states to sum over.
        :return: The probability of the selected states under every node.
        """
        raise NotImplementedError

    @abstractmethod
    def dot(self, *, values: StateValues) -> NodeValues:
        """
        :param values: The values of the states.
        :return: The product of the table with the values, the expectation of the
            values under every node, with shape (#nodes,), or (#nodes, k) for k
            values per state.
        """
        raise NotImplementedError

    @abstractmethod
    def probabilities_of_node(
        self, *, node: int
    ) -> tuple[StateIndices, TableEntryValues]:
        """
        :param node: The index of a node.
        :return: The states with a non-zero probability under the node, ascending, and
            their probabilities.
        """
        raise NotImplementedError

    @abstractmethod
    def dense_probabilities(self) -> NodeStateValues:
        """
        :return: The whole table as a dense array. Meant for small tables and tests.
        """
        raise NotImplementedError

    # %% new tables

    @abstractmethod
    def restricted_to(self, *, selected: StateMask) -> Self:
        """
        :param selected: The states to keep.
        :return: The table with the probability of every other state set to zero,
            without renormalizing.
        """
        raise NotImplementedError

    @abstractmethod
    def normalized(self) -> Self:
        """
        :return: The table with the probabilities of every node summing to one. A node
            without any probability keeps none.
        """
        raise NotImplementedError

    @abstractmethod
    def select_nodes(self, *, mask: NodeMask) -> Self:
        """
        :param mask: The nodes to keep.
        :return: The table of the kept nodes.
        """
        raise NotImplementedError

    @classmethod
    @abstractmethod
    def concatenate(cls, *, tables: list[Self]) -> Self:
        """
        :param tables: Tables with the same states.
        :return: One table with the nodes of all tables, in order.
        """
        raise NotImplementedError

    @abstractmethod
    def copy(self) -> Self:
        """
        :return: A table with the same probabilities that shares no array with this one.
        """
        raise NotImplementedError

    @abstractmethod
    def has_equal_probabilities(self, *, other: Self) -> bool:
        """
        :param other: A table of the same type and shape.
        :return: Whether both tables hold the same probabilities.
        """
        raise NotImplementedError

    # %% sampling

    def cumulative_distribution_of_entries(
        self,
    ) -> tuple[NodeIndices, StateIndices, TableEntryValues]:
        """
        :return: The node and the state of every non-zero entry, sorted by node and then
            by state, and the probability of the node for all states up to and including
            the state of the entry, divided by the total probability of the node.
        """
        rows, columns, probabilities = self.entries()
        if len(rows) == 0:
            return rows, columns, np.zeros(0)
        cumulative = np.cumsum(probabilities)
        first_of_row = np.r_[True, rows[1:] != rows[:-1]]
        # the first entry of the row of every entry, carried forward over the row
        start_of_row = np.maximum.accumulate(
            np.where(first_of_row, np.arange(len(rows)), 0)
        )
        cumulative_within_row = cumulative - (cumulative - probabilities)[start_of_row]
        totals = np.bincount(
            rows, weights=probabilities, minlength=self.number_of_nodes
        )
        return rows, columns, cumulative_within_row / totals[rows]

    def sample_state_indices(self, *, nodes: NodeIndices) -> StateIndices:
        """
        Draw one state per entry of ``nodes`` from the node of the entry, all at once.

        Every row is turned into its cumulative distribution shifted by its node index,
        so that all rows form one ascending sequence; a uniform number plus the node
        index then finds the drawn state of that node with one search.

        :param nodes: The node to draw each state from.
        :return: The drawn state index per entry, ``-1`` for a node without mass.
        """
        nodes = np.asarray(nodes, dtype=np.int64)
        rows, columns, cumulative = self.cumulative_distribution_of_entries()
        if len(rows) == 0:
            return np.full(len(nodes), -1)
        shifted_cumulative = cumulative + rows
        # the last entry of every row reaches its end exactly, whatever the rounding
        last_of_row = np.r_[rows[1:] != rows[:-1], True]
        shifted_cumulative[last_of_row] = rows[last_of_row] + 1.0

        targets = nodes + np.random.uniform(0.0, 1.0, len(nodes))
        entry = np.searchsorted(shifted_cumulative, targets, side="right")
        # rounding must not carry a draw into the next row
        last_entry_of_node = np.searchsorted(rows, nodes, side="right") - 1
        entry = np.minimum(entry, last_entry_of_node)
        has_mass = np.bincount(rows, minlength=self.number_of_nodes)[nodes] > 0
        return np.where(has_mass, columns[np.maximum(entry, 0)], -1)


@dataclass(eq=False, kw_only=True)
class DenseProbabilityTable(ProbabilityTable[NodeStateValues]):
    """
    A probability table stored as one dense array of log-probabilities.

    A likelihood is a single gather from the array, so this is the fastest table for
    looking up the probabilities of events. Use it when the variable has few states or
    the nodes have most of them.
    """

    log_probabilities: NodeStateValues
    """
    The log-probability of every state for every node, ``-inf`` for probability zero.
    """

    @property
    def parameters(self) -> list[BackendArray]:
        return [self.log_probabilities]

    def copy_with_parameters(self, *, parameters: list[BackendArray]) -> Self:
        (log_probabilities,) = parameters
        return dataclasses.replace(self, log_probabilities=log_probabilities)

    def projected_parameters(
        self, *, parameters: list[BackendArray]
    ) -> list[BackendArray]:
        """
        :param parameters: Log-probabilities in the shape of :attr:`log_probabilities`.
        :return: The log-probabilities normalized per node. A node whose
            log-probabilities are all ``-inf`` has nothing to normalize and keeps them.
        """
        (log_probabilities,) = parameters
        namespace = self.namespace
        normalization = namespace.expand_dims(
            RowReduction.LOG_SUM_EXP.reduce_last_axis(
                namespace=namespace, values=log_probabilities
            ),
            axis=1,
        )
        return [
            namespace.where(
                namespace.isfinite(normalization),
                log_probabilities - normalization,
                log_probabilities,
            )
        ]

    @property
    def normalized_probabilities(self) -> NodeStateValues:
        """
        :return: The probability of every state for every node, normalized per node.
        """
        (normalized,) = self.projected_parameters(parameters=[self.log_probabilities])
        return self.namespace.where(
            self.namespace.isfinite(normalized), self.namespace.exp(normalized), 0.0
        )

    @classmethod
    def from_entries(
        cls,
        *,
        rows: NodeIndices,
        columns: StateIndices,
        probabilities: TableEntryValues,
        shape: MatrixShape2D,
    ) -> Self:
        dense = np.zeros(shape.to_tuple())
        dense[rows, columns] = probabilities
        with np.errstate(divide="ignore"):
            return cls(log_probabilities=np.log(dense))

    def entries(self) -> tuple[NodeIndices, StateIndices, TableEntryValues]:
        rows, columns = np.nonzero(np.isfinite(self.log_probabilities))
        return rows, columns, np.exp(self.log_probabilities[rows, columns])

    @property
    def number_of_nodes(self) -> int:
        return self.log_probabilities.shape[0]

    @property
    def number_of_states(self) -> int:
        return self.log_probabilities.shape[1]

    @property
    def trains_without_host_copies(self) -> bool:
        """
        :attr:`ProbabilityTable.trains_without_host_copies` for dense tables, which do.
        """
        return True

    @property
    def number_of_stored_entries(self) -> int:
        return int(array_api_compat.size(self.log_probabilities))

    def log_probabilities_of_columns(
        self, *, columns: LeafStateIndices
    ) -> SampleNodeValues:
        padded = self.log_probabilities_of_all_columns()
        if columns.ndim == 1:
            return self.namespace.take(padded, columns, axis=1).T
        return EntryLookup.from_arrays(arrays=[padded]).entries_at_rows(
            matrix=padded.T, rows=columns
        )

    def log_probabilities_of_groups(
        self, *, columns: LeafStateIndices
    ) -> SampleNodeValues:
        """
        :meth:`ProbabilityTable.log_probabilities_of_groups`, which copies the log-
        probabilities of a column under the nodes of a group as one slice.
        """
        namespace = self.namespace
        number_of_groups = columns.shape[1]
        nodes_per_group = self.number_of_nodes // number_of_groups
        number_of_columns = self.unknown_value_column + 1
        slices = namespace.reshape(
            namespace.permute_dims(
                namespace.reshape(
                    self.log_probabilities_of_all_columns(),
                    (number_of_groups, nodes_per_group, number_of_columns),
                ),
                (0, 2, 1),
            ),
            (number_of_groups * number_of_columns, nodes_per_group),
        )
        first_slices = (
            namespace.arange(number_of_groups, device=self.device) * number_of_columns
        )
        return namespace.reshape(
            namespace.take(
                slices, namespace.reshape(columns + first_slices, (-1,)), axis=0
            ),
            (columns.shape[0], self.number_of_nodes),
        )

    def log_probabilities_of_all_columns(self) -> NodeStateValues:
        """
        :return: The log-probability of every column under every node, those of
            :attr:`no_state_column` and :attr:`unknown_value_column` last, normalized
            per node, so that their gradient lowers the other states of a node wherever
            it raises one.
        """
        (normalized,) = self.projected_parameters(parameters=[self.log_probabilities])
        dtype = self.log_probabilities.dtype
        shape = (self.number_of_nodes, 1)
        return self.namespace.concat(
            [
                normalized,
                self.namespace.full(shape, -np.inf, dtype=dtype, device=self.device),
                self.namespace.zeros(shape, dtype=dtype, device=self.device),
            ],
            axis=1,
        )

    def probability_of_states(self, *, selected: StateMask) -> NodeValues:
        columns = self.namespace.asarray(np.flatnonzero(selected), device=self.device)
        return self.namespace.sum(
            self.namespace.exp(
                self.namespace.take(self.log_probabilities, columns, axis=1)
            ),
            axis=1,
        )

    def dot(self, *, values: StateValues) -> NodeValues:
        return self.namespace.matmul(
            self.namespace.exp(self.log_probabilities),
            self.namespace.asarray(values, device=self.device),
        )

    def probabilities_of_node(
        self, *, node: int
    ) -> tuple[StateIndices, TableEntryValues]:
        [states] = np.nonzero(np.isfinite(self.log_probabilities[node]))
        return states, np.exp(self.log_probabilities[node, states])

    def dense_probabilities(self) -> NodeStateValues:
        return np.exp(self.log_probabilities)

    def restricted_to(self, *, selected: StateMask) -> Self:
        return self.__class__(
            log_probabilities=np.where(selected, self.log_probabilities, -np.inf)
        )

    def normalized(self) -> Self:
        # divide in linear space, like the scalar distributions do, so that both agree
        # to the last digit
        probabilities = np.exp(self.log_probabilities)
        totals = probabilities.sum(axis=1, keepdims=True)
        normalized = np.divide(
            probabilities,
            totals,
            out=np.zeros_like(probabilities),
            where=totals > 0,
        )
        with np.errstate(divide="ignore"):
            return self.__class__(log_probabilities=np.log(normalized))

    def select_nodes(self, *, mask: NodeMask) -> Self:
        return self.__class__(log_probabilities=self.log_probabilities[mask])

    @classmethod
    def concatenate(cls, *, tables: list[Self]) -> Self:
        return cls(
            log_probabilities=np.concatenate(
                [table.log_probabilities for table in tables]
            )
        )

    def copy(self) -> Self:
        return self.__class__(log_probabilities=self.log_probabilities.copy())

    def has_equal_probabilities(self, *, other: Self) -> bool:
        return np.array_equal(self.log_probabilities, other.log_probabilities)


@dataclass(eq=False, kw_only=True)
class SparseProbabilityTable(ProbabilityTable[csr_array]):
    """
    A probability table that stores only the non-zero probabilities, row by row.

    Operations over whole rows cost the number of stored entries instead of the size of
    the table. A likelihood densifies only the columns of the states that the events
    contain. Use it when the variable has many states and every node only a few of them,
    as in the leaves of a joint probability tree over an integer variable with a wide
    range.
    """

    log_probabilities: csr_array
    """
    The log-probability of every state with a non-zero probability, for every node.

    A state that is not stored has probability zero. A stored zero is the log-
    probability of a state with probability one.
    """

    @property
    def parameters(self) -> list[BackendArray]:
        """
        :return: The stored log-probabilities. They are always numpy arrays, since the
            table is a scipy sparse array.
        """
        return [self.log_probabilities.data]

    def copy_with_parameters(self, *, parameters: list[BackendArray]) -> Self:
        """
        :meth:`HasParameterArrays.copy_with_parameters` that copies the values of the
        parameters to the host, since the table is a scipy sparse array.
        """
        (log_probabilities,) = parameters
        table = self.log_probabilities.copy()
        table.data = self.host_copy(array=log_probabilities)
        return dataclasses.replace(self, log_probabilities=table)

    @classmethod
    def from_entries(
        cls,
        *,
        rows: NodeIndices,
        columns: StateIndices,
        probabilities: TableEntryValues,
        shape: MatrixShape2D,
    ) -> Self:
        stored = probabilities > 0
        table = csr_array(
            (probabilities[stored], (rows[stored], columns[stored])),
            shape=shape.to_tuple(),
        )
        table.sum_duplicates()
        table.sort_indices()
        return cls(
            log_probabilities=csr_array(
                (np.log(table.data), table.indices, table.indptr), shape.to_tuple()
            )
        )

    def entries(self) -> tuple[NodeIndices, StateIndices, TableEntryValues]:
        return (
            self.rows_of_entries,
            self.probabilities.indices.astype(np.int64),
            self.probabilities.data,
        )

    @functools.cached_property
    def probabilities(self) -> csr_array:
        """
        :return: The probability of every stored state, in linear space.
        """
        return csr_array(
            (
                np.exp(self.log_probabilities.data),
                self.log_probabilities.indices,
                self.log_probabilities.indptr,
            ),
            self.log_probabilities.shape,
        )

    @functools.cached_property
    def rows_of_entries(self) -> NodeIndices:
        """
        :return: The row of every stored entry.
        """
        return np.repeat(
            np.arange(self.number_of_nodes), np.diff(self.log_probabilities.indptr)
        )

    @functools.cached_property
    def by_column(self) -> csc_array:
        """
        :return: The table stored column by column, for looking up states.
        """
        return csc_array(self.probabilities)

    @property
    def number_of_nodes(self) -> int:
        return self.log_probabilities.shape[0]

    @property
    def number_of_states(self) -> int:
        return self.log_probabilities.shape[1]

    @property
    def number_of_stored_entries(self) -> int:
        return int(self.log_probabilities.nnz)

    def log_probabilities_of_columns(
        self, *, columns: LeafStateIndices
    ) -> SampleNodeValues:
        known = columns < self.number_of_states
        if columns.ndim == 2:
            nodes = np.broadcast_to(np.arange(self.number_of_nodes), columns.shape)
            probabilities = np.zeros(columns.shape)
            probabilities[known] = np.asarray(
                self.probabilities[nodes[known], columns[known]]
            ).ravel()
            probabilities[columns == self.unknown_value_column] = 1.0
            with np.errstate(divide="ignore"):
                return np.log(probabilities)
        result = np.full((len(columns), self.number_of_nodes), -np.inf)
        result[columns == self.unknown_value_column] = 0.0
        if known.any():
            # densify only the columns of the states that occur, once per state
            states, positions = np.unique(columns[known], return_inverse=True)
            with np.errstate(divide="ignore"):
                densified = np.log(self.by_column[:, states].toarray())
            result[known] = densified[:, positions].T
        return result

    def probability_of_states(self, *, selected: StateMask) -> NodeValues:
        rows, columns, probabilities = self.entries()
        return np.bincount(
            rows,
            weights=probabilities * selected[columns],
            minlength=self.number_of_nodes,
        )

    def dot(self, *, values: StateValues) -> NodeValues:
        return self.probabilities @ values

    def probabilities_of_node(
        self, *, node: int
    ) -> tuple[StateIndices, TableEntryValues]:
        start, end = self.probabilities.indptr[node : node + 2]
        return (
            self.probabilities.indices[start:end].astype(np.int64),
            self.probabilities.data[start:end].copy(),
        )

    def dense_probabilities(self) -> NodeStateValues:
        return self.probabilities.toarray()

    def restricted_to(self, *, selected: StateMask) -> Self:
        rows, columns, probabilities = self.entries()
        kept = selected[columns]
        return self.from_entries(
            rows=rows[kept],
            columns=columns[kept],
            probabilities=probabilities[kept],
            shape=self.shape,
        )

    def normalized(self) -> Self:
        rows, columns, probabilities = self.entries()
        totals = np.bincount(
            rows, weights=probabilities, minlength=self.number_of_nodes
        )
        return self.from_entries(
            rows=rows,
            columns=columns,
            probabilities=probabilities / totals[rows],
            shape=self.shape,
        )

    def select_nodes(self, *, mask: NodeMask) -> Self:
        return self.__class__(
            log_probabilities=csr_array(self.log_probabilities[np.flatnonzero(mask)])
        )

    @classmethod
    def concatenate(cls, *, tables: list[Self]) -> Self:
        return cls(
            log_probabilities=csr_array(
                vstack([table.log_probabilities for table in tables])
            )
        )

    def copy(self) -> Self:
        return self.__class__(log_probabilities=self.log_probabilities.copy())

    def has_equal_probabilities(self, *, other: Self) -> bool:
        return (self.log_probabilities != other.log_probabilities).nnz == 0
