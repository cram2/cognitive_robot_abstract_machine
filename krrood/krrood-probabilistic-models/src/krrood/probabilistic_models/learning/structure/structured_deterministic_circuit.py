"""
Smooth, deterministic and structured-decomposable circuits under structure learning:

the supports of their units, the rows that flow through their sum units, and the
estimation of their parameters from those rows.
"""

from __future__ import annotations

# %% imports
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import rustworkx as rx
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from typing_extensions import Generic, Iterable, TypeVar

from krrood.probabilistic_models.learning.structure.hidden_chow_liu_tree.hidden_chow_liu_tree import (
    ChowLiuTree,
)
from krrood.probabilistic_models.learning.structure.variable_states import (
    VariableStates,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
    Unit,
    leaf,
)

NodeType = TypeVar("NodeType")


# %% distinct rows


@dataclass(kw_only=True)
class DistinctStates:
    """
    The distinct rows of states of some rows, with how many of those rows each stands
    for, so that a deterministic circuit routes every distinct row once.
    """

    states_by_column: npt.NDArray[np.int64]
    """
    The state of every variable in every distinct row, one row of the array per column
    of the data.
    """

    row_counts: npt.NDArray[np.int64]
    """
    The number of rows every distinct row stands for.
    """

    @classmethod
    def from_states(cls, *, states: npt.NDArray[np.int64]) -> DistinctStates:
        """
        :param states: The state of every variable in every row, by column.
        :return: The distinct rows of the states, in an unspecified order.
        """
        states_by_column = states.T
        keys = cls.packed_keys(states_by_column=states_by_column)
        order = np.lexsort(keys[::-1])
        sorted_keys = keys[:, order]
        first_of_run = np.flatnonzero(
            np.concatenate(
                [[True], np.any(sorted_keys[:, 1:] != sorted_keys[:, :-1], axis=0)]
            )
        )
        return cls(
            states_by_column=states_by_column.take(order[first_of_run], axis=1),
            row_counts=np.diff(np.append(first_of_run, len(order))),
        )

    @staticmethod
    def packed_keys(
        *, states_by_column: npt.NDArray[np.int64]
    ) -> npt.NDArray[np.uint64]:
        """
        :param states_by_column: The state of every variable in every row, one row of
            the array per column of the data.
        :return: Words that hold the states of every row bit by bit, one row of the
            array per word, equal for two rows exactly when their states are.
        """
        words = []
        word = np.zeros(states_by_column.shape[1], dtype=np.uint64)
        used_bits = 0
        for column in states_by_column:
            width = max(int(column.max(initial=0)), 1).bit_length()
            if used_bits + width > 64:
                words.append(word)
                word = np.zeros_like(word)
                used_bits = 0
            word |= column.astype(np.uint64) << np.uint64(used_bits)
            used_bits += width
        return np.stack(words + [word])

    @property
    def number_of_rows(self) -> int:
        """
        :return: The number of rows the distinct rows stand for.
        """
        return int(self.row_counts.sum())

    def states_of_rows(
        self, *, distinct_rows: npt.NDArray[np.int64], columns: list[int]
    ) -> npt.NDArray[np.int64]:
        """
        :param distinct_rows: Indices of distinct rows.
        :param columns: Columns of the data.
        :return: The states of the columns in the distinct rows, one row of the array
            per distinct row.
        """
        return self.states_by_column[columns].take(distinct_rows, axis=1).T


# %% supports


@dataclass(kw_only=True)
class CubeSupport:
    """
    The support of a unit of a deterministic circuit: the assignments of its scope in
    which every variable takes one of its allowed states.
    """

    scope: frozenset[int]
    """
    The columns of the variables the unit is defined over.
    """

    allowed_states: dict[int, npt.NDArray[np.bool_]] = field(default_factory=dict)
    """
    The states a variable of the scope may take, by column, for the variables that may
    not take every state of their domain.
    """

    @classmethod
    def product_support(cls, *, supports: list[CubeSupport]) -> CubeSupport:
        """
        :param supports: The supports of factors over disjoint scopes.
        :return: The support of their product.
        """
        return cls(
            scope=frozenset().union(*(support.scope for support in supports)),
            allowed_states={
                column: allowed
                for support in supports
                for column, allowed in support.allowed_states.items()
            },
        )

    @classmethod
    def union_support(cls, *, supports: list[CubeSupport]) -> CubeSupport:
        """
        :param supports: The supports of the children of a sum unit, over one scope,
            whose union is a cube.
        :return: The support of the sum unit.
        """
        restricted_in_every_child = set.intersection(
            *(set(support.allowed_states) for support in supports)
        )
        allowed_states = {
            column: np.logical_or.reduce(
                [support.allowed_states[column] for support in supports]
            )
            for column in restricted_in_every_child
        }
        return cls(
            scope=supports[0].scope,
            allowed_states={
                column: allowed
                for column, allowed in allowed_states.items()
                if not allowed.all()
            },
        )

    def contains(
        self, *, states_by_column: npt.NDArray[np.int64], rows: npt.NDArray[np.int64]
    ) -> npt.NDArray[np.bool_]:
        """
        :param states_by_column: The state of every variable in every row, one row of
            the array per column of the data.
        :param rows: The rows to test.
        :return: Whether each of the rows lies in the support.
        """
        result = np.ones(len(rows), dtype=bool)
        for column, allowed in self.allowed_states.items():
            result &= allowed.take(states_by_column[column].take(rows))
        return result

    def extra_restrictions(self, *, enclosing: CubeSupport) -> CubeSupport:
        """
        :param enclosing: A support that holds this one.
        :return: The restrictions of this support that the enclosing support does not
            impose already, so a row of the enclosing support lies in this support
            exactly when it lies in the result.
        """
        return CubeSupport(
            scope=self.scope,
            allowed_states={
                column: allowed
                for column, allowed in self.allowed_states.items()
                if column not in enclosing.allowed_states
                or not np.array_equal(allowed, enclosing.allowed_states[column])
            },
        )

    def allows(self, *, column: int, state: int) -> bool:
        """
        :param column: The column of a variable of the scope.
        :param state: A state of that variable.
        :return: Whether the support holds an assignment with that state.
        """
        return column not in self.allowed_states or bool(
            self.allowed_states[column][state]
        )

    def possible_states(self, *, column: int, number_of_states: int) -> list[int]:
        """
        :param column: The column of a variable of the scope.
        :param number_of_states: The number of states of that variable.
        :return: The states the variable may take in the support.
        """
        if column not in self.allowed_states:
            return list(range(number_of_states))
        return np.flatnonzero(self.allowed_states[column]).tolist()


# %% counts of rows


@dataclass(kw_only=True)
class ChildCounts:
    """
    The number of rows a sum unit sends to each of its children, every distinct row
    counted as often as it occurs.
    """

    number_of_rows: list[int]
    """
    The number of rows of every child, in the order of the children.
    """

    @property
    def total(self) -> int:
        """
        :return: The number of rows entering the sum unit.
        """
        return sum(self.number_of_rows)

    def __add__(self, other: ChildCounts) -> ChildCounts:
        """
        :param other: The counts of further rows over the same children.
        :return: The counts of the rows of both.
        """
        return ChildCounts(
            number_of_rows=[
                first + second
                for first, second in zip(self.number_of_rows, other.number_of_rows)
            ]
        )

    def log_weights(self, *, pseudocount: float) -> list[float]:
        """
        :param pseudocount: The count added to every child.
        :return: The logarithm of the maximum likelihood weight of every child, its
            count with the pseudocount added over their sum; uniform if that sum is
            zero.
        """
        smoothed = [count + pseudocount for count in self.number_of_rows]
        total = sum(smoothed)
        if total == 0:
            return [-math.log(len(smoothed))] * len(smoothed)
        log_total = math.log(total)
        return [
            math.log(count) - log_total if count > 0 else -math.inf
            for count in smoothed
        ]

    def log_likelihood(self, *, pseudocount: float) -> float:
        """
        :param pseudocount: The count added to every child when the weights are
            estimated.
        :return: The summed log-likelihood contribution of the rows at the sum unit, by
            the weights of :meth:`log_weights`.
        """
        total = self.total
        if total == 0:
            return 0.0
        log_total = math.log(total + pseudocount * len(self.number_of_rows))
        return sum(
            count * (math.log(count + pseudocount) - log_total)
            for count in self.number_of_rows
            if count
        )


# %% routing rows


@dataclass(kw_only=True)
class TopDownRowRouting(Generic[NodeType], SubClassSafeGeneric, ABC):
    """
    Routes distinct rows from a root down a directed acyclic structure: every node
    receives the rows its parents pass it and passes each of its children the rows the
    child holds.
    """

    @abstractmethod
    def nodes_top_down(self, *, root: NodeType) -> Iterable[NodeType]:
        """
        :param root: The node the rows enter.
        :return: The nodes below the root that receive rows, the root first and every
            node after its parents.
        """

    @abstractmethod
    def rows_of_children(
        self, *, node: NodeType, rows: npt.NDArray[np.int64]
    ) -> list[npt.NDArray[np.int64]]:
        """
        :param node: A node.
        :param rows: The distinct rows that enter it, sorted.
        :return: The sorted rows it passes to every child, in the order of its children.
        """

    @abstractmethod
    def receivers(self, *, node: NodeType) -> list[list[NodeType]]:
        """
        :param node: A node.
        :return: For every child, in their order, the nodes that the rows passed to the
            child enter.
        """

    def routed_rows(
        self, *, root: NodeType, rows: npt.NDArray[np.int64]
    ) -> dict[NodeType, list[npt.NDArray[np.int64]]]:
        """
        :param root: The node the rows enter.
        :param rows: The distinct rows, sorted.
        :return: The rows every node passes to each of its children, in the order of
            :meth:`nodes_top_down`.
        """
        rows_entering: dict[NodeType, list[npt.NDArray[np.int64]]] = {root: [rows]}
        result = {}
        for node in self.nodes_top_down(root=root):
            parts = rows_entering.pop(node)
            entering = parts[0] if len(parts) == 1 else np.sort(np.concatenate(parts))
            rows_of_children = self.rows_of_children(node=node, rows=entering)
            for child_rows, receivers in zip(
                rows_of_children, self.receivers(node=node)
            ):
                for receiver in receivers:
                    rows_entering.setdefault(receiver, []).append(child_rows)
            result[node] = rows_of_children
        return result


@dataclass(kw_only=True)
class CircuitRowRouting(TopDownRowRouting[Unit]):
    """
    Routes rows through the inner units of a structured deterministic circuit, every sum
    unit passing each row to the one child whose support holds it.
    """

    structure: StructuredDeterministicCircuit
    """
    The circuit.
    """

    states_by_column: npt.NDArray[np.int64]
    """
    The state of every variable in every row, one row of the array per column.
    """

    def nodes_top_down(self, *, root: Unit) -> Iterable[Unit]:
        graph = self.structure.circuit.graph
        for index in rx.topological_sort(graph):
            unit = graph[index]
            if not unit.is_leaf:
                yield unit

    def rows_of_children(
        self, *, node: Unit, rows: npt.NDArray[np.int64]
    ) -> list[npt.NDArray[np.int64]]:
        if isinstance(node, SumUnit):
            return self.structure.rows_of_children(
                sum_unit=node, states_by_column=self.states_by_column, rows=rows
            )
        return [rows] * len(node.subcircuits)

    def receivers(self, *, node: Unit) -> list[list[Unit]]:
        return [[] if child.is_leaf else [child] for child in node.subcircuits]


# %% flows


@dataclass(kw_only=True, frozen=True, eq=False)
class SumEdge:
    """
    An edge from a sum unit to one of its children, equal to another edge exactly when
    both join the same unit objects.
    """

    sum_unit: SumUnit
    """
    The sum unit.
    """

    child: Unit
    """
    The child.
    """

    def __eq__(self, other: object) -> bool:
        """
        :param other: Any object.
        :return: Whether the other object is an edge between the same unit objects.
        """
        return (
            isinstance(other, SumEdge)
            and self.sum_unit is other.sum_unit
            and self.child is other.child
        )

    def __hash__(self) -> int:
        """
        :return: A hash of the identities of the units, which stays the same when they
            are removed from their circuit.
        """
        return hash((id(self.sum_unit), id(self.child)))


@dataclass(kw_only=True)
class Flows:
    """
    The distinct rows that flow through every edge of a sum unit of a deterministic
    circuit, each row through the one child whose support holds it.
    """

    states: DistinctStates
    """
    The distinct rows that flow.
    """

    rows_of_edges: dict[SumEdge, npt.NDArray[np.int64]]
    """
    The distinct rows that flow through every edge of a sum unit, sorted.
    """

    counts_of_edges: dict[SumEdge, int]
    """
    The number of rows that flow through every edge of a sum unit, every distinct row
    counted as often as it occurs.
    """

    def child_counts(self, *, sum_unit: SumUnit) -> ChildCounts:
        """
        :param sum_unit: A sum unit the rows flow through.
        :return: The number of rows flowing to every child.
        """
        return ChildCounts(
            number_of_rows=[
                self.counts_of_edges[SumEdge(sum_unit=sum_unit, child=child)]
                for child in sum_unit.subcircuits
            ]
        )

    def rows_through(
        self, *, edge: SumEdge, rows: npt.NDArray[np.int64]
    ) -> npt.NDArray[np.int64]:
        """
        :param edge: An edge of a sum unit.
        :param rows: Distinct rows, sorted.
        :return: The given rows that flow through the edge, sorted.
        """
        edge_rows = self.rows_of_edges[edge]
        if len(edge_rows) == 0:
            return edge_rows
        positions = np.minimum(np.searchsorted(edge_rows, rows), len(edge_rows) - 1)
        return rows[edge_rows.take(positions) == rows]

    def set_rows(self, *, edge: SumEdge, rows: npt.NDArray[np.int64]) -> None:
        """
        :param edge: An edge of a sum unit.
        :param rows: The distinct rows that flow through it from now on, sorted.
        """
        self.rows_of_edges[edge] = rows
        self.counts_of_edges[edge] = int(self.states.row_counts.take(rows).sum())

    def remove_edge(self, *, edge: SumEdge) -> None:
        """
        :param edge: An edge that no longer exists.
        """
        del self.rows_of_edges[edge]
        del self.counts_of_edges[edge]

    def forget_removed_units(self) -> None:
        """
        Remove the edges of sum units that have been removed from their circuit.
        """
        for edge in [
            edge for edge in self.rows_of_edges if edge.sum_unit.index is None
        ]:
            self.remove_edge(edge=edge)

    def log_likelihood(self) -> float:
        """
        :return: The summed log-likelihood of the rows, the logarithm of the weight of
            every edge times the number of rows flowing through it.
        """
        return float(
            sum(
                count
                * edge.sum_unit.probabilistic_circuit.graph.get_edge_data(
                    edge.sum_unit.index, edge.child.index
                )
                for edge, count in self.counts_of_edges.items()
                if count
            )
        )


# %% deterministic circuit under construction


@dataclass(kw_only=True)
class StructuredDeterministicCircuit:
    """
    A smooth, deterministic and structured-decomposable circuit whose leaves are zero
    outside one state of their variable, with the support of every unit.
    """

    variable_states: list[VariableStates]
    """
    The states of every variable, one per column of the rows.
    """

    circuit: ProbabilisticCircuit = field(default_factory=ProbabilisticCircuit)
    """
    The circuit.
    """

    supports: dict[int, CubeSupport] = field(default_factory=dict)
    """
    The support of every unit, by the index of the unit.
    """

    leaves: dict[tuple[int, int], Unit] = field(default_factory=dict)
    """
    The leaf of every state of every variable, by column and state.
    """

    @classmethod
    def from_chow_liu_tree(
        cls, *, tree: ChowLiuTree, variable_states: list[VariableStates]
    ) -> StructuredDeterministicCircuit:
        """
        :param tree: A Chow-Liu tree over the variables.
        :param variable_states: The states of every variable, one per column.
        :return: The circuit of the tree: per variable and state of its parent, a sum
            over the variable's states, each the product of the state's leaf and the
            sums of the variable's children given that state.
        """
        result = cls(variable_states=variable_states)
        sums_given_parent_state: dict[int, list[SumUnit]] = {}
        for column in tree.order[::-1].tolist():
            children_sums = [
                sums_given_parent_state.pop(child)
                for child in np.flatnonzero(tree.parents == column).tolist()
            ]
            products = [
                result.new_product(
                    children=[result.leaf(column=column, state=state)]
                    + [sums[state] for sums in children_sums]
                )
                for state in range(variable_states[column].number_of_states)
            ]
            parent = int(tree.parents[column])
            parent_states = (
                1 if parent < 0 else variable_states[parent].number_of_states
            )
            sums_given_parent_state[column] = [
                result.new_sum(
                    log_weighted_children=[(0.0, child) for child in products]
                )
                for _ in range(parent_states)
            ]
        return result

    # %% units

    def leaf(self, *, column: int, state: int) -> Unit:
        """
        :param column: The column of a variable.
        :param state: A state of that variable.
        :return: The leaf of the state, zero outside it.
        """
        key = (column, state)
        if key in self.leaves:
            return self.leaves[key]
        states = self.variable_states[column]
        unit = leaf(states.leaf_distribution(state=state), self.circuit)
        allowed = np.zeros(states.number_of_states, dtype=bool)
        allowed[state] = True
        self.supports[unit.index] = CubeSupport(
            scope=frozenset([column]), allowed_states={column: allowed}
        )
        self.leaves[key] = unit
        return unit

    def new_product(self, *, children: list[Unit]) -> ProductUnit:
        """
        :param children: Units over disjoint scopes.
        :return: A new product unit of them.
        """
        unit = ProductUnit(probabilistic_circuit=self.circuit)
        for child in children:
            unit.add_subcircuit(subcircuit=child)
        self.supports[unit.index] = CubeSupport.product_support(
            supports=[self.supports[child.index] for child in children]
        )
        return unit

    def new_sum(self, *, log_weighted_children: list[tuple[float, Unit]]) -> SumUnit:
        """
        :param log_weighted_children: Units over one scope with disjoint supports whose
            union is a cube, each with the logarithm of its weight.
        :return: A new sum unit of them.
        """
        unit = SumUnit(probabilistic_circuit=self.circuit)
        for log_weight, child in log_weighted_children:
            unit.add_subcircuit(subcircuit=child, log_weight=log_weight)
        self.supports[unit.index] = CubeSupport.union_support(
            supports=[self.supports[child.index] for _, child in log_weighted_children]
        )
        return unit

    # %% flows and parameters

    def flows(self, *, states: DistinctStates) -> Flows:
        """
        :param states: The distinct rows.
        :return: The rows flowing through every edge of a sum unit, all of them
            entering at the root.
        """
        routed = CircuitRowRouting(
            structure=self, states_by_column=states.states_by_column
        ).routed_rows(root=self.circuit.root, rows=np.arange(len(states.row_counts)))
        rows_of_edges = {
            SumEdge(sum_unit=unit, child=child): child_rows
            for unit, rows_of_children in routed.items()
            if isinstance(unit, SumUnit)
            for child, child_rows in zip(unit.subcircuits, rows_of_children)
        }
        return Flows(
            states=states,
            rows_of_edges=rows_of_edges,
            counts_of_edges={
                edge: int(states.row_counts.take(rows).sum())
                for edge, rows in rows_of_edges.items()
            },
        )

    def rows_of_children(
        self,
        *,
        sum_unit: SumUnit,
        states_by_column: npt.NDArray[np.int64],
        rows: npt.NDArray[np.int64],
    ) -> list[npt.NDArray[np.int64]]:
        """
        :param sum_unit: A sum unit.
        :param states_by_column: The state of every variable in every row, one row of
            the array per column of the data.
        :param rows: Rows in the support of the sum unit.
        :return: The rows in the support of every child, in their order in the given
            rows; the children partition the support of the sum unit, so the last child
            holds every row left.
        """
        if len(sum_unit.subcircuits) == 1:
            return [rows]
        enclosing = self.supports[sum_unit.index]
        restrictions = [
            self.supports[child.index].extra_restrictions(enclosing=enclosing)
            for child in sum_unit.subcircuits
        ]
        restricted_columns = {
            column
            for restriction in restrictions
            for column in restriction.allowed_states
        }
        if len(restricted_columns) == 1:
            [column] = restricted_columns
            return self.rows_by_state(
                restrictions=restrictions,
                column=column,
                states_by_column=states_by_column,
                rows=rows,
            )
        result = []
        remaining = rows
        for restriction in restrictions[:-1]:
            inside = restriction.contains(
                states_by_column=states_by_column, rows=remaining
            )
            result.append(remaining[inside])
            remaining = remaining[~inside]
        return result + [remaining]

    def rows_by_state(
        self,
        *,
        restrictions: list[CubeSupport],
        column: int,
        states_by_column: npt.NDArray[np.int64],
        rows: npt.NDArray[np.int64],
    ) -> list[npt.NDArray[np.int64]]:
        """
        :param restrictions: Supports that partition the states of one variable, each
            restricting only that variable.
        :param column: The column of the variable.
        :param states_by_column: The state of every variable in every row, one row of
            the array per column of the data.
        :param rows: Rows.
        :return: The rows in every support, in their order in the given rows.
        """
        support_of_state = np.zeros(
            self.variable_states[column].number_of_states, dtype=np.int16
        )
        for index, restriction in enumerate(restrictions):
            support_of_state[restriction.allowed_states[column]] = index
        support_of_rows = support_of_state.take(states_by_column[column].take(rows))
        rows_in_support_order = rows.take(np.argsort(support_of_rows, kind="stable"))
        return np.split(
            rows_in_support_order,
            np.cumsum(np.bincount(support_of_rows, minlength=len(restrictions)))[:-1],
        )

    def estimate_parameters(self, *, flows: Flows, pseudocount: float) -> None:
        """
        Set the weights of every sum unit the rows flow through, as
        :meth:`estimate_weights` does.

        :param flows: The flows of the rows.
        :param pseudocount: The count added to every edge.
        """
        self.estimate_weights(
            sum_units=dict.fromkeys(edge.sum_unit for edge in flows.counts_of_edges),
            flows=flows,
            pseudocount=pseudocount,
        )

    def estimate_weights(
        self, *, sum_units: Iterable[SumUnit], flows: Flows, pseudocount: float
    ) -> None:
        """
        Set the weights of sum units to the maximum likelihood estimate from the rows
        flowing through their edges, every edge counted with the pseudocount added;
        uniform weights for a sum unit whose edges count nothing.

        :param sum_units: The sum units, each once.
        :param flows: The flows of the rows.
        :param pseudocount: The count added to every edge.
        """
        for sum_unit in sum_units:
            log_weights = flows.child_counts(sum_unit=sum_unit).log_weights(
                pseudocount=pseudocount
            )
            for child, log_weight in zip(sum_unit.subcircuits, log_weights):
                self.circuit.graph.update_edge(sum_unit.index, child.index, log_weight)

    def fit(self, *, states: DistinctStates, pseudocount: float) -> Flows:
        """
        Estimate the parameters of the circuit from rows, as :meth:`estimate_parameters`
        does.

        :param states: The distinct rows.
        :param pseudocount: The count added to every edge.
        :return: The flows of the rows the parameters were estimated from.
        """
        result = self.flows(states=states)
        self.estimate_parameters(flows=result, pseudocount=pseudocount)
        return result

    def mean_log_likelihood(self, *, states: DistinctStates) -> float:
        """
        :param states: The distinct rows.
        :return: The mean log-likelihood of the rows under the circuit.
        """
        return self.flows(states=states).log_likelihood() / states.number_of_rows

    # %% splitting

    def split_variables(self, *, edge: SumEdge) -> list[int]:
        """
        :param edge: An edge of a sum unit.
        :return: The columns of the variables that may still take more than one state
            in the support of the edge's child, in ascending order.
        """
        support = self.supports[edge.child.index]
        return [
            column
            for column in sorted(support.scope)
            if len(
                support.possible_states(
                    column=column,
                    number_of_states=self.variable_states[column].number_of_states,
                )
            )
            > 1
        ]

    def split(self, *, edge: SumEdge, column: int, copy_depth: int) -> None:
        """
        Replace the child of an edge by one product per state the variable may take in
        its support, each the child's factors conditioned on that state.

        :param edge: An edge from a sum unit to a product unit.
        :param column: The column of a variable from :meth:`split_variables`.
        :param copy_depth: The levels of units copied instead of shared, every new
            product included; leaves are never copied.
        """
        root = self.circuit.root
        product = edge.child
        conditioned: dict[tuple[int, int], Unit | None] = {}
        for state in self.supports[product.index].possible_states(
            column=column,
            number_of_states=self.variable_states[column].number_of_states,
        ):
            factors = [
                self.copy(
                    unit=self.conditioned(
                        unit=child, column=column, state=state, cache=conditioned
                    ),
                    depth=copy_depth - 1,
                )
                for child in product.subcircuits
            ]
            edge.sum_unit.add_subcircuit(
                subcircuit=self.new_product(children=factors), log_weight=0.0
            )
        self.circuit.remove_edge(parent=edge.sum_unit, child=product)
        self.remove_unreachable_units(root=root)

    def conditioned(
        self,
        *,
        unit: Unit,
        column: int,
        state: int,
        cache: dict[tuple[int, int], Unit | None],
    ) -> Unit | None:
        """
        :param unit: A unit of the circuit.
        :param column: The column of a variable.
        :param state: A state of that variable.
        :param cache: The units already conditioned on that state, by index and state.
        :return: The unit restricted to the assignments in which the variable takes the
            state, the unit itself if that changes nothing, ``None`` if none is left.
        """
        support = self.supports[unit.index]
        if column not in support.scope:
            return unit
        if not support.allows(column=column, state=state):
            return None
        if unit.is_leaf:
            return unit
        key = (unit.index, state)
        if key in cache:
            return cache[key]
        if isinstance(unit, SumUnit):
            log_weighted_children = [
                (log_weight, conditioned_child)
                for log_weight, child in unit.log_weighted_subcircuits
                if (
                    conditioned_child := self.conditioned(
                        unit=child, column=column, state=state, cache=cache
                    )
                )
                is not None
            ]
            unchanged = self.are_the_same_units(
                units=[child for _, child in log_weighted_children],
                others=unit.subcircuits,
            )
            cache[key] = (
                unit
                if unchanged
                else self.new_sum(log_weighted_children=log_weighted_children)
            )
            return cache[key]
        factors = [
            self.conditioned(unit=child, column=column, state=state, cache=cache)
            for child in unit.subcircuits
        ]
        cache[key] = (
            unit
            if self.are_the_same_units(units=factors, others=unit.subcircuits)
            else self.new_product(children=factors)
        )
        return cache[key]

    @staticmethod
    def are_the_same_units(*, units: list[Unit | None], others: list[Unit]) -> bool:
        """
        :param units: Units, or ``None`` for a unit conditioned away.
        :param others: Other units.
        :return: Whether both lists hold the identical units in the same order.
        """
        return len(units) == len(others) and all(
            unit is other for unit, other in zip(units, others)
        )

    def copy(self, *, unit: Unit, depth: int) -> Unit:
        """
        :param unit: A unit of the circuit.
        :param depth: The levels of inner units to copy.
        :return: A copy of the unit and the inner units up to that depth below it, with
            the same weights and sharing every unit below; the unit itself at depth
            zero or for a leaf.
        """
        if depth <= 0 or unit.is_leaf:
            return unit
        if isinstance(unit, SumUnit):
            return self.new_sum(
                log_weighted_children=[
                    (log_weight, self.copy(unit=child, depth=depth - 1))
                    for log_weight, child in unit.log_weighted_subcircuits
                ]
            )
        return self.new_product(
            children=[
                self.copy(unit=child, depth=depth - 1) for child in unit.subcircuits
            ]
        )

    def remove_unreachable_units(self, *, root: Unit) -> None:
        """
        Remove the units the root does not reach, and forget their supports.

        :param root: The root of the circuit.
        """
        reachable = set(rx.descendants(self.circuit.graph, root.index)) | {root.index}
        self.leaves = {
            key: unit for key, unit in self.leaves.items() if unit.index in reachable
        }
        for index in list(self.circuit.graph.node_indices()):
            if index not in reachable:
                del self.supports[index]
                self.circuit.remove_node(unit=self.circuit.graph[index])
