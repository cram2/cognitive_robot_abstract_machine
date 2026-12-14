"""
Strudel :cite:`dang2020strudel`: greedy learning of smooth, deterministic and
structured-decomposable circuits, starting from the circuit of a Chow-Liu tree
:cite:`chow1968approximating` and splitting it where most rows flow.
"""

from __future__ import annotations

# %% imports
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import numpy.typing as npt
import rustworkx as rx
from krrood.random_events.interval import closed, closed_open
from krrood.random_events.variable import Continuous, Symbolic, Variable
from sortedcontainers import SortedSet
from typing_extensions import Generic, TypeVar

from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

from krrood.probabilistic_models.adapters.circuit_representations import (
    CircuitRepresentations,
)
from krrood.probabilistic_models.distributions.distributions import (
    SymbolicDistribution,
    UnivariateDistribution,
)
from krrood.probabilistic_models.distributions.uniform import UniformDistribution
from krrood.probabilistic_models.learning.structure.exceptions import (
    NoRowsToFitError,
    UnsupportedStructureVariableError,
)
from krrood.probabilistic_models.learning.structure.hidden_chow_liu_tree.hidden_chow_liu_tree import (
    ChowLiuTree,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
    MutualInformationEstimator,
)
from krrood.probabilistic_models.learning.structure.strudel.exceptions import (
    ValueOutsideDomainError,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
    Unit,
    leaf,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.symbolic_encoding import (
    SymbolicEncoding,
)
from krrood.probabilistic_models.utils import MissingDict


# %% states of the variables

VariableType = TypeVar("VariableType", bound=Variable)


@dataclass(kw_only=True)
class VariableStates(Generic[VariableType], SubClassSafeGeneric, ABC):
    """
    The finitely many states a variable is split on, each the support of a leaf of its
    own, which together cover every value the variable takes.
    """

    variable: VariableType
    """
    The variable.
    """

    @property
    @abstractmethod
    def number_of_states(self) -> int:
        """
        :return: The number of states.
        """

    @abstractmethod
    def states_of_values(
        self, *, values: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.int64]:
        """
        :param values: Values of the variable, encoded as the circuits read them.
        :return: The state of every value, minus one for a value no state holds.
        """

    @abstractmethod
    def leaf_distribution(self, *, state: int) -> UnivariateDistribution:
        """
        :param state: A state.
        :return: The distribution of the variable given the state, zero outside it.
        """


@dataclass(kw_only=True)
class SymbolicStates(VariableStates[Symbolic]):
    """
    The elements of the domain of a symbolic variable, each a state of its own.
    """

    @property
    def number_of_states(self) -> int:
        return len(self.variable.domain.simple_sets)

    def states_of_values(
        self, *, values: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.int64]:
        return SymbolicEncoding(variable=self.variable).indices_of_hashes(values=values)

    def leaf_distribution(self, *, state: int) -> SymbolicDistribution:
        element = SymbolicEncoding(variable=self.variable).elements[state]
        return SymbolicDistribution(
            variable=self.variable,
            probabilities=MissingDict(float, {hash(element): 1.0}),
        )


@dataclass(kw_only=True)
class IntervalStates(VariableStates[Continuous]):
    """
    Consecutive intervals of a continuous variable, each a state with a uniform
    distribution over it.
    """

    bounds: npt.NDArray[np.float64]
    """
    The increasing bounds of the intervals; every interval but the last excludes its
    upper bound.
    """

    @classmethod
    def from_training_values(
        cls,
        *,
        variable: Continuous,
        values: npt.NDArray[np.float64],
        number_of_intervals: int,
        support_margin: float,
    ) -> IntervalStates:
        """
        :param variable: The variable.
        :param values: The training values of the variable.
        :param number_of_intervals: The most intervals, fewer where quantiles coincide.
        :param support_margin: The share of the range of the values by which the outer
            intervals reach past them, the width itself for a single value.
        :return: The intervals between the quantiles of the values.
        """
        bounds = np.unique(
            np.quantile(values, np.linspace(0.0, 1.0, number_of_intervals + 1))
        )
        margin = support_margin * (bounds[-1] - bounds[0] if len(bounds) > 1 else 1.0)
        bounds = np.concatenate(
            [[bounds[0] - margin], bounds[1:-1], [bounds[-1] + margin]]
        )
        return cls(variable=variable, bounds=bounds)

    @property
    def number_of_states(self) -> int:
        return len(self.bounds) - 1

    def states_of_values(
        self, *, values: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.int64]:
        """
        :return: The interval of every value, a value outside all of them in the
            nearest one, see :meth:`VariableStates.states_of_values`.
        """
        return np.searchsorted(self.bounds[1:-1], values, side="right").astype(np.int64)

    def leaf_distribution(self, *, state: int) -> UniformDistribution:
        lower, upper = float(self.bounds[state]), float(self.bounds[state + 1])
        interval = (
            closed(lower, upper)
            if state == self.number_of_states - 1
            else closed_open(lower, upper)
        )
        return UniformDistribution(
            variable=self.variable, interval=interval.simple_sets[0]
        )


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


# %% flows


@dataclass(kw_only=True, frozen=True)
class SumEdge:
    """
    An edge from a sum unit to one of its children.
    """

    sum_unit: SumUnit
    """
    The sum unit.
    """

    child: Unit
    """
    The child.
    """


@dataclass(kw_only=True, frozen=True)
class RecordedSplit:
    """
    A split of a search, by the indices of the units of its edge, which repeating the
    search's splits in order gives the same units.
    """

    sum_unit_index: int
    """
    The index of the sum unit of the split edge.
    """

    child_index: int
    """
    The index of the child of the split edge.
    """

    column: int
    """
    The column of the variable split on.
    """


@dataclass(kw_only=True)
class Flows:
    """
    The distinct rows that flow through every edge of a sum unit of a deterministic
    circuit, each row through the one child whose support holds it.
    """

    rows_of_edges: dict[SumEdge, npt.NDArray[np.int64]]
    """
    The distinct rows that flow through every edge of a sum unit.
    """

    counts_of_edges: dict[SumEdge, int]
    """
    The number of rows that flow through every edge of a sum unit, every distinct row
    counted as often as it occurs.
    """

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
        graph = self.circuit.graph
        states_by_column = states.states_by_column
        rows_entering: dict[int, list[npt.NDArray[np.int64]]] = {
            self.circuit.root.index: [np.arange(len(states.row_counts))]
        }
        rows_of_edges = {}
        for index in rx.topological_sort(graph):
            unit = graph[index]
            if unit.is_leaf:
                continue
            parts = rows_entering.pop(index)
            rows = parts[0] if len(parts) == 1 else np.concatenate(parts)
            children = unit.subcircuits
            rows_of_children = (
                self.rows_of_children(
                    sum_unit=unit, states_by_column=states_by_column, rows=rows
                )
                if isinstance(unit, SumUnit)
                else [rows] * len(children)
            )
            for child, child_rows in zip(children, rows_of_children):
                if isinstance(unit, SumUnit):
                    rows_of_edges[SumEdge(sum_unit=unit, child=child)] = child_rows
                if not child.is_leaf:
                    rows_entering.setdefault(child.index, []).append(child_rows)
        return Flows(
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
        Set the weights of every sum unit to the maximum likelihood estimate from the
        rows flowing through its edges, every edge counted with the pseudocount added;
        uniform weights for a sum unit whose edges count nothing.

        :param flows: The flows of the rows.
        :param pseudocount: The count added to every edge.
        """
        counts_of_sum_units: dict[SumUnit, dict[Unit, float]] = {}
        for edge, count in flows.counts_of_edges.items():
            counts_of_sum_units.setdefault(edge.sum_unit, {})[edge.child] = (
                count + pseudocount
            )
        for sum_unit, counts in counts_of_sum_units.items():
            total = sum(counts.values())
            for child, count in counts.items():
                log_weight = (
                    np.log(count) - np.log(total) if total > 0 else -np.log(len(counts))
                )
                self.circuit.graph.update_edge(
                    sum_unit.index, child.index, float(log_weight)
                )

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


# %% Strudel


@dataclass(kw_only=True)
class StrudelRun:
    """
    The circuit Strudel learned and the validation log-likelihoods of its search.
    """

    circuit: LayeredProbabilisticCircuit
    """
    The circuit after the split with the highest validation log-likelihood, numpy
    parameters.
    """

    mean_validation_log_likelihoods: list[float]
    """
    The mean log-likelihood of the validation rows before the first split and after
    every split of the search.
    """


@dataclass(kw_only=True)
class Strudel:
    """
    Learns a smooth, deterministic and structured-decomposable circuit
    :cite:`dang2020strudel`: the circuit of a Chow-Liu tree rooted at its centre, split
    greedily on the edge most rows flow through (eFlow), on the variable that shares the
    most mutual information with the others on those rows (vMI).
    """

    mutual_information: MutualInformationEstimator = field(
        default_factory=BinnedMutualInformation
    )
    """
    The estimator of the mutual information the Chow-Liu tree is spanned over.
    """

    pseudocount: float = 1.0
    """
    The count added to every edge of a sum unit when its weights are estimated.
    """

    copy_depth: int = 1
    """
    The levels of units a split copies below every new product, the product included.
    """

    maximum_splits: int = 5000
    """
    The most splits the search makes.
    """

    patience: int = 100
    """
    The number of splits after the best validation log-likelihood so far that the search
    makes before it stops.
    """

    maximum_units: int = 150_000
    """
    The size of the circuit at which the search stops splitting.
    """

    number_of_intervals: int = 20
    """
    The most intervals between quantiles of its training values that a continuous
    variable is split into, each with a uniform leaf.
    """

    support_margin: float = 0.1
    """
    The share of the range of a continuous variable's training values by which its outer
    intervals reach past them.
    """

    maximum_duration: timedelta | None = None
    """
    The time after which the search makes no further split, no limit if ``None``.
    """

    def learn(
        self,
        *,
        variables: SortedSet,
        data: npt.NDArray[np.float64],
        validation_data: npt.NDArray[np.float64],
    ) -> StrudelRun:
        """
        :param variables: The symbolic and continuous variables, one per column of the
            rows.
        :param data: The training rows, encoded as the circuits read them.
        :param validation_data: The validation rows, encoded the same way.
        :return: The circuit with the best validation log-likelihood of the search.
        :raises UnsupportedStructureVariableError: If a variable is neither symbolic nor
            continuous.
        :raises NoRowsToFitError: If the training or validation rows are empty.
        """
        if len(data) == 0 or len(validation_data) == 0:
            raise NoRowsToFitError()
        variable_states = self.variable_states_of_training_rows(
            variables=variables, data=data
        )
        states = DistinctStates.from_states(
            states=self.states_of_rows(variable_states=variable_states, data=data)
        )
        validation_states = DistinctStates.from_states(
            states=self.states_of_rows(
                variable_states=variable_states, data=validation_data
            )
        )
        tree = ChowLiuTree.from_mutual_information(
            mutual_information=self.mutual_information.estimate(
                variables=variables, data=data
            )
        ).rooted_at_centre()
        scores = []
        splits = []
        searched = self.split_greedily(
            tree=tree,
            variable_states=variable_states,
            states=states,
            validation_states=validation_states,
            scores=scores,
            splits=splits,
        )
        best_splits = int(np.argmax(scores))
        if best_splits != len(scores) - 1:
            searched = self.replayed_search(
                tree=tree,
                variable_states=variable_states,
                states=states,
                splits=splits[:best_splits],
            )
        return StrudelRun(
            circuit=CircuitRepresentations().convert(
                circuit=searched.circuit, representation=LayeredProbabilisticCircuit
            ),
            mean_validation_log_likelihoods=scores,
        )

    def variable_states_of_training_rows(
        self, *, variables: SortedSet, data: npt.NDArray[np.float64]
    ) -> list[VariableStates]:
        """
        :param variables: The variables, one per column of the rows.
        :param data: The training rows, encoded as the circuits read them.
        :return: The states of every variable: the domain of a symbolic one, intervals
            of a continuous one.
        :raises UnsupportedStructureVariableError: If a variable is neither symbolic nor
            continuous.
        """
        result = []
        for column, variable in enumerate(variables):
            if isinstance(variable, Symbolic):
                result.append(SymbolicStates(variable=variable))
                continue
            if not isinstance(variable, Continuous):
                raise UnsupportedStructureVariableError(variable=variable)
            result.append(
                IntervalStates.from_training_values(
                    variable=variable,
                    values=data[:, column],
                    number_of_intervals=self.number_of_intervals,
                    support_margin=self.support_margin,
                )
            )
        return result

    def states_of_rows(
        self,
        *,
        variable_states: list[VariableStates],
        data: npt.NDArray[np.float64],
    ) -> npt.NDArray[np.int64]:
        """
        :param variable_states: The states of every variable, one per column.
        :param data: Rows encoded as the circuits read them.
        :return: The state of every value.
        :raises ValueOutsideDomainError: If no state holds a value.
        """
        # Column-major, so that :meth:`DistinctStates.from_states` reads every column
        # without copying the rows.
        result = np.stack(
            [
                states.states_of_values(values=data[:, column])
                for column, states in enumerate(variable_states)
            ]
        ).T
        outside_rows, outside_columns = np.nonzero(result < 0)
        if len(outside_rows):
            raise ValueOutsideDomainError(
                variable=variable_states[int(outside_columns[0])].variable,
                row=int(outside_rows[0]),
            )
        return result

    def split_greedily(
        self,
        *,
        tree: ChowLiuTree,
        variable_states: list[VariableStates],
        states: DistinctStates,
        validation_states: DistinctStates,
        scores: list[float],
        splits: list[RecordedSplit],
    ) -> StructuredDeterministicCircuit:
        """
        :param tree: The Chow-Liu tree the search starts from.
        :param variable_states: The states of every variable, one per column.
        :param states: The distinct training rows.
        :param validation_states: The distinct validation rows.
        :param scores: Extended by the mean validation log-likelihood before the first
            split and after every split.
        :param splits: Extended by every split.
        :return: The circuit after the last split, when :attr:`patience` splits passed
            without improvement, no edge is left to split, the circuit reached
            :attr:`maximum_units`, :attr:`maximum_duration` passed or the splits reached
            :attr:`maximum_splits`.
        """
        start = time.perf_counter()
        result = StructuredDeterministicCircuit.from_chow_liu_tree(
            tree=tree, variable_states=variable_states
        )
        flows = self.fitted_flows(
            circuit=result,
            states=states,
            validation_states=validation_states,
            scores=scores,
        )
        for _ in range(self.maximum_splits):
            if (
                len(scores) - 1 - int(np.argmax(scores)) >= self.patience
                or len(result.circuit.graph) >= self.maximum_units
                or self.is_out_of_time(
                    elapsed=timedelta(seconds=time.perf_counter() - start)
                )
            ):
                break
            edge = self.edge_with_most_flow(circuit=result, flows=flows)
            if edge is None:
                break
            split = RecordedSplit(
                sum_unit_index=edge.sum_unit.index,
                child_index=edge.child.index,
                column=self.most_dependent_variable(
                    columns=result.split_variables(edge=edge),
                    states=states,
                    distinct_rows=flows.rows_of_edges[edge],
                ),
            )
            result.split(edge=edge, column=split.column, copy_depth=self.copy_depth)
            splits.append(split)
            flows = self.fitted_flows(
                circuit=result,
                states=states,
                validation_states=validation_states,
                scores=scores,
            )
        return result

    def is_out_of_time(self, *, elapsed: timedelta) -> bool:
        """
        :param elapsed: The time the search has taken so far.
        :return: Whether :attr:`maximum_duration` has passed.
        """
        return self.maximum_duration is not None and elapsed >= self.maximum_duration

    def replayed_search(
        self,
        *,
        tree: ChowLiuTree,
        variable_states: list[VariableStates],
        states: DistinctStates,
        splits: list[RecordedSplit],
    ) -> StructuredDeterministicCircuit:
        """
        :param tree: The Chow-Liu tree the search started from.
        :param variable_states: The states of every variable, one per column.
        :param states: The distinct training rows.
        :param splits: The first splits of the search, in order.
        :return: The circuit of the search after those splits, its parameters estimated
            from the training rows.
        """
        result = StructuredDeterministicCircuit.from_chow_liu_tree(
            tree=tree, variable_states=variable_states
        )
        graph = result.circuit.graph
        for split in splits:
            result.split(
                edge=SumEdge(
                    sum_unit=graph[split.sum_unit_index], child=graph[split.child_index]
                ),
                column=split.column,
                copy_depth=self.copy_depth,
            )
        result.estimate_parameters(
            flows=result.flows(states=states), pseudocount=self.pseudocount
        )
        return result

    def fitted_flows(
        self,
        *,
        circuit: StructuredDeterministicCircuit,
        states: DistinctStates,
        validation_states: DistinctStates,
        scores: list[float],
    ) -> Flows:
        """
        Estimate the parameters of the circuit from the training rows and score it on
        the validation rows.

        :param circuit: The circuit.
        :param states: The distinct training rows.
        :param validation_states: The distinct validation rows.
        :param scores: Extended by the mean log-likelihood of the validation rows.
        :return: The flows of the training rows the parameters were estimated from.
        """
        result = circuit.flows(states=states)
        circuit.estimate_parameters(flows=result, pseudocount=self.pseudocount)
        scores.append(
            circuit.flows(states=validation_states).log_likelihood()
            / validation_states.number_of_rows
        )
        return result

    @staticmethod
    def edge_with_most_flow(
        *, circuit: StructuredDeterministicCircuit, flows: Flows
    ) -> SumEdge | None:
        """
        :param circuit: The circuit.
        :param flows: The flows of the training rows.
        :return: The edge with the most rows flowing through it among those whose child
            has a variable to split on, the first in topological order among several;
            ``None`` if no edge has one.
        """
        by_descending_flow = sorted(
            flows.counts_of_edges, key=lambda edge: -flows.counts_of_edges[edge]
        )
        return next(
            (edge for edge in by_descending_flow if circuit.split_variables(edge=edge)),
            None,
        )

    @staticmethod
    def most_dependent_variable(
        *,
        columns: list[int],
        states: DistinctStates,
        distinct_rows: npt.NDArray[np.int64],
    ) -> int:
        """
        :param columns: The columns of the variables to choose from.
        :param states: The distinct training rows.
        :param distinct_rows: The distinct rows flowing through the edge to split.
        :return: The column whose summed mutual information with the other columns is
            largest on the rows, the first among several.
        """
        if len(distinct_rows) == 0:
            return columns[0]
        mutual_information = BinnedMutualInformation().estimate_from_levels(
            levels=states.states_of_rows(distinct_rows=distinct_rows, columns=columns),
            row_counts=states.row_counts.take(distinct_rows),
        )
        return columns[int(np.argmax(mutual_information.sum(axis=1)))]
