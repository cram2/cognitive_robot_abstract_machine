"""
Probabilistic sentential decision diagrams :cite:`liang2017learning` under structure
learning, with the split and clone operations that grow them and the exact change in
log-likelihood and size an operation makes before it is executed.
"""

from __future__ import annotations

# %% imports
import math
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import numpy.typing as npt

from krrood.probabilistic_models.learning.structure.region_graph.region_graph import (
    VariableRegion,
)
from krrood.probabilistic_models.learning.structure.region_graph.variable_tree import (
    VariableTree,
)
from krrood.probabilistic_models.learning.structure.strudel.strudel import (
    DistinctStates,
    Flows,
    StructuredDeterministicCircuit,
    SumEdge,
)
from krrood.probabilistic_models.learning.structure.variable_states import (
    VariableStates,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProductUnit,
    SumUnit,
    Unit,
)


# %% assignments


@dataclass(kw_only=True, frozen=True)
class StateAssignment:
    """
    A variable taking one of its states, the assignment a split constrains a copy to.
    """

    column: int
    """
    The column of the variable.
    """

    state: int
    """
    The state the variable takes.
    """


# %% counts of rows


@dataclass(kw_only=True)
class ChildCounts:
    """
    The number of training rows a sum unit sends to each of its children, every distinct
    row counted as often as it occurs.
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

    def log_likelihood(self, *, pseudocount: float) -> float:
        """
        :param pseudocount: The count added to every edge when the weights are
            estimated.
        :return: The summed log-likelihood contribution of the rows at the sum unit, by
            the weights the counts give with the pseudocount added.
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


@dataclass(kw_only=True)
class CopiedUnitCounts:
    """
    The rows a unit that an operation copies receives, looked up once per simulation.
    """

    child_counts: ChildCounts
    """
    The number of rows flowing to every child of the unit.
    """

    log_likelihood: float
    """
    The log-likelihood contribution of those rows at the unit.
    """


# %% planned copies


@dataclass(kw_only=True, eq=False)
class PlannedChild:
    """
    A child of a planned copy: a new element over factors, or a leaf of a terminal.
    """

    original: Unit
    """
    The element or leaf of the original unit this child stands for.
    """

    position: int
    """
    The position of :attr:`original` among the children of the original unit.
    """

    factors: list[Unit | PlannedCopy] = field(default_factory=list)
    """
    The left and right factor of a new element, each an existing unit or a planned
    copy; empty for a leaf.
    """


@dataclass(kw_only=True, eq=False)
class PlannedCopy:
    """
    A copy of a decision node or terminal that an operation will add, planned without
    changing the circuit; compared by identity.
    """

    original: SumUnit
    """
    The unit copied.
    """

    children: list[PlannedChild]
    """
    The children of the copy: those of the original that agree with the assignment the
    copy is constrained to, in the order of the original's children.
    """

    def planned_copies(self) -> list[PlannedCopy]:
        """
        :return: This copy and every planned copy below it, each once, parents before
            children.
        """
        incoming: Counter[PlannedCopy] = Counter()
        found = {self}
        stack = [self]
        while stack:
            for factor in stack.pop().planned_factors():
                incoming[factor] += 1
                if factor not in found:
                    found.add(factor)
                    stack.append(factor)
        result = []
        ready = [self]
        while ready:
            planned = ready.pop()
            result.append(planned)
            for factor in planned.planned_factors():
                incoming[factor] -= 1
                if incoming[factor] == 0:
                    ready.append(factor)
        return result

    def planned_factors(self) -> list[PlannedCopy]:
        """
        :return: The factors of the children of this copy that are planned copies.
        """
        return [
            factor
            for child in self.children
            for factor in child.factors
            if isinstance(factor, PlannedCopy)
        ]

    def routed_rows(self, *, rows: npt.NDArray[np.int64], flows: Flows) -> RoutedRows:
        """
        :param rows: The distinct rows that enter this copy, sorted.
        :param flows: The flows of the rows through the diagram.
        :return: The rows that this copy and every copy below it route to their
            children.
        """
        rows_entering: dict[PlannedCopy, list[npt.NDArray[np.int64]]] = {self: [rows]}
        result = RoutedRows()
        for copy in self.planned_copies():
            parts = rows_entering.pop(copy)
            entering = parts[0] if len(parts) == 1 else np.sort(np.concatenate(parts))
            rows_of_children = []
            for child in copy.children:
                child_rows = flows.rows_through(
                    edge=SumEdge(sum_unit=copy.original, child=child.original),
                    rows=entering,
                )
                rows_of_children.append(child_rows)
                for factor in child.factors:
                    if isinstance(factor, PlannedCopy):
                        rows_entering.setdefault(factor, []).append(child_rows)
            result.rows_of_children[copy] = rows_of_children
        return result

    def routed_counts(
        self, *, rows: npt.NDArray[np.int64], flows: Flows
    ) -> RoutedCounts:
        """
        :param rows: The distinct rows that enter this copy, sorted.
        :param flows: The flows of the rows through the diagram.
        :return: The number of rows that this copy and every copy below it route to
            each of their children.
        """
        row_counts = flows.states.row_counts
        return RoutedCounts(
            counts_of_copies={
                copy: ChildCounts(
                    number_of_rows=[
                        int(row_counts.take(child_rows).sum())
                        for child_rows in rows_of_children
                    ]
                )
                for copy, rows_of_children in self.routed_rows(
                    rows=rows, flows=flows
                ).rows_of_children.items()
            }
        )


@dataclass(kw_only=True)
class RoutedRows:
    """
    The rows planned copies route to their children.
    """

    rows_of_children: dict[PlannedCopy, list[npt.NDArray[np.int64]]] = field(
        default_factory=dict
    )
    """
    The sorted distinct rows every planned copy routes to each of its children, in the
    order of its children.
    """

    @classmethod
    def from_parts(cls, *, parts: list[RoutedRows]) -> RoutedRows:
        """
        :param parts: The rows routed through disjoint planned copies.
        :return: The rows routed through every planned copy of the parts.
        """
        return cls(
            rows_of_children={
                copy: rows
                for part in parts
                for copy, rows in part.rows_of_children.items()
            }
        )


@dataclass(kw_only=True)
class RoutedCounts:
    """
    The number of rows planned copies receive for each of their children.
    """

    counts_of_copies: dict[PlannedCopy, ChildCounts] = field(default_factory=dict)
    """
    The counts of every planned copy that receives rows; a copy without an entry
    receives none.
    """

    def add(self, *, other: RoutedCounts) -> None:
        """
        :param other: The counts of further rows routed through the same planned copies.
        """
        for copy, added in other.counts_of_copies.items():
            existing = self.counts_of_copies.get(copy)
            self.counts_of_copies[copy] = (
                added if existing is None else existing + added
            )


# %% materialized copies


@dataclass(kw_only=True)
class MaterializedCopy:
    """
    The unit a planned copy was added to the circuit as.
    """

    sum_unit: SumUnit
    """
    The copy.
    """

    children: list[Unit]
    """
    The children of the copy, in the order of the planned children.
    """


@dataclass(kw_only=True)
class MaterializedCopies:
    """
    The units that planned copies were added to the circuit as.
    """

    copies: dict[PlannedCopy, MaterializedCopy] = field(default_factory=dict)
    """
    The unit every planned copy was added as.
    """

    def update_flows(
        self, *, flows: Flows, copies: list[PlannedCopy], routed: RoutedRows
    ) -> None:
        """
        Move the routed rows from the edges of the originals to those of their copies.

        :param flows: The flows the rows were routed by, updated in place.
        :param copies: The planned copies, every one materialized.
        :param routed: The rows every planned copy routes to each of its children.
        """
        moved: dict[SumEdge, list[npt.NDArray[np.int64]]] = {}
        for copy in copies:
            materialized = self.copies[copy]
            for child, built_child, child_rows in zip(
                copy.children, materialized.children, routed.rows_of_children[copy]
            ):
                flows.set_rows(
                    edge=SumEdge(sum_unit=materialized.sum_unit, child=built_child),
                    rows=child_rows,
                )
                moved.setdefault(
                    SumEdge(sum_unit=copy.original, child=child.original), []
                ).append(child_rows)
        for edge, parts in moved.items():
            flows.set_rows(
                edge=edge,
                rows=np.setdiff1d(
                    flows.rows_of_edges[edge], np.concatenate(parts), assume_unique=True
                ),
            )


# %% effects of operations


@dataclass(kw_only=True)
class OperationEffect:
    """
    The change an operation makes to the log-likelihood of the training rows and to the
    size of the circuit.
    """

    log_likelihood_gain: float
    """
    The increase of the summed log-likelihood of the training rows, every parameter
    estimated again from the rows.
    """

    size_increase: int
    """
    The increase of the number of edges of sum units, the parameters of the circuit.
    """

    @property
    def score(self) -> float:
        """
        :return: The gain in log-likelihood per edge added; infinite for a gain that
            adds no edge, minus infinity for no gain that adds none.
        """
        if self.size_increase > 0:
            return self.log_likelihood_gain / self.size_increase
        return np.inf if self.log_likelihood_gain > 0 else -np.inf


@dataclass(kw_only=True)
class SimulatedCopies:
    """
    Planned copies, the rows they would receive, and what they change in the
    log-likelihood and the number of edges.
    """

    diagram: ProbabilisticSententialDecisionDiagram
    """
    The diagram the copies are planned in.
    """

    flows: Flows
    """
    The flows of the training rows through the diagram.
    """

    copies: list[PlannedCopy] = field(default_factory=list)
    """
    Every planned copy.
    """

    counts: RoutedCounts = field(default_factory=RoutedCounts)
    """
    The rows every planned copy receives for each of its children.
    """

    new_edges: int = 0
    """
    The number of edges of the copies.
    """

    new_references: Counter[Unit] = field(default_factory=Counter)
    """
    The number of new elements that have an existing unit as a factor, by that unit.
    """

    counts_of_originals: dict[SumUnit, CopiedUnitCounts] = field(default_factory=dict)
    """
    The rows of every copied unit looked up so far.
    """

    def counts_of_original(self, *, original: SumUnit) -> CopiedUnitCounts:
        """
        :param original: A copied unit.
        :return: The rows flowing to every child of it and their log-likelihood.
        """
        if original not in self.counts_of_originals:
            child_counts = self.diagram.counts_of_children(
                sum_unit=original, flows=self.flows
            )
            self.counts_of_originals[original] = CopiedUnitCounts(
                child_counts=child_counts,
                log_likelihood=child_counts.log_likelihood(
                    pseudocount=self.diagram.pseudocount
                ),
            )
        return self.counts_of_originals[original]

    def add_structure(self, *, planned: PlannedCopy) -> None:
        """
        :param planned: A planned copy whose copies below it are added with it.
        """
        for copy in planned.planned_copies():
            self.copies.append(copy)
            self.new_edges += len(copy.children)
            for child in copy.children:
                for factor in child.factors:
                    if not isinstance(factor, PlannedCopy):
                        self.new_references[factor] += 1

    def add(self, *, planned: PlannedCopy, rows: npt.NDArray[np.int64]) -> None:
        """
        :param planned: A planned copy.
        :param rows: The distinct rows that enter it, sorted.
        """
        self.add_structure(planned=planned)
        self.counts.add(other=planned.routed_counts(rows=rows, flows=self.flows))

    def log_likelihood_gain(self) -> float:
        """
        :return: The log-likelihood contribution of the rows in the copies, by the
            parameters estimated from them, minus what the copied units lose once they
            keep only the rows not moved to their copies.
        """
        pseudocount = self.diagram.pseudocount
        result = 0.0
        remaining: dict[SumUnit, list[int]] = {}
        for copy in self.copies:
            counts = self.counts.counts_of_copies.get(copy)
            if counts is None:
                continue
            result += counts.log_likelihood(pseudocount=pseudocount)
            original = copy.original
            if original not in remaining:
                remaining[original] = list(
                    self.counts_of_original(
                        original=original
                    ).child_counts.number_of_rows
                )
            for child, count in zip(copy.children, counts.number_of_rows):
                remaining[original][child.position] -= count
        for original, number_of_rows in remaining.items():
            result -= self.counts_of_originals[original].log_likelihood - ChildCounts(
                number_of_rows=number_of_rows
            ).log_likelihood(pseudocount=pseudocount)
        return result


@dataclass(kw_only=True)
class CloneSimulation:
    """
    The effects of the clones of one decision node that redirect different parents,
    sharing the planned copy and the rows each parent sends through it.
    """

    diagram: ProbabilisticSententialDecisionDiagram
    """
    The diagram.
    """

    decision_node: SumUnit
    """
    The decision node cloned.
    """

    flows: Flows
    """
    The flows of the training rows through the diagram.
    """

    removed_edges_by_number_of_parents: dict[int, int] = field(default_factory=dict)
    """
    The edges no parent reaches anymore after a clone, by the number of parents it
    redirects.
    """

    @cached_property
    def planned(self) -> PlannedCopy:
        """
        :return: The planned copy of the decision node.
        """
        return self.diagram.planned_copy(
            unit=self.decision_node,
            assignment=None,
            depth=self.diagram.copy_depth,
            planned={},
        )

    @cached_property
    def structure(self) -> SimulatedCopies:
        """
        :return: The planned copies of every clone, without rows.
        """
        result = SimulatedCopies(diagram=self.diagram, flows=self.flows)
        result.add_structure(planned=self.planned)
        return result

    @cached_property
    def counts_of_parents(self) -> dict[int, RoutedCounts]:
        """
        :return: The rows every copy receives from each parent element, by the index of
            the parent.
        """
        return {
            parent.index: self.planned.routed_counts(
                rows=self.flows.rows_of_edges[
                    SumEdge(sum_unit=parent.parents[0], child=parent)
                ],
                flows=self.flows,
            )
            for parent in self.decision_node.parents
        }

    def effect(self, *, parents: tuple[int, ...]) -> OperationEffect:
        """
        :param parents: The indices of the parent elements redirected to the copy.
        :return: The effect of the clone that redirects them.
        """
        simulated = SimulatedCopies(
            diagram=self.diagram,
            flows=self.flows,
            copies=self.structure.copies,
            new_edges=self.structure.new_edges,
            new_references=self.structure.new_references,
            counts_of_originals=self.structure.counts_of_originals,
        )
        for parent in parents:
            simulated.counts.add(other=self.counts_of_parents[parent])
        return OperationEffect(
            log_likelihood_gain=simulated.log_likelihood_gain(),
            size_increase=simulated.new_edges
            - self.removed_edges(number_of_parents=len(parents)),
        )

    def removed_edges(self, *, number_of_parents: int) -> int:
        """
        :param number_of_parents: The number of parents redirected to the copy.
        :return: The number of edges no parent reaches anymore after the clone.
        """
        if number_of_parents not in self.removed_edges_by_number_of_parents:
            self.removed_edges_by_number_of_parents[number_of_parents] = (
                self.diagram.removed_edges(
                    lost_references=Counter({self.decision_node: number_of_parents}),
                    new_references=self.structure.new_references,
                )
            )
        return self.removed_edges_by_number_of_parents[number_of_parents]


# %% elements


@dataclass(kw_only=True)
class ElementFactors:
    """
    The two factors an element of a decision node multiplies.
    """

    left_factor: SumUnit
    """
    The factor over the variables of the left region of the decision node's region (the
    paper's prime).
    """

    right_factor: SumUnit
    """
    The factor over the variables of the right region (the paper's sub).
    """


# %% diagram


@dataclass(kw_only=True)
class ProbabilisticSententialDecisionDiagram:
    """
    A probabilistic sentential decision diagram over the columns of rows: a smooth,
    deterministic circuit normalized for a variable tree, whose decision nodes are sums
    over elements that each belong to one decision node and multiply a left and a right
    factor.
    """

    variable_tree: VariableTree
    """
    The variable tree the diagram is normalized for.
    """

    structure: StructuredDeterministicCircuit
    """
    The circuit and the support of every unit; terminals are sums over the leaves of the
    states of their variable.
    """

    copy_depth: int = 3
    """
    The levels of decision nodes an operation copies below the nodes it copies anyway.
    """

    pseudocount: float = 1.0
    """
    The count added to every edge of a sum unit when its weights are estimated.
    """

    @cached_property
    def left_columns_of_inner_regions(self) -> dict[frozenset[int], frozenset[int]]:
        """
        :return: The columns of the left region of every inner region of the variable
            tree, by the columns of the inner region.
        """
        tree = self.variable_tree
        return {
            tree.columns(region=region): tree.columns(
                region=tree.partition(region=region).left
            )
            for region in tree.inner_regions()
        }

    @classmethod
    def from_variable_tree(
        cls,
        *,
        variable_tree: VariableTree,
        variable_states: list[VariableStates],
        copy_depth: int,
        pseudocount: float,
    ) -> ProbabilisticSententialDecisionDiagram:
        """
        :param variable_tree: A variable tree over the variables.
        :param variable_states: The states of every variable, one per column.
        :param copy_depth: The levels of decision nodes an operation copies.
        :param pseudocount: The count added to every edge.
        :return: The fully factorized distribution compiled for the variable tree: a
            decision node of one element per inner region and a terminal per variable.
        """
        result = cls(
            variable_tree=variable_tree,
            structure=StructuredDeterministicCircuit(variable_states=variable_states),
            copy_depth=copy_depth,
            pseudocount=pseudocount,
        )
        result.compiled(region=variable_tree.root)
        return result

    def compiled(self, *, region: VariableRegion) -> SumUnit:
        """
        :param region: A region of the variable tree.
        :return: A new terminal for a leaf region, or a new decision node of one element
            multiplying the units compiled for the left and right region.
        """
        partition = self.variable_tree.partition(region=region)
        if partition is None:
            [column] = self.variable_tree.columns(region=region)
            number_of_states = self.structure.variable_states[column].number_of_states
            return self.structure.new_sum(
                log_weighted_children=[
                    (
                        -np.log(number_of_states),
                        self.structure.leaf(column=column, state=state),
                    )
                    for state in range(number_of_states)
                ]
            )
        element = self.structure.new_product(
            children=[
                self.compiled(region=partition.left),
                self.compiled(region=partition.right),
            ]
        )
        return self.structure.new_sum(log_weighted_children=[(0.0, element)])

    # %% structure

    @property
    def root(self) -> SumUnit:
        """
        :return: The root of the diagram.
        """
        return self.structure.circuit.root

    def unit(self, *, index: int) -> Unit | None:
        """
        :param index: The index of a unit in the graph of the circuit.
        :return: The unit of that index, ``None`` if there is none.
        """
        graph = self.structure.circuit.graph
        return graph[index] if graph.has_node(index) else None

    def element_factors(self, *, element: ProductUnit) -> ElementFactors:
        """
        :param element: An element of a decision node.
        :return: Its left and right factor.
        """
        scope = self.structure.supports[element.index].scope
        left_columns = self.left_columns_of_inner_regions[scope]
        [first, second] = element.subcircuits
        if self.structure.supports[first.index].scope == left_columns:
            return ElementFactors(left_factor=first, right_factor=second)
        return ElementFactors(left_factor=second, right_factor=first)

    @staticmethod
    def is_decision_node(*, unit: Unit) -> bool:
        """
        :param unit: A unit of the diagram.
        :return: Whether the unit is a decision node, a sum over elements.
        """
        return isinstance(unit, SumUnit) and not unit.subcircuits[0].is_leaf

    def size(self) -> int:
        """
        :return: The number of edges of sum units, the parameters of the circuit.
        """
        graph = self.structure.circuit.graph
        return sum(
            graph.out_degree(index)
            for index in graph.node_indices()
            if isinstance(graph[index], SumUnit)
        )

    def is_fixed(self, *, unit: Unit) -> bool:
        """
        :param unit: A unit of the diagram.
        :return: Whether every variable of the unit can take only one state in its
            support, so that its distribution has no parameter to learn.
        """
        support = self.structure.supports[unit.index]
        return all(
            len(
                support.possible_states(
                    column=column,
                    number_of_states=self.structure.variable_states[
                        column
                    ].number_of_states,
                )
            )
            == 1
            for column in support.scope
        )

    # %% parameters

    @staticmethod
    def counts_of_children(*, sum_unit: SumUnit, flows: Flows) -> ChildCounts:
        """
        :param sum_unit: A sum unit.
        :param flows: The flows of the training rows.
        :return: The number of rows flowing to every child.
        """
        return ChildCounts(
            number_of_rows=[
                flows.counts_of_edges[SumEdge(sum_unit=sum_unit, child=child)]
                for child in sum_unit.subcircuits
            ]
        )

    # %% copies

    def planned_copy(
        self,
        *,
        unit: SumUnit,
        assignment: StateAssignment | None,
        depth: int,
        planned: dict[SumUnit, PlannedCopy],
    ) -> PlannedCopy:
        """
        Plan the partial copy of a unit :cite:`liang2017learning`, algorithm 3.

        :param unit: A decision node or terminal.
        :param assignment: The assignment the copy is constrained to, ``None`` for none.
        :param depth: The levels of decision nodes below the unit to copy even where
            the assignment does not require it.
        :param planned: The copies planned so far by the same copy, by original.
        :return: The copy, with the children of the unit that agree with the assignment.
        """
        if unit in planned:
            return planned[unit]
        children = []
        for position, child in enumerate(unit.subcircuits):
            if not self.agrees(unit=child, assignment=assignment):
                continue
            if child.is_leaf:
                children.append(PlannedChild(original=child, position=position))
                continue
            children.append(
                PlannedChild(
                    original=child,
                    position=position,
                    factors=[
                        self.copied_factor(
                            factor=factor,
                            assignment=assignment,
                            depth=depth,
                            planned=planned,
                        )
                        for factor in child.subcircuits
                    ],
                )
            )
        planned[unit] = PlannedCopy(original=unit, children=children)
        return planned[unit]

    def copied_factor(
        self,
        *,
        factor: SumUnit,
        assignment: StateAssignment | None,
        depth: int,
        planned: dict[SumUnit, PlannedCopy],
    ) -> Unit | PlannedCopy:
        """
        :param factor: A factor of an element of a unit being copied.
        :param assignment: The assignment the copy is constrained to.
        :param depth: The levels of decision nodes left to copy below the copied unit.
        :param planned: The copies planned so far by the same copy.
        :return: A planned copy of the factor if levels are left to copy or the factor
            does not imply the assignment, otherwise the factor itself.
        """
        projected = (
            assignment
            if assignment is not None
            and assignment.column in self.structure.supports[factor.index].scope
            else None
        )
        if depth > 0 or not self.implies(unit=factor, assignment=projected):
            return self.planned_copy(
                unit=factor, assignment=projected, depth=depth - 1, planned=planned
            )
        return factor

    def agrees(self, *, unit: Unit, assignment: StateAssignment | None) -> bool:
        """
        :param unit: A unit of the diagram.
        :param assignment: An assignment, ``None`` for none.
        :return: Whether the support of the unit holds an assignment that agrees with
            it.
        """
        if assignment is None:
            return True
        support = self.structure.supports[unit.index]
        return assignment.column not in support.scope or support.allows(
            column=assignment.column, state=assignment.state
        )

    def implies(self, *, unit: Unit, assignment: StateAssignment | None) -> bool:
        """
        :param unit: A unit of the diagram.
        :param assignment: An assignment of a variable of the unit, ``None`` for none.
        :return: Whether every assignment in the support of the unit agrees with it.
        """
        if assignment is None:
            return True
        return self.structure.supports[unit.index].possible_states(
            column=assignment.column,
            number_of_states=self.structure.variable_states[
                assignment.column
            ].number_of_states,
        ) == [assignment.state]

    def materialized(
        self, *, planned: PlannedCopy, built: MaterializedCopies
    ) -> SumUnit:
        """
        :param planned: A planned copy.
        :param built: The copies already added to the circuit, extended by those this
            call adds.
        :return: The copy added to the circuit, with the weights of the original.
        """
        if planned in built.copies:
            return built.copies[planned].sum_unit
        graph = self.structure.circuit.graph
        log_weighted_children = []
        for child in planned.children:
            log_weight = graph.get_edge_data(
                planned.original.index, child.original.index
            )
            if not child.factors:
                log_weighted_children.append((log_weight, child.original))
                continue
            factors = [
                (
                    self.materialized(planned=factor, built=built)
                    if isinstance(factor, PlannedCopy)
                    else factor
                )
                for factor in child.factors
            ]
            log_weighted_children.append(
                (log_weight, self.structure.new_product(children=factors))
            )
        built.copies[planned] = MaterializedCopy(
            sum_unit=self.structure.new_sum(
                log_weighted_children=log_weighted_children
            ),
            children=[child for _, child in log_weighted_children],
        )
        return built.copies[planned].sum_unit

    def removed_edges(
        self, *, lost_references: Counter[Unit], new_references: Counter[Unit]
    ) -> int:
        """
        :param lost_references: The number of parents every unit loses.
        :param new_references: The number of parents every existing unit gains.
        :return: The number of edges of the sum units that no parent reaches anymore,
            the units below them included once they have no parent left.
        """
        circuit = self.structure.circuit
        remaining = Counter(
            {
                unit: len(unit.parents) - lost + new_references[unit]
                for unit, lost in lost_references.items()
            }
        )
        unreachable = [unit for unit, count in remaining.items() if count == 0]
        result = 0
        while unreachable:
            unit = unreachable.pop()
            children = circuit.successors(unit=unit)
            if isinstance(unit, SumUnit):
                result += len(children)
            for child in children:
                if child not in remaining:
                    remaining[child] = len(child.parents) + new_references[child]
                remaining[child] -= 1
                if remaining[child] == 0:
                    unreachable.append(child)
        return result

    def remove_unreachable_units(
        self, *, root: SumUnit, flows: tuple[Flows, ...]
    ) -> None:
        """
        Remove the units the root does not reach anymore, and their edges from the
        flows.

        :param root: The root of the diagram.
        :param flows: Flows through the diagram, updated in place.
        """
        self.structure.remove_unreachable_units(root=root)
        for flows_of_rows in flows:
            flows_of_rows.forget_removed_units()


# %% operations


@dataclass(kw_only=True, frozen=True)
class Operation(ABC):
    """
    A split or clone of a diagram :cite:`liang2017learning`, given by the indices of its
    units so that repeating a search's operations in order repeats the search.
    """

    @abstractmethod
    def is_applicable(self, *, diagram: ProbabilisticSententialDecisionDiagram) -> bool:
        """
        :param diagram: A diagram.
        :return: Whether the units of the operation exist in the diagram and stand in
            the relation the operation needs.
        """

    @abstractmethod
    def effect(
        self,
        *,
        diagram: ProbabilisticSententialDecisionDiagram,
        flows: Flows,
        states: DistinctStates,
    ) -> OperationEffect:
        """
        :param diagram: A diagram the operation is applicable to.
        :param flows: The flows of the training rows through the diagram.
        :param states: The distinct training rows.
        :return: The change of the training log-likelihood and of the size that
            executing the operation makes, without executing it.
        """

    @abstractmethod
    def execute(
        self,
        *,
        diagram: ProbabilisticSententialDecisionDiagram,
        flows: tuple[Flows, ...] = (),
    ) -> None:
        """
        Change the structure of the diagram by the operation and remove the units no
        parent reaches anymore; the weights of new edges are those of their originals.

        :param diagram: A diagram the operation is applicable to.
        :param flows: Flows of rows through the diagram, updated in place to the
            changed diagram.
        """


@dataclass(kw_only=True, frozen=True)
class Split(Operation):
    """
    The split of an element on one variable of its left factor
    :cite:`liang2017learning`, algorithm 1: one element per state the left factor allows,
    each over a copy of the left factor constrained to the state and an unconstrained
    copy of the right factor.
    """

    decision_node: int
    """
    The index of the decision node of the element.
    """

    element: int
    """
    The index of the element.
    """

    column: int
    """
    The column of the variable of the left factor split on.
    """

    def is_applicable(self, *, diagram: ProbabilisticSententialDecisionDiagram) -> bool:
        decision_node = diagram.unit(index=self.decision_node)
        element = diagram.unit(index=self.element)
        return (
            decision_node is not None
            and element is not None
            and diagram.is_decision_node(unit=decision_node)
            and element in decision_node.subcircuits
            and len(self.split_states(diagram=diagram)) > 1
        )

    def split_states(
        self, *, diagram: ProbabilisticSententialDecisionDiagram
    ) -> list[int]:
        """
        :param diagram: A diagram.
        :return: The states the left factor of the element allows for the variable.
        """
        left_factor = diagram.element_factors(
            element=diagram.unit(index=self.element)
        ).left_factor
        support = diagram.structure.supports[left_factor.index]
        if self.column not in support.scope:
            return []
        return support.possible_states(
            column=self.column,
            number_of_states=diagram.structure.variable_states[
                self.column
            ].number_of_states,
        )

    def planned_elements(
        self, *, diagram: ProbabilisticSententialDecisionDiagram
    ) -> list[PlannedElement]:
        """
        :param diagram: A diagram the split is applicable to.
        :return: The planned new element of every state split on.
        """
        factors = diagram.element_factors(element=diagram.unit(index=self.element))
        result = []
        for state in self.split_states(diagram=diagram):
            planned: dict[SumUnit, PlannedCopy] = {}
            result.append(
                PlannedElement(
                    state=state,
                    left_factor=diagram.planned_copy(
                        unit=factors.left_factor,
                        assignment=StateAssignment(column=self.column, state=state),
                        depth=diagram.copy_depth,
                        planned=planned,
                    ),
                    right_factor=diagram.planned_copy(
                        unit=factors.right_factor,
                        assignment=None,
                        depth=diagram.copy_depth,
                        planned=planned,
                    ),
                )
            )
        return result

    def rows_of_state(
        self,
        *,
        diagram: ProbabilisticSententialDecisionDiagram,
        flows: Flows,
        state: int,
    ) -> npt.NDArray[np.int64]:
        """
        :param diagram: A diagram the split is applicable to.
        :param flows: Flows of rows through the diagram.
        :param state: A state split on.
        :return: The sorted rows flowing through the element in which the variable
            takes the state.
        """
        rows = flows.rows_of_edges[
            SumEdge(
                sum_unit=diagram.unit(index=self.decision_node),
                child=diagram.unit(index=self.element),
            )
        ]
        return rows[flows.states.states_by_column[self.column].take(rows) == state]

    def effect(
        self,
        *,
        diagram: ProbabilisticSententialDecisionDiagram,
        flows: Flows,
        states: DistinctStates,
    ) -> OperationEffect:
        decision_node = diagram.unit(index=self.decision_node)
        element = diagram.unit(index=self.element)
        simulated = SimulatedCopies(diagram=diagram, flows=flows)
        counts_of_new_elements = []
        for planned in self.planned_elements(diagram=diagram):
            state_rows = self.rows_of_state(
                diagram=diagram, flows=flows, state=planned.state
            )
            counts_of_new_elements.append(int(states.row_counts.take(state_rows).sum()))
            for factor in planned.factors():
                simulated.add(planned=factor, rows=state_rows)
        old_counts = diagram.counts_of_children(sum_unit=decision_node, flows=flows)
        position = decision_node.subcircuits.index(element)
        new_counts = ChildCounts(
            number_of_rows=old_counts.number_of_rows[:position]
            + old_counts.number_of_rows[position + 1 :]
            + counts_of_new_elements
        )
        return OperationEffect(
            log_likelihood_gain=simulated.log_likelihood_gain()
            + new_counts.log_likelihood(pseudocount=diagram.pseudocount)
            - old_counts.log_likelihood(pseudocount=diagram.pseudocount),
            size_increase=simulated.new_edges
            + len(counts_of_new_elements)
            - 1
            - diagram.removed_edges(
                lost_references=Counter({element: 1}),
                new_references=simulated.new_references,
            ),
        )

    def execute(
        self,
        *,
        diagram: ProbabilisticSententialDecisionDiagram,
        flows: tuple[Flows, ...] = (),
    ) -> None:
        root = diagram.root
        decision_node = diagram.unit(index=self.decision_node)
        element = diagram.unit(index=self.element)
        planned_elements = self.planned_elements(diagram=diagram)
        copies = [
            copy
            for planned in planned_elements
            for factor in planned.factors()
            for copy in factor.planned_copies()
        ]
        rows_of_states = [
            [
                self.rows_of_state(
                    diagram=diagram, flows=flows_of_rows, state=planned.state
                )
                for planned in planned_elements
            ]
            for flows_of_rows in flows
        ]
        routed = [
            RoutedRows.from_parts(
                parts=[
                    factor.routed_rows(rows=state_rows, flows=flows_of_rows)
                    for planned, state_rows in zip(planned_elements, rows_of_flows)
                    for factor in planned.factors()
                ]
            )
            for flows_of_rows, rows_of_flows in zip(flows, rows_of_states)
        ]
        built = MaterializedCopies()
        new_elements = [
            diagram.structure.new_product(
                children=[
                    diagram.materialized(planned=factor, built=built)
                    for factor in planned.factors()
                ]
            )
            for planned in planned_elements
        ]
        for new_element in new_elements:
            decision_node.add_subcircuit(subcircuit=new_element, log_weight=0.0)
        for flows_of_rows, routed_of_flows, rows_of_flows in zip(
            flows, routed, rows_of_states
        ):
            built.update_flows(
                flows=flows_of_rows, copies=copies, routed=routed_of_flows
            )
            for new_element, state_rows in zip(new_elements, rows_of_flows):
                flows_of_rows.set_rows(
                    edge=SumEdge(sum_unit=decision_node, child=new_element),
                    rows=state_rows,
                )
            flows_of_rows.remove_edge(
                edge=SumEdge(sum_unit=decision_node, child=element)
            )
        diagram.structure.circuit.remove_edge(parent=decision_node, child=element)
        diagram.remove_unreachable_units(root=root, flows=flows)


@dataclass(kw_only=True)
class PlannedElement:
    """
    The new element a split adds for one state of the variable split on.
    """

    state: int
    """
    The state.
    """

    left_factor: PlannedCopy
    """
    The planned copy of the left factor of the element split, constrained to the state.
    """

    right_factor: PlannedCopy
    """
    The planned unconstrained copy of the right factor of the element split.
    """

    def factors(self) -> list[PlannedCopy]:
        """
        :return: The left and the right factor, in this order.
        """
        return [self.left_factor, self.right_factor]


@dataclass(kw_only=True, frozen=True)
class Clone(Operation):
    """
    The clone of a decision node :cite:`liang2017learning`, algorithm 2: an
    unconstrained copy of the node to which some of its parent elements are redirected.
    """

    decision_node: int
    """
    The index of the decision node cloned.
    """

    parents: tuple[int, ...]
    """
    The indices of the parent elements redirected to the copy.
    """

    def is_applicable(self, *, diagram: ProbabilisticSententialDecisionDiagram) -> bool:
        decision_node = diagram.unit(index=self.decision_node)
        if decision_node is None or not diagram.is_decision_node(unit=decision_node):
            return False
        parents = set(decision_node.parents)
        return len(self.parents) < len(parents) and all(
            diagram.unit(index=parent) in parents for parent in self.parents
        )

    def effect(
        self,
        *,
        diagram: ProbabilisticSententialDecisionDiagram,
        flows: Flows,
        states: DistinctStates,
    ) -> OperationEffect:
        return CloneSimulation(
            diagram=diagram,
            decision_node=diagram.unit(index=self.decision_node),
            flows=flows,
        ).effect(parents=self.parents)

    def execute(
        self,
        *,
        diagram: ProbabilisticSententialDecisionDiagram,
        flows: tuple[Flows, ...] = (),
    ) -> None:
        root = diagram.root
        decision_node = diagram.unit(index=self.decision_node)
        parents = [diagram.unit(index=parent) for parent in self.parents]
        planned = diagram.planned_copy(
            unit=decision_node,
            assignment=None,
            depth=diagram.copy_depth,
            planned={},
        )
        routed = [
            planned.routed_rows(
                rows=np.sort(
                    np.concatenate(
                        [
                            flows_of_rows.rows_of_edges[
                                SumEdge(sum_unit=parent.parents[0], child=parent)
                            ]
                            for parent in parents
                        ]
                    )
                ),
                flows=flows_of_rows,
            )
            for flows_of_rows in flows
        ]
        built = MaterializedCopies()
        copy = diagram.materialized(planned=planned, built=built)
        for flows_of_rows, routed_of_flows in zip(flows, routed):
            built.update_flows(
                flows=flows_of_rows,
                copies=planned.planned_copies(),
                routed=routed_of_flows,
            )
        for parent in parents:
            diagram.structure.circuit.remove_edge(parent=parent, child=decision_node)
            parent.add_subcircuit(subcircuit=copy)
        diagram.remove_unreachable_units(root=root, flows=flows)
