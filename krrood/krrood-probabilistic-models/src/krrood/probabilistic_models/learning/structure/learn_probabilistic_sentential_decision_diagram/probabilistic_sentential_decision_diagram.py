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

from krrood.probabilistic_models.learning.structure.learn_probabilistic_sentential_decision_diagram.vtree import (
    Vtree,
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
    The prime and sub of a new element, each an existing unit or a planned copy; empty
    for a leaf.
    """


@dataclass(kw_only=True, eq=False)
class PlannedCopy:
    """
    A copy of a decision node or terminal that an operation will add, planned without
    changing the circuit.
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
        incoming: Counter[int] = Counter()
        found = {id(self): self}
        stack = [self]
        while stack:
            for factor in stack.pop().planned_factors():
                incoming[id(factor)] += 1
                if id(factor) not in found:
                    found[id(factor)] = factor
                    stack.append(factor)
        result = []
        ready = [self]
        while ready:
            planned = ready.pop()
            result.append(planned)
            for factor in planned.planned_factors():
                incoming[id(factor)] -= 1
                if incoming[id(factor)] == 0:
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

    def routed_rows(
        self, *, rows: npt.NDArray[np.int64], flows: Flows
    ) -> dict[int, list[npt.NDArray[np.int64]]]:
        """
        :param rows: The distinct rows that enter this copy, sorted.
        :param flows: The flows of the rows through the diagram.
        :return: The sorted rows that this copy and every copy below it route to each
            of its children, in the order of the children, by the id of the copy.
        """
        rows_entering: dict[int, list[npt.NDArray[np.int64]]] = {id(self): [rows]}
        result = {}
        for copy in self.planned_copies():
            parts = rows_entering.pop(id(copy))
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
                        rows_entering.setdefault(id(factor), []).append(child_rows)
            result[id(copy)] = rows_of_children
        return result

    def routed_counts(
        self, *, rows: npt.NDArray[np.int64], flows: Flows
    ) -> dict[int, list[int]]:
        """
        :param rows: The distinct rows that enter this copy, sorted.
        :param flows: The flows of the rows through the diagram.
        :return: The number of rows that this copy and every copy below it route to
            each of its children, every distinct row counted as often as it occurs.
        """
        row_counts = flows.states.row_counts
        return {
            key: [int(row_counts.take(child_rows).sum()) for child_rows in routed]
            for key, routed in self.routed_rows(rows=rows, flows=flows).items()
        }


@dataclass(kw_only=True)
class MaterializedCopies:
    """
    The units that planned copies were added to the circuit as.
    """

    sums: dict[int, SumUnit] = field(default_factory=dict)
    """
    The copy of every planned copy, by the id of the planned copy.
    """

    children: dict[int, list[Unit]] = field(default_factory=dict)
    """
    The children of the copy of every planned copy, in the order of its planned
    children, by the id of the planned copy.
    """

    def update_flows(
        self,
        *,
        flows: Flows,
        copies: list[PlannedCopy],
        routed: dict[int, list[npt.NDArray[np.int64]]],
    ) -> None:
        """
        Move the routed rows from the edges of the originals to those of their copies.

        :param flows: The flows the rows were routed by, updated in place.
        :param copies: The planned copies, every one materialized.
        :param routed: The rows every planned copy routes to each of its children.
        """
        moved: dict[SumEdge, list[npt.NDArray[np.int64]]] = {}
        for copy in copies:
            for child, built_child, child_rows in zip(
                copy.children, self.children[id(copy)], routed[id(copy)]
            ):
                flows.set_rows(
                    edge=SumEdge(sum_unit=self.sums[id(copy)], child=built_child),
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

    counts: dict[int, list[int]] = field(default_factory=dict)
    """
    The number of rows every planned copy receives for each of its children, by the id
    of the copy; a copy without an entry receives none.
    """

    new_edges: int = 0
    """
    The number of edges of the copies.
    """

    new_references: Counter[Unit] = field(default_factory=Counter)
    """
    The number of new elements that have an existing unit as a factor, by that unit.
    """

    counts_of_originals: dict[int, list[int]] = field(default_factory=dict)
    """
    The number of rows flowing to every child of the copied units looked up so far, by
    the index of the unit.
    """

    log_likelihoods_of_originals: dict[int, float] = field(default_factory=dict)
    """
    The log-likelihood contribution of the rows at every copied unit looked up so far,
    by the index of the unit.
    """

    def counts_of_original(self, *, original: SumUnit) -> list[int]:
        """
        :param original: A copied unit.
        :return: The number of rows flowing to every child of it, in their order.
        """
        if original.index not in self.counts_of_originals:
            counts = self.diagram.counts_of_children(
                sum_unit=original, flows=self.flows
            )
            self.counts_of_originals[original.index] = counts
            self.log_likelihoods_of_originals[original.index] = (
                self.diagram.log_likelihood_of_counts(counts=counts)
            )
        return self.counts_of_originals[original.index]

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

    def add_counts(self, *, counts: dict[int, list[int]]) -> None:
        """
        :param counts: Further rows the planned copies receive for each of their
            children, by the id of the copy.
        """
        for key, added in counts.items():
            existing = self.counts.get(key)
            self.counts[key] = (
                added
                if existing is None
                else [first + second for first, second in zip(existing, added)]
            )

    def add(self, *, planned: PlannedCopy, rows: npt.NDArray[np.int64]) -> None:
        """
        :param planned: A planned copy.
        :param rows: The distinct rows that enter it, sorted.
        """
        self.add_structure(planned=planned)
        self.add_counts(counts=planned.routed_counts(rows=rows, flows=self.flows))

    def log_likelihood_gain(self) -> float:
        """
        :return: The log-likelihood contribution of the rows in the copies, by the
            parameters estimated from them, minus what the copied units lose once they
            keep only the rows not moved to their copies.
        """
        result = 0.0
        moved: dict[int, list[int]] = {}
        for copy in self.copies:
            counts = self.counts.get(id(copy))
            if counts is None:
                continue
            result += self.diagram.log_likelihood_of_counts(counts=counts)
            original = copy.original
            if original.index not in moved:
                moved[original.index] = list(self.counts_of_original(original=original))
            remaining = moved[original.index]
            for child, count in zip(copy.children, counts):
                remaining[child.position] -= count
        for index, remaining in moved.items():
            result -= self.log_likelihoods_of_originals[
                index
            ] - self.diagram.log_likelihood_of_counts(counts=remaining)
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
    def counts_of_parents(self) -> dict[int, dict[int, list[int]]]:
        """
        :return: The rows every copy receives from each parent element, as
            :meth:`PlannedCopy.routed_counts` gives them, by the index of the parent.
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
            log_likelihoods_of_originals=self.structure.log_likelihoods_of_originals,
        )
        for parent in parents:
            simulated.add_counts(counts=self.counts_of_parents[parent])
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


# %% diagram


@dataclass(kw_only=True)
class ProbabilisticSententialDecisionDiagram:
    """
    A probabilistic sentential decision diagram over the columns of rows: a smooth,
    deterministic circuit normalized for a vtree, whose decision nodes are sums over
    elements that each belong to one decision node and multiply a prime and a sub.
    """

    vtree: Vtree
    """
    The vtree the diagram is normalized for.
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
    def vtree_of_columns(self) -> dict[frozenset[int], Vtree]:
        """
        :return: The inner node of the vtree over every set of columns that an inner
            node of the vtree has.
        """
        return {node.columns: node for node in self.vtree.inner_nodes()}

    @classmethod
    def from_vtree(
        cls,
        *,
        vtree: Vtree,
        variable_states: list[VariableStates],
        copy_depth: int,
        pseudocount: float,
    ) -> ProbabilisticSententialDecisionDiagram:
        """
        :param vtree: A vtree over the variables.
        :param variable_states: The states of every variable, one per column.
        :param copy_depth: The levels of decision nodes an operation copies.
        :param pseudocount: The count added to every edge.
        :return: The fully factorized distribution compiled for the vtree: a decision
            node of one element per inner vtree node and a terminal per variable.
        """
        result = cls(
            vtree=vtree,
            structure=StructuredDeterministicCircuit(variable_states=variable_states),
            copy_depth=copy_depth,
            pseudocount=pseudocount,
        )
        result.compiled(vtree=vtree)
        return result

    def compiled(self, *, vtree: Vtree) -> SumUnit:
        """
        :param vtree: A node of the vtree.
        :return: A new terminal for a leaf, or a new decision node of one element
            multiplying the units compiled for the children.
        """
        if vtree.is_leaf:
            number_of_states = self.structure.variable_states[
                vtree.column
            ].number_of_states
            return self.structure.new_sum(
                log_weighted_children=[
                    (
                        -np.log(number_of_states),
                        self.structure.leaf(column=vtree.column, state=state),
                    )
                    for state in range(number_of_states)
                ]
            )
        element = self.structure.new_product(
            children=[
                self.compiled(vtree=vtree.left),
                self.compiled(vtree=vtree.right),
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

    def prime_and_sub(self, *, element: ProductUnit) -> tuple[SumUnit, SumUnit]:
        """
        :param element: An element of a decision node.
        :return: Its prime, over the left variables of the decision node's vtree node,
            and its sub.
        """
        scope = self.structure.supports[element.index].scope
        left_columns = self.vtree_of_columns[scope].left.columns
        [first, second] = element.subcircuits
        if self.structure.supports[first.index].scope == left_columns:
            return first, second
        return second, first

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

    def log_likelihood_of_counts(self, *, counts: list[int]) -> float:
        """
        :param counts: The number of rows flowing through every edge of a sum unit.
        :return: The summed log-likelihood contribution of those rows at the sum unit,
            by the weights the counts give with the pseudocount added.
        """
        total = sum(counts)
        if total == 0:
            return 0.0
        log_total = math.log(total + self.pseudocount * len(counts))
        return sum(
            count * (math.log(count + self.pseudocount) - log_total)
            for count in counts
            if count
        )

    @staticmethod
    def counts_of_children(*, sum_unit: SumUnit, flows: Flows) -> list[int]:
        """
        :param sum_unit: A sum unit.
        :param flows: The flows of the training rows.
        :return: The number of rows flowing to every child, in the order of the
            children.
        """
        return [
            flows.counts_of_edges[SumEdge(sum_unit=sum_unit, child=child)]
            for child in sum_unit.subcircuits
        ]

    # %% copies

    def planned_copy(
        self,
        *,
        unit: SumUnit,
        assignment: StateAssignment | None,
        depth: int,
        planned: dict[int, PlannedCopy],
    ) -> PlannedCopy:
        """
        Plan the partial copy of a unit :cite:`liang2017learning`, algorithm 3.

        :param unit: A decision node or terminal.
        :param assignment: The assignment the copy is constrained to, ``None`` for none.
        :param depth: The levels of decision nodes below the unit to copy even where
            the assignment does not require it.
        :param planned: The copies planned so far by the same copy, by original index.
        :return: The copy, with the children of the unit that agree with the assignment.
        """
        if unit.index in planned:
            return planned[unit.index]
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
        planned[unit.index] = PlannedCopy(original=unit, children=children)
        return planned[unit.index]

    def copied_factor(
        self,
        *,
        factor: SumUnit,
        assignment: StateAssignment | None,
        depth: int,
        planned: dict[int, PlannedCopy],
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
        if id(planned) in built.sums:
            return built.sums[id(planned)]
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
        built.children[id(planned)] = [child for _, child in log_weighted_children]
        built.sums[id(planned)] = self.structure.new_sum(
            log_weighted_children=log_weighted_children
        )
        return built.sums[id(planned)]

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
    The split of an element on one variable of its prime :cite:`liang2017learning`,
    algorithm 1: one element per state the prime allows, each over a copy of the prime
    constrained to the state and an unconstrained copy of the sub.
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
    The column of the variable of the prime split on.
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
        :return: The states the prime of the element allows for the variable.
        """
        prime, _ = diagram.prime_and_sub(element=diagram.unit(index=self.element))
        support = diagram.structure.supports[prime.index]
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
        prime, sub = diagram.prime_and_sub(element=diagram.unit(index=self.element))
        result = []
        for state in self.split_states(diagram=diagram):
            planned: dict[int, PlannedCopy] = {}
            result.append(
                PlannedElement(
                    state=state,
                    prime=diagram.planned_copy(
                        unit=prime,
                        assignment=StateAssignment(column=self.column, state=state),
                        depth=diagram.copy_depth,
                        planned=planned,
                    ),
                    sub=diagram.planned_copy(
                        unit=sub,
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
            simulated.add(planned=planned.prime, rows=state_rows)
            simulated.add(planned=planned.sub, rows=state_rows)
        old_counts = diagram.counts_of_children(sum_unit=decision_node, flows=flows)
        position = decision_node.subcircuits.index(element)
        new_counts = (
            old_counts[:position] + old_counts[position + 1 :] + counts_of_new_elements
        )
        return OperationEffect(
            log_likelihood_gain=simulated.log_likelihood_gain()
            + diagram.log_likelihood_of_counts(counts=new_counts)
            - diagram.log_likelihood_of_counts(counts=old_counts),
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
            for root_copy in (planned.prime, planned.sub)
            for copy in root_copy.planned_copies()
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
            {
                key: rows
                for planned, state_rows in zip(planned_elements, rows_of_flows)
                for root_copy in (planned.prime, planned.sub)
                for key, rows in root_copy.routed_rows(
                    rows=state_rows, flows=flows_of_rows
                ).items()
            }
            for flows_of_rows, rows_of_flows in zip(flows, rows_of_states)
        ]
        built = MaterializedCopies()
        new_elements = [
            diagram.structure.new_product(
                children=[
                    diagram.materialized(planned=planned.prime, built=built),
                    diagram.materialized(planned=planned.sub, built=built),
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

    prime: PlannedCopy
    """
    The planned copy of the prime, constrained to the state.
    """

    sub: PlannedCopy
    """
    The planned unconstrained copy of the sub.
    """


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
