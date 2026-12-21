"""
LearnPSDD :cite:`liang2017learning`: greedy structure learning of probabilistic
sentential decision diagrams, starting from the fully factorized distribution over a
variable tree learned bottom up and applying the split or clone with the most log-
likelihood gained per parameter added.
"""

from __future__ import annotations

# %% imports
import itertools
import time
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import numpy.typing as npt
from sortedcontainers import SortedSet

from krrood.probabilistic_models.adapters.circuit_representations import (
    CircuitRepresentations,
)
from krrood.probabilistic_models.learning.structure.exceptions import (
    NoRowsToFitError,
)
from krrood.probabilistic_models.learning.structure.learn_probabilistic_sentential_decision_diagram.probabilistic_sentential_decision_diagram import (
    ChildCounts,
    Clone,
    CloneSimulation,
    Operation,
    OperationEffect,
    ProbabilisticSententialDecisionDiagram,
    Split,
)
from krrood.probabilistic_models.learning.structure.learn_probabilistic_sentential_decision_diagram.variable_tree_induction import (
    BottomUpVariableTreeInduction,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
    MutualInformationEstimator,
)
from krrood.probabilistic_models.learning.structure.region_graph.variable_tree import (
    VariableTree,
)
from krrood.probabilistic_models.learning.structure.strudel.strudel import (
    DistinctStates,
    Flows,
    SumEdge,
)
from krrood.probabilistic_models.learning.structure.variable_states import (
    StateDiscretization,
    VariableStates,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProductUnit,
    SumUnit,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)


# %% candidate operations


@dataclass(kw_only=True)
class ScoredOperation:
    """
    An operation with its effect when it was last simulated.
    """

    operation: Operation
    """
    The operation.
    """

    effect: OperationEffect
    """
    The effect of the operation.
    """


@dataclass(kw_only=True, frozen=True)
class CandidateKey:
    """
    The unit whose best operation of one type a candidate is.
    """

    operation_type: type[Operation]
    """
    The type of the operation.
    """

    unit_index: int
    """
    The index of the unit the operation acts on: the element of a split, the decision
    node of a clone.
    """


@dataclass(kw_only=True, frozen=True)
class DecisionNodeSignature:
    """
    What the candidate operations of a decision node depend on directly; while it stays
    the same, its candidates need no new simulation.
    """

    children: tuple[int, ...]
    """
    The indices of the elements.
    """

    counts_of_children: ChildCounts
    """
    The number of training rows flowing through every element.
    """

    parents: tuple[int, ...]
    """
    The indices of the parent elements, ascending.
    """


@dataclass(kw_only=True)
class OperationQueue:
    """
    The best split of every element and the best clone of every decision node of a
    diagram, simulated again only where the rows or parents of a decision node changed.
    """

    maximum_clone_parents: int
    """
    The most parents a clone redirects to the copy.
    """

    candidates: dict[CandidateKey, ScoredOperation] = field(default_factory=dict)
    """
    The best operation of every element (splits) and decision node (clones).
    """

    signatures: dict[int, DecisionNodeSignature] = field(default_factory=dict)
    """
    The signature of every decision node when its candidates were last simulated, by its
    index.
    """

    deadline: float | None = None
    """
    The value of :func:`time.perf_counter` after which no further operation is
    simulated, no limit if ``None``.
    """

    def is_out_of_time(self) -> bool:
        """
        :return: Whether the :attr:`deadline` has passed.
        """
        return self.deadline is not None and time.perf_counter() >= self.deadline

    def update(
        self,
        *,
        diagram: ProbabilisticSententialDecisionDiagram,
        flows: Flows,
        states: DistinctStates,
    ) -> None:
        """
        Simulate the candidates of every decision node whose children, rows or parents
        changed since the last update, until the :attr:`deadline`, and forget those of
        removed units.

        :param diagram: The diagram.
        :param flows: The flows of the training rows through it.
        :param states: The distinct training rows.
        """
        graph = diagram.structure.circuit.graph
        signatures = {}
        for index in graph.node_indices():
            unit = graph[index]
            if not diagram.is_decision_node(unit=unit):
                continue
            signatures[index] = DecisionNodeSignature(
                children=tuple(child.index for child in unit.subcircuits),
                counts_of_children=diagram.counts_of_children(
                    sum_unit=unit, flows=flows
                ),
                parents=tuple(sorted(parent.index for parent in unit.parents)),
            )
        simulated = {}
        for index, signature in signatures.items():
            if self.signatures.get(index) == signature:
                simulated[index] = signature
                continue
            if self.is_out_of_time():
                continue
            simulated[index] = signature
            decision_node = graph[index]
            for element in decision_node.subcircuits:
                self.store(
                    key=CandidateKey(operation_type=Split, unit_index=element.index),
                    scored=self.best_split(
                        diagram=diagram,
                        decision_node=decision_node,
                        element=element,
                        flows=flows,
                        states=states,
                    ),
                )
            self.store(
                key=CandidateKey(operation_type=Clone, unit_index=index),
                scored=self.best_clone(
                    diagram=diagram,
                    decision_node=decision_node,
                    flows=flows,
                    states=states,
                ),
            )
        self.signatures = simulated
        self.candidates = {
            key: scored
            for key, scored in self.candidates.items()
            if scored.operation.is_applicable(diagram=diagram)
        }

    def store(self, *, key: CandidateKey, scored: ScoredOperation | None) -> None:
        """
        :param key: The unit and the type of operation.
        :param scored: The best operation of the unit, ``None`` if it has none.
        """
        if scored is None:
            self.candidates.pop(key, None)
            return
        self.candidates[key] = scored

    def best_split(
        self,
        *,
        diagram: ProbabilisticSententialDecisionDiagram,
        decision_node: SumUnit,
        element: ProductUnit,
        flows: Flows,
        states: DistinctStates,
    ) -> ScoredOperation | None:
        """
        :return: The split of the element on one variable of its left factor with the
            highest score, the first column among several; ``None`` if no row flows
            through the element or no variable of the left factor can take more than one
            state.
        """
        if flows.counts_of_edges[SumEdge(sum_unit=decision_node, child=element)] == 0:
            return None
        left_factor = diagram.element_factors(element=element).left_factor
        splits = [
            Split(
                decision_node=decision_node.index,
                element=element.index,
                column=column,
            )
            for column in sorted(diagram.structure.supports[left_factor.index].scope)
        ]
        return self.best(
            operations=[
                split for split in splits if split.is_applicable(diagram=diagram)
            ],
            diagram=diagram,
            flows=flows,
            states=states,
        )

    def best_clone(
        self,
        *,
        diagram: ProbabilisticSententialDecisionDiagram,
        decision_node: SumUnit,
        flows: Flows,
        states: DistinctStates,
    ) -> ScoredOperation | None:
        """
        :return: The clone of the decision node with the highest score among those that
            redirect at most :attr:`maximum_clone_parents` of its parents and not all of
            them; ``None`` for a node with fewer than two parents, no rows or no
            parameter to learn.
        """
        parents = sorted(parent.index for parent in decision_node.parents)
        if (
            len(parents) < 2
            or diagram.counts_of_children(sum_unit=decision_node, flows=flows).total
            == 0
            or diagram.is_fixed(unit=decision_node)
        ):
            return None
        simulation = CloneSimulation(
            diagram=diagram, decision_node=decision_node, flows=flows
        )
        scored = []
        for size in range(1, min(self.maximum_clone_parents, len(parents) - 1) + 1):
            for redirected in itertools.combinations(parents, size):
                if self.is_out_of_time():
                    break
                scored.append(
                    ScoredOperation(
                        operation=Clone(
                            decision_node=decision_node.index, parents=redirected
                        ),
                        effect=simulation.effect(parents=redirected),
                    )
                )
        return self.highest_scored(scored=scored)

    def best(
        self,
        *,
        operations: list[Operation],
        diagram: ProbabilisticSententialDecisionDiagram,
        flows: Flows,
        states: DistinctStates,
    ) -> ScoredOperation | None:
        """
        :param operations: Operations applicable to the diagram.
        :return: The operation of the highest score among those simulated before the
            :attr:`deadline`, the first among several; ``None`` for no operation.
        """
        scored = []
        for operation in operations:
            if self.is_out_of_time():
                break
            scored.append(
                ScoredOperation(
                    operation=operation,
                    effect=operation.effect(
                        diagram=diagram, flows=flows, states=states
                    ),
                )
            )
        return self.highest_scored(scored=scored)

    @staticmethod
    def highest_scored(*, scored: list[ScoredOperation]) -> ScoredOperation | None:
        """
        :param scored: Scored operations.
        :return: The operation of the highest score, the first among several; ``None``
            for no operation.
        """
        if not scored:
            return None
        return max(scored, key=lambda candidate: candidate.effect.score)

    def best_candidate(
        self,
        *,
        diagram: ProbabilisticSententialDecisionDiagram,
        flows: Flows,
        states: DistinctStates,
    ) -> ScoredOperation | None:
        """
        :return: The candidate of the highest score after simulating it again on the
            current diagram, so that no stored score of another candidate is higher;
            ``None`` if no candidate is left or the :attr:`deadline` has passed.
        """
        while self.candidates and not self.is_out_of_time():
            key = max(
                self.candidates, key=lambda key: self.candidates[key].effect.score
            )
            stored = self.candidates[key]
            current = ScoredOperation(
                operation=stored.operation,
                effect=stored.operation.effect(
                    diagram=diagram, flows=flows, states=states
                ),
            )
            if current.effect.score >= stored.effect.score or np.isclose(
                current.effect.score, stored.effect.score
            ):
                return current
            self.candidates[key] = current
        return None

    def best_gaining_candidate(
        self,
        *,
        diagram: ProbabilisticSententialDecisionDiagram,
        flows: Flows,
        states: DistinctStates,
    ) -> ScoredOperation | None:
        """
        :return: The :meth:`best_candidate` if its score is positive; otherwise the best
            candidate after simulating every candidate of the diagram again, if its score
            is positive; ``None`` if no operation gains.
        """
        best = self.best_candidate(diagram=diagram, flows=flows, states=states)
        if best is None or best.effect.score <= 0:
            self.signatures = {}
            self.update(diagram=diagram, flows=flows, states=states)
            best = self.best_candidate(diagram=diagram, flows=flows, states=states)
        if best is None or best.effect.score <= 0:
            return None
        return best


# %% LearnPSDD


@dataclass(kw_only=True)
class SearchHistory:
    """
    The operations of a search and the validation log-likelihoods they led to.
    """

    operations: list[Operation] = field(default_factory=list)
    """
    The operations made, in order.
    """

    mean_validation_log_likelihoods: list[float] = field(default_factory=list)
    """
    The mean log-likelihood of the validation rows before the first operation and after
    every operation.
    """

    def best_operations(self) -> list[Operation]:
        """
        :return: The operations up to the one after which the validation log-likelihood
            was highest, none if it was highest before the first.
        """
        return self.operations[: int(np.argmax(self.mean_validation_log_likelihoods))]


@dataclass(kw_only=True)
class ProbabilisticSententialDecisionDiagramRun:
    """
    The circuit LearnPSDD learned and the validation log-likelihoods of its search.
    """

    circuit: LayeredProbabilisticCircuit
    """
    The circuit after the operation with the highest validation log-likelihood, numpy
    parameters.
    """

    mean_validation_log_likelihoods: list[float]
    """
    The mean log-likelihood of the validation rows before the first operation and after
    every operation of the search.
    """


@dataclass(kw_only=True)
class LearnProbabilisticSententialDecisionDiagram(StateDiscretization):
    """
    Learns a probabilistic sentential decision diagram :cite:`liang2017learning`: the
    fully factorized distribution over a variable tree induced bottom up, grown greedily
    by the split or clone with the most training log-likelihood gained per parameter
    added.
    """

    mutual_information: MutualInformationEstimator = field(
        default_factory=BinnedMutualInformation
    )
    """
    The estimator of the mutual information the variable tree is induced from.
    """

    variable_tree_induction: BottomUpVariableTreeInduction = field(
        default_factory=BottomUpVariableTreeInduction
    )
    """
    The induction of the variable tree.
    """

    pseudocount: float = 1.0
    """
    The count added to every edge of a sum unit when its weights are estimated.
    """

    copy_depth: int = 3
    """
    The levels of decision nodes an operation copies below the nodes it copies anyway.
    """

    maximum_clone_parents: int = 3
    """
    The most parents a clone redirects to the copy.
    """

    validation_tolerance: float = 1e-5
    """
    The change of the summed validation log-likelihood by one operation at or below
    which the search has stagnated and stops.
    """

    maximum_operations: int | None = None
    """
    The most operations the search makes, no limit if ``None``.
    """

    maximum_units: int = 150_000
    """
    The size of the circuit at which the search stops.
    """

    maximum_duration: timedelta | None = None
    """
    The time after which the search makes no further operation, no limit if ``None``.
    """

    def learn(
        self,
        *,
        variables: SortedSet,
        data: npt.NDArray[np.float64],
        validation_data: npt.NDArray[np.float64],
    ) -> ProbabilisticSententialDecisionDiagramRun:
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
        variable_tree = self.variable_tree_induction.variable_tree(
            variables=variables,
            mutual_information=self.mutual_information.estimate(
                variables=variables, data=data
            ),
        )
        history = SearchHistory()
        searched = self.searched_diagram(
            variable_tree=variable_tree,
            variable_states=variable_states,
            states=states,
            validation_states=validation_states,
            history=history,
        )
        best_operations = history.best_operations()
        if len(best_operations) != len(history.operations):
            searched = self.replayed_search(
                variable_tree=variable_tree,
                variable_states=variable_states,
                states=states,
                operations=best_operations,
            )
        return ProbabilisticSententialDecisionDiagramRun(
            circuit=CircuitRepresentations().convert(
                circuit=searched.structure.circuit,
                representation=LayeredProbabilisticCircuit,
            ),
            mean_validation_log_likelihoods=history.mean_validation_log_likelihoods,
        )

    def initial_diagram(
        self, *, variable_tree: VariableTree, variable_states: list[VariableStates]
    ) -> ProbabilisticSententialDecisionDiagram:
        """
        :param variable_tree: The variable tree.
        :param variable_states: The states of every variable, one per column.
        :return: The fully factorized diagram over the variable tree.
        """
        return ProbabilisticSententialDecisionDiagram.from_variable_tree(
            variable_tree=variable_tree,
            variable_states=variable_states,
            copy_depth=self.copy_depth,
            pseudocount=self.pseudocount,
        )

    def searched_diagram(
        self,
        *,
        variable_tree: VariableTree,
        variable_states: list[VariableStates],
        states: DistinctStates,
        validation_states: DistinctStates,
        history: SearchHistory,
    ) -> ProbabilisticSententialDecisionDiagram:
        """
        :param variable_tree: The variable tree the search starts from.
        :param variable_states: The states of every variable, one per column.
        :param states: The distinct training rows.
        :param validation_states: The distinct validation rows.
        :param history: Extended by every operation and the validation log-likelihood
            before the first operation and after every operation.
        :return: The diagram after the last operation, when the validation
            log-likelihood stagnated, no operation gains, the circuit reached
            :attr:`maximum_units`, :attr:`maximum_duration` passed or the operations
            reached :attr:`maximum_operations`.
        """
        start = time.perf_counter()
        result = self.initial_diagram(
            variable_tree=variable_tree, variable_states=variable_states
        )
        scores = history.mean_validation_log_likelihoods
        flows = result.structure.fit(states=states, pseudocount=self.pseudocount)
        validation_flows = result.structure.flows(states=validation_states)
        scores.append(
            validation_flows.log_likelihood() / validation_states.number_of_rows
        )
        queue = OperationQueue(
            maximum_clone_parents=self.maximum_clone_parents,
            deadline=(
                None
                if self.maximum_duration is None
                else start + self.maximum_duration.total_seconds()
            ),
        )
        while not self.is_finished(
            diagram=result,
            operations=history.operations,
            elapsed=timedelta(seconds=time.perf_counter() - start),
        ):
            queue.update(diagram=result, flows=flows, states=states)
            best = queue.best_gaining_candidate(
                diagram=result, flows=flows, states=states
            )
            if best is None:
                break
            best.operation.execute(diagram=result, flows=(flows, validation_flows))
            history.operations.append(best.operation)
            result.structure.estimate_parameters(
                flows=flows, pseudocount=self.pseudocount
            )
            scores.append(
                validation_flows.log_likelihood() / validation_states.number_of_rows
            )
            change = (scores[-1] - scores[-2]) * validation_states.number_of_rows
            if abs(change) <= self.validation_tolerance:
                break
        return result

    def is_finished(
        self,
        *,
        diagram: ProbabilisticSententialDecisionDiagram,
        operations: list[Operation],
        elapsed: timedelta,
    ) -> bool:
        """
        :param diagram: The diagram searched.
        :param operations: The operations made so far.
        :param elapsed: The time the search has taken so far.
        :return: Whether the search has reached one of its limits.
        """
        return (
            (
                self.maximum_operations is not None
                and len(operations) >= self.maximum_operations
            )
            or len(diagram.structure.circuit.graph) >= self.maximum_units
            or (self.maximum_duration is not None and elapsed >= self.maximum_duration)
        )

    def replayed_search(
        self,
        *,
        variable_tree: VariableTree,
        variable_states: list[VariableStates],
        states: DistinctStates,
        operations: list[Operation],
    ) -> ProbabilisticSententialDecisionDiagram:
        """
        :param variable_tree: The variable tree the search started from.
        :param variable_states: The states of every variable, one per column.
        :param states: The distinct training rows.
        :param operations: The first operations of the search, in order.
        :return: The diagram of the search after those operations, its parameters
            estimated from the training rows.
        """
        result = self.initial_diagram(
            variable_tree=variable_tree, variable_states=variable_states
        )
        for operation in operations:
            operation.execute(diagram=result)
        result.structure.fit(states=states, pseudocount=self.pseudocount)
        return result
