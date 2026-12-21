"""
Tests of LearnPSDD: the split and clone operations of probabilistic sentential decision
diagrams, the simulation of their effect, and the greedy search.
"""

from __future__ import annotations

# %% imports
import time
from dataclasses import dataclass
from datetime import timedelta

import numpy as np
import pytest
from sortedcontainers import SortedSet

from krrood.probabilistic_models.learning.structure.exceptions import (
    NoRowsToFitError,
)
from krrood.probabilistic_models.learning.structure.learn_probabilistic_sentential_decision_diagram.learn_probabilistic_sentential_decision_diagram import (
    LearnProbabilisticSententialDecisionDiagram,
    OperationQueue,
)
from krrood.probabilistic_models.learning.structure.learn_probabilistic_sentential_decision_diagram.probabilistic_sentential_decision_diagram import (
    Clone,
    Operation,
    ProbabilisticSententialDecisionDiagram,
    Split,
)
from krrood.probabilistic_models.learning.structure.structured_deterministic_circuit import (
    DistinctStates,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProductUnit,
)
from ..test_hidden_chow_liu_tree.dependent_bits import DependentBits
from ..test_strudel.test_strudel import assert_valid_deterministic_circuit, layered


@dataclass(kw_only=True)
class TrainingRows:
    """
    Training rows and the variables of their columns.
    """

    variables: SortedSet
    """
    The variables, one per column.
    """

    data: np.ndarray
    """
    The rows.
    """


@pytest.fixture
def bits() -> DependentBits:
    """
    Six binary variables in three pairs that copy each other.
    """
    return DependentBits()


@pytest.fixture
def training_bits(bits) -> TrainingRows:
    """
    The rows of the bits.
    """
    return TrainingRows(variables=bits.variables, data=bits.rows())


@pytest.fixture
def validation_bits() -> DependentBits:
    """
    Validation rows of the same distribution.
    """
    return DependentBits(seed=1, number_of_rows=200)


def learner(*, copy_depth: int = 3) -> LearnProbabilisticSententialDecisionDiagram:
    """
    :param copy_depth: The levels of decision nodes an operation copies.
    :return: LearnPSDD with that copy depth.
    """
    return LearnProbabilisticSententialDecisionDiagram(copy_depth=copy_depth)


def distinct_states(
    *, learn: LearnProbabilisticSententialDecisionDiagram, training: TrainingRows
) -> DistinctStates:
    """
    :return: The distinct training rows.
    """
    return DistinctStates.from_states(
        states=learn.states_of_rows(
            variable_states=learn.variable_states_of_training_rows(
                variables=training.variables, data=training.data
            ),
            data=training.data,
        )
    )


def initial_diagram(
    *, learn: LearnProbabilisticSententialDecisionDiagram, training: TrainingRows
) -> ProbabilisticSententialDecisionDiagram:
    """
    :return: The fully factorized diagram over the variable tree of the training rows.
    """
    return learn.initial_structure(
        starting_point=learn.starting_point(
            variables=training.variables, data=training.data
        ),
        variable_states=learn.variable_states_of_training_rows(
            variables=training.variables, data=training.data
        ),
    )


def candidates(
    *,
    learn: LearnProbabilisticSententialDecisionDiagram,
    diagram: ProbabilisticSententialDecisionDiagram,
    states: DistinctStates,
    operation_type: type[Operation],
) -> list[Operation]:
    """
    :return: The best operation of the type for every unit that has one.
    """
    queue = OperationQueue(maximum_clone_parents=learn.maximum_clone_parents)
    flows = diagram.structure.fit(states=states, pseudocount=learn.pseudocount)
    queue.update(diagram=diagram, flows=flows, states=states)
    return [
        scored.operation
        for key, scored in sorted(
            queue.candidates.items(), key=lambda item: item[0].unit_index
        )
        if key.operation_type is operation_type
    ]


def grown_diagram(
    *,
    learn: LearnProbabilisticSententialDecisionDiagram,
    training: TrainingRows,
    number_of_splits: int,
) -> ProbabilisticSententialDecisionDiagram:
    """
    :return: The initial diagram after the first candidate split, taken again and again.
    """
    diagram = initial_diagram(learn=learn, training=training)
    states = distinct_states(learn=learn, training=training)
    for _ in range(number_of_splits):
        [first, *_] = candidates(
            learn=learn, diagram=diagram, states=states, operation_type=Split
        )
        first.execute(diagram=diagram)
    return diagram


def shared_diagram(
    *,
    learn: LearnProbabilisticSententialDecisionDiagram,
    training: TrainingRows,
    copy_depth: int,
) -> ProbabilisticSententialDecisionDiagram:
    """
    :return: The initial diagram after a minimal split of the root's element, whose
        constrained copies of the left factor share the decision nodes below that do not hold
        the variable split on, operating at the copy depth from then on.
    """
    result = initial_diagram(learn=learn, training=training)
    states = distinct_states(learn=learn, training=training)
    [root_split] = [
        split
        for split in candidates(
            learn=learn, diagram=result, states=states, operation_type=Split
        )
        if split.decision_node == result.root.index
    ]
    root_split.execute(diagram=result)
    result.copy_depth = copy_depth
    return result


def training_log_likelihood(
    *,
    diagram: ProbabilisticSententialDecisionDiagram,
    states: DistinctStates,
    pseudocount: float,
) -> float:
    """
    :return: The summed log-likelihood of the rows, the parameters estimated from them.
    """
    return diagram.structure.fit(
        states=states, pseudocount=pseudocount
    ).log_likelihood()


def assert_effect_is_exact(
    *,
    learn: LearnProbabilisticSententialDecisionDiagram,
    diagram: ProbabilisticSententialDecisionDiagram,
    states: DistinctStates,
    operation: Operation,
) -> None:
    """
    Assert that the simulated effect of the operation is the change its execution makes.
    """
    flows = diagram.structure.fit(states=states, pseudocount=learn.pseudocount)
    effect = operation.effect(diagram=diagram, flows=flows, states=states)
    log_likelihood_before = flows.log_likelihood()
    size_before = diagram.size()

    operation.execute(diagram=diagram)

    assert diagram.size() - size_before == effect.size_increase
    assert training_log_likelihood(
        diagram=diagram, states=states, pseudocount=learn.pseudocount
    ) - log_likelihood_before == pytest.approx(effect.log_likelihood_gain, abs=1e-8)


def assert_elements_have_one_decision_node(
    *, diagram: ProbabilisticSententialDecisionDiagram
) -> None:
    """
    Assert that every element is a child of exactly one decision node.
    """
    graph = diagram.structure.circuit.graph
    for index in graph.node_indices():
        if isinstance(graph[index], ProductUnit):
            assert graph.in_degree(index) == 1


# %% initial diagram


def test_initial_diagram_is_the_fully_factorized_distribution(bits, training_bits):
    """
    Before any operation the diagram multiplies the smoothed frequencies of the states
    of every variable.
    """
    learn = learner()
    diagram = initial_diagram(learn=learn, training=training_bits)
    states = distinct_states(learn=learn, training=training_bits)
    rows = bits.rows()

    log_likelihood = training_log_likelihood(
        diagram=diagram, states=states, pseudocount=learn.pseudocount
    )

    expected = 0.0
    for column in range(rows.shape[1]):
        counts = np.bincount(rows[:, column].astype(int), minlength=2)
        expected += float((counts * np.log((counts + 1) / (len(rows) + 2))).sum())
    assert log_likelihood == pytest.approx(expected)


def test_initial_diagram_is_normalized_for_its_variable_tree(bits, training_bits):
    """
    Every element multiplies a left factor over the variables of the left region of its
    decision node's region and a right factor over those of the right region.
    """
    learn = learner()
    diagram = initial_diagram(learn=learn, training=training_bits)
    supports = diagram.structure.supports
    graph = diagram.structure.circuit.graph

    elements = [
        graph[index]
        for index in graph.node_indices()
        if isinstance(graph[index], ProductUnit)
    ]

    assert len(elements) == bits.number_of_variables - 1
    for element in elements:
        scope = supports[element.index].scope
        left_columns = diagram.left_columns_of_inner_regions[scope]
        factors = diagram.element_factors(element=element)
        assert supports[factors.left_factor.index].scope == left_columns
        assert supports[factors.right_factor.index].scope == scope - left_columns
    assert_valid_deterministic_circuit(
        circuit=layered(circuit=diagram.structure), bits=bits
    )


# %% split


@pytest.mark.parametrize("copy_depth", [0, 1, 3])
def test_split_keeps_the_diagram_valid(bits, training_bits, copy_depth):
    """
    Splits keep the diagram decomposable, deterministic and normalized, and every
    element a child of one decision node.
    """
    learn = learner(copy_depth=copy_depth)

    diagram = grown_diagram(learn=learn, training=training_bits, number_of_splits=4)

    assert_valid_deterministic_circuit(
        circuit=layered(circuit=diagram.structure), bits=bits
    )
    assert_elements_have_one_decision_node(diagram=diagram)


def test_split_adds_one_element_per_state_of_the_variable(bits, training_bits):
    """
    A split replaces the element by one element per state the left factor allows, each
    left factor allowing only its state.
    """
    learn = learner(copy_depth=0)
    diagram = initial_diagram(learn=learn, training=training_bits)
    states = distinct_states(learn=learn, training=training_bits)
    [split, *_] = candidates(
        learn=learn, diagram=diagram, states=states, operation_type=Split
    )
    decision_node = diagram.unit(index=split.decision_node)

    split.execute(diagram=diagram)

    left_factors = [
        diagram.element_factors(element=element).left_factor
        for element in decision_node.subcircuits
    ]
    assert sorted(
        diagram.structure.supports[left_factor.index].possible_states(
            column=split.column, number_of_states=2
        )
        for left_factor in left_factors
    ) == [[0], [1]]


@pytest.mark.parametrize("copy_depth", [0, 1, 3])
def test_simulated_split_is_the_change_its_execution_makes(
    bits, training_bits, copy_depth
):
    """
    The simulated gain in log-likelihood and the simulated size added are those of the
    executed split, for every element's best split.
    """
    learn = learner(copy_depth=copy_depth)
    states = distinct_states(learn=learn, training=training_bits)
    reference = grown_diagram(learn=learn, training=training_bits, number_of_splits=2)
    splits = candidates(
        learn=learn, diagram=reference, states=states, operation_type=Split
    )

    assert splits
    for split in splits:
        diagram = grown_diagram(learn=learn, training=training_bits, number_of_splits=2)
        assert_effect_is_exact(
            learn=learn, diagram=diagram, states=states, operation=split
        )


@pytest.mark.parametrize("copy_depth", [0, 3])
def test_simulated_split_over_many_states_is_the_change_its_execution_makes(
    mixed_rows, mixed_variables, copy_depth
):
    """
    Over a continuous variable cut into intervals the simulated effect of every
    element's best split is that of the executed split, which makes one element per
    interval.
    """
    learn = LearnProbabilisticSententialDecisionDiagram(
        number_of_intervals=6, copy_depth=copy_depth
    )
    training = TrainingRows(variables=mixed_variables, data=mixed_rows[:800])
    states = distinct_states(learn=learn, training=training)
    splits = candidates(
        learn=learn,
        diagram=initial_diagram(learn=learn, training=training),
        states=states,
        operation_type=Split,
    )

    assert splits
    for split in splits:
        assert_effect_is_exact(
            learn=learn,
            diagram=initial_diagram(learn=learn, training=training),
            states=states,
            operation=split,
        )


# %% clone


@pytest.mark.parametrize("copy_depth", [0, 1, 3])
def test_simulated_clone_is_the_change_its_execution_makes(
    bits, training_bits, copy_depth
):
    """
    The simulated gain in log-likelihood and the simulated size added are those of the
    executed clone, for every decision node's best clone.
    """
    learn = learner(copy_depth=0)
    states = distinct_states(learn=learn, training=training_bits)
    reference = shared_diagram(
        learn=learn, training=training_bits, copy_depth=copy_depth
    )
    clones = candidates(
        learn=learn, diagram=reference, states=states, operation_type=Clone
    )

    assert clones
    for clone in clones:
        diagram = shared_diagram(
            learn=learn, training=training_bits, copy_depth=copy_depth
        )
        assert_effect_is_exact(
            learn=learn, diagram=diagram, states=states, operation=clone
        )


def test_clone_redirects_only_the_chosen_parents(bits, training_bits):
    """
    After a clone the redirected parents have the copy as a factor and the other parents
    keep the original, and the diagram stays valid.
    """
    learn = learner(copy_depth=0)
    states = distinct_states(learn=learn, training=training_bits)
    diagram = shared_diagram(learn=learn, training=training_bits, copy_depth=0)
    [clone, *_] = candidates(
        learn=learn, diagram=diagram, states=states, operation_type=Clone
    )
    original = diagram.unit(index=clone.decision_node)
    kept = [parent for parent in original.parents if parent.index not in clone.parents]

    clone.execute(diagram=diagram)

    assert sorted(parent.index for parent in original.parents) == sorted(
        parent.index for parent in kept
    )
    for parent in clone.parents:
        assert original not in diagram.unit(index=parent).subcircuits
    assert_valid_deterministic_circuit(
        circuit=layered(circuit=diagram.structure), bits=bits
    )
    assert_elements_have_one_decision_node(diagram=diagram)


# %% flows updated by operations


def assert_flows_follow_execution(
    *,
    diagram: ProbabilisticSententialDecisionDiagram,
    states: DistinctStates,
    operation: Operation,
) -> None:
    """
    Assert that the flows the operation updates while it executes are the flows of the
    changed diagram.
    """
    flows = diagram.structure.flows(states=states)

    operation.execute(diagram=diagram, flows=(flows,))

    expected = diagram.structure.flows(states=states)
    assert set(flows.rows_of_edges) == set(expected.rows_of_edges)
    for edge, rows in expected.rows_of_edges.items():
        assert flows.rows_of_edges[edge].tolist() == rows.tolist()
        assert flows.counts_of_edges[edge] == expected.counts_of_edges[edge]


@pytest.mark.parametrize("copy_depth", [0, 3])
def test_split_updates_the_flows_to_those_of_the_split_diagram(
    bits, training_bits, copy_depth
):
    """
    Every candidate split moves the rows of the flows to the edges they flow through in
    the split diagram.
    """
    learn = learner(copy_depth=copy_depth)
    states = distinct_states(learn=learn, training=training_bits)
    reference = grown_diagram(learn=learn, training=training_bits, number_of_splits=2)
    splits = candidates(
        learn=learn, diagram=reference, states=states, operation_type=Split
    )

    assert splits
    for split in splits:
        assert_flows_follow_execution(
            diagram=grown_diagram(
                learn=learn, training=training_bits, number_of_splits=2
            ),
            states=states,
            operation=split,
        )


@pytest.mark.parametrize("copy_depth", [0, 3])
def test_clone_updates_the_flows_to_those_of_the_cloned_diagram(
    bits, training_bits, copy_depth
):
    """
    Every candidate clone moves the rows of the flows to the edges they flow through in
    the cloned diagram.
    """
    learn = learner(copy_depth=0)
    states = distinct_states(learn=learn, training=training_bits)
    reference = shared_diagram(
        learn=learn, training=training_bits, copy_depth=copy_depth
    )
    clones = candidates(
        learn=learn, diagram=reference, states=states, operation_type=Clone
    )

    assert clones
    for clone in clones:
        assert_flows_follow_execution(
            diagram=shared_diagram(
                learn=learn, training=training_bits, copy_depth=copy_depth
            ),
            states=states,
            operation=clone,
        )


# %% weights estimated after operations


def assert_changed_sum_units_hold_every_new_weight(
    *,
    learn: LearnProbabilisticSententialDecisionDiagram,
    diagram: ProbabilisticSententialDecisionDiagram,
    states: DistinctStates,
    operation: Operation,
) -> None:
    """
    Assert that estimating the weights of the sum units the operation reports as changed
    gives every edge the weight that estimating every sum unit gives.
    """
    flows = diagram.structure.fit(states=states, pseudocount=learn.pseudocount)

    changed = operation.execute(diagram=diagram, flows=(flows,))
    diagram.structure.estimate_weights(
        sum_units=changed, flows=flows, pseudocount=learn.pseudocount
    )

    graph = diagram.structure.circuit.graph
    weights = {
        (parent, child): weight for parent, child, weight in graph.weighted_edge_list()
    }
    diagram.structure.fit(states=states, pseudocount=learn.pseudocount)
    expected = {
        (parent, child): weight for parent, child, weight in graph.weighted_edge_list()
    }
    assert weights == pytest.approx(expected)


@pytest.mark.parametrize("copy_depth", [0, 3])
def test_a_split_reports_every_sum_unit_whose_weights_it_changes(
    training_bits, copy_depth
):
    """
    Re-estimating only the sum units a split reports gives the weights of the whole
    split diagram.
    """
    learn = learner(copy_depth=copy_depth)
    states = distinct_states(learn=learn, training=training_bits)
    reference = grown_diagram(learn=learn, training=training_bits, number_of_splits=2)
    splits = candidates(
        learn=learn, diagram=reference, states=states, operation_type=Split
    )

    assert splits
    for split in splits:
        assert_changed_sum_units_hold_every_new_weight(
            learn=learn,
            diagram=grown_diagram(
                learn=learn, training=training_bits, number_of_splits=2
            ),
            states=states,
            operation=split,
        )


@pytest.mark.parametrize("copy_depth", [0, 3])
def test_a_clone_reports_every_sum_unit_whose_weights_it_changes(
    training_bits, copy_depth
):
    """
    Re-estimating only the sum units a clone reports gives the weights of the whole
    cloned diagram.
    """
    learn = learner(copy_depth=0)
    states = distinct_states(learn=learn, training=training_bits)
    reference = shared_diagram(
        learn=learn, training=training_bits, copy_depth=copy_depth
    )
    clones = candidates(
        learn=learn, diagram=reference, states=states, operation_type=Clone
    )

    assert clones
    for clone in clones:
        assert_changed_sum_units_hold_every_new_weight(
            learn=learn,
            diagram=shared_diagram(
                learn=learn, training=training_bits, copy_depth=copy_depth
            ),
            states=states,
            operation=clone,
        )


# %% candidate queue


def test_queue_simulates_nothing_once_its_deadline_has_passed(training_bits):
    """
    A queue whose deadline has passed simulates no operation, so an update cannot run
    past the time limit of the search.
    """
    learn = learner()
    diagram = initial_diagram(learn=learn, training=training_bits)
    states = distinct_states(learn=learn, training=training_bits)
    queue = OperationQueue(
        maximum_clone_parents=learn.maximum_clone_parents,
        deadline=time.perf_counter() - 1.0,
    )

    queue.update(
        diagram=diagram,
        flows=diagram.structure.fit(states=states, pseudocount=learn.pseudocount),
        states=states,
    )

    assert queue.candidates == {}
    assert queue.signatures == {}


def test_stale_candidates_are_simulated_again_before_the_search_stops(training_bits):
    """
    When every stored score says no operation gains, every candidate is simulated again,
    and the best of them is returned if it gains.
    """
    learn = learner()
    diagram = initial_diagram(learn=learn, training=training_bits)
    states = distinct_states(learn=learn, training=training_bits)
    flows = diagram.structure.fit(states=states, pseudocount=learn.pseudocount)
    fresh = OperationQueue(maximum_clone_parents=learn.maximum_clone_parents)
    fresh.update(diagram=diagram, flows=flows, states=states)
    expected = fresh.best_candidate(diagram=diagram, flows=flows, states=states)
    stale = OperationQueue(maximum_clone_parents=learn.maximum_clone_parents)
    stale.update(diagram=diagram, flows=flows, states=states)
    stale.candidates = {}

    best = stale.best_gaining_candidate(diagram=diagram, flows=flows, states=states)

    assert best.operation == expected.operation
    assert best.effect.score == expected.effect.score > 0


# %% search


def test_learned_circuit_is_valid_and_deterministic(bits, validation_bits):
    """
    The learned circuit is decomposable, deterministic and normalized.
    """
    run = LearnProbabilisticSententialDecisionDiagram(maximum_operations=15).learn(
        variables=bits.variables,
        data=bits.rows(),
        validation_data=validation_bits.rows(),
    )

    assert_valid_deterministic_circuit(circuit=run.circuit, bits=bits)


def test_learned_circuit_has_the_best_validation_log_likelihood(bits, validation_bits):
    """
    The learned circuit is the one with the best validation log-likelihood of the
    search, not necessarily the last one.
    """
    run = LearnProbabilisticSententialDecisionDiagram(maximum_operations=30).learn(
        variables=bits.variables,
        data=bits.rows(),
        validation_data=validation_bits.rows(),
    )

    log_likelihood = run.circuit.log_likelihood(events=validation_bits.rows()).mean()
    assert log_likelihood == pytest.approx(max(run.mean_validation_log_likelihoods))
    assert (
        max(run.mean_validation_log_likelihoods)
        > run.mean_validation_log_likelihoods[0]
    )


def test_search_makes_at_most_the_maximum_operations(bits, validation_bits):
    """
    The search stops after the most operations it may make.
    """
    run = LearnProbabilisticSententialDecisionDiagram(
        maximum_operations=3, patience=4
    ).learn(
        variables=bits.variables,
        data=bits.rows(),
        validation_data=validation_bits.rows(),
    )

    assert len(run.mean_validation_log_likelihoods) == 3 + 1


def test_search_stops_after_patience_operations_without_improvement(
    bits, validation_bits
):
    """
    The search stops once the best validation log-likelihood lies the patience back.
    """
    patience = 2
    scores = (
        LearnProbabilisticSententialDecisionDiagram(patience=patience)
        .learn(
            variables=bits.variables,
            data=bits.rows(),
            validation_data=validation_bits.rows(),
        )
        .mean_validation_log_likelihoods
    )

    assert len(scores) - 1 - int(np.argmax(scores)) == patience


def test_search_makes_no_operation_once_its_time_has_passed(bits, validation_bits):
    """
    With no time to search, the learned circuit is the fully factorized one.
    """
    run = LearnProbabilisticSententialDecisionDiagram(
        maximum_duration=timedelta()
    ).learn(
        variables=bits.variables,
        data=bits.rows(),
        validation_data=validation_bits.rows(),
    )

    assert len(run.mean_validation_log_likelihoods) == 1


def test_learning_without_validation_rows_is_refused(bits):
    """
    The search needs validation rows to stop.
    """
    with pytest.raises(NoRowsToFitError):
        LearnProbabilisticSententialDecisionDiagram().learn(
            variables=bits.variables, data=bits.rows(), validation_data=bits.rows()[:0]
        )


def test_learned_circuit_over_mixed_variables_is_a_deterministic_density(
    mixed_rows, mixed_variables
):
    """
    Over a continuous variable and a bit, the learned circuit is decomposable,
    deterministic and integrates to one, being constant within every interval.
    """
    learn = LearnProbabilisticSententialDecisionDiagram(
        number_of_intervals=8, maximum_operations=10
    )

    run = learn.learn(
        variables=mixed_variables,
        data=mixed_rows[:800],
        validation_data=mixed_rows[800:],
    )

    [intervals, _] = learn.variable_states_of_training_rows(
        variables=mixed_variables, data=mixed_rows[:800]
    )
    midpoints = (intervals.bounds[1:] + intervals.bounds[:-1]) / 2
    widths = np.diff(intervals.bounds)
    total = 0.0
    for value in [0, 1]:
        rows = np.stack([midpoints, np.full(len(midpoints), value)], axis=1)
        total += float((np.exp(run.circuit.log_likelihood(events=rows)) * widths).sum())
    assert run.circuit.is_decomposable()
    assert run.circuit.is_deterministic()
    assert total == pytest.approx(1.0)
