"""
Tests of Strudel, the greedy learning of deterministic circuits from a Chow-Liu tree.
"""

from __future__ import annotations

# %% imports
from datetime import timedelta

import numpy as np
import pytest
from krrood.random_events.set import Set
from krrood.random_events.variable import Continuous, Integer, Symbolic
from scipy.special import logsumexp
from sortedcontainers import SortedSet

from krrood.probabilistic_models.adapters.circuit_representations import (
    CircuitRepresentations,
)
from krrood.probabilistic_models.learning.structure.exceptions import (
    NoRowsToFitError,
    UnsupportedStructureVariableError,
)
from krrood.probabilistic_models.learning.structure.hidden_chow_liu_tree.hidden_chow_liu_tree import (
    ChowLiuTree,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
)
from krrood.probabilistic_models.learning.structure.strudel.exceptions import (
    ValueOutsideDomainError,
)
from krrood.probabilistic_models.learning.structure.strudel.strudel import (
    DistinctStates,
    IntervalStates,
    Strudel,
    StructuredDeterministicCircuit,
    SumEdge,
    SymbolicStates,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)
from ..test_hidden_chow_liu_tree.dependent_bits import DependentBits


@pytest.fixture
def bits() -> DependentBits:
    """
    Six binary variables in three pairs that copy each other.
    """
    return DependentBits()


@pytest.fixture
def strudel() -> Strudel:
    """
    Strudel with its default search.
    """
    return Strudel()


def chow_liu_tree(*, bits: DependentBits) -> ChowLiuTree:
    """
    :param bits: The dataset.
    :return: The Chow-Liu tree of its rows, rooted at its centre.
    """
    return ChowLiuTree.from_mutual_information(
        mutual_information=BinnedMutualInformation().estimate(
            variables=bits.variables, data=bits.rows()
        )
    ).rooted_at_centre()


def fitted_circuit(
    *, strudel: Strudel, bits: DependentBits
) -> StructuredDeterministicCircuit:
    """
    :param strudel: The learner.
    :param bits: The dataset.
    :return: The circuit of the Chow-Liu tree with parameters fitted to the rows.
    """
    circuit = StructuredDeterministicCircuit.from_chow_liu_tree(
        tree=chow_liu_tree(bits=bits),
        variable_states=[
            SymbolicStates(variable=variable) for variable in bits.variables
        ],
    )
    fit(
        circuit=circuit,
        strudel=strudel,
        states=states_of_rows(strudel=strudel, bits=bits, rows=bits.rows()),
    )
    return circuit


def states_of_rows(
    *, strudel: Strudel, bits: DependentBits, rows: np.ndarray
) -> np.ndarray:
    """
    :param strudel: The learner.
    :param bits: The dataset whose variables the rows are over.
    :param rows: Rows over the variables.
    :return: The state of every value, the states taken from the rows themselves.
    """
    return strudel.states_of_rows(
        variable_states=strudel.variable_states_of_training_rows(
            variables=bits.variables, data=rows
        ),
        data=rows,
    )


def fit(
    *,
    circuit: StructuredDeterministicCircuit,
    strudel: Strudel,
    states: np.ndarray,
) -> None:
    """
    Estimate the parameters of the circuit from rows with the learner's pseudocount.
    """
    circuit.estimate_parameters(
        flows=circuit.flows(states=DistinctStates.from_states(states=states)),
        pseudocount=strudel.pseudocount,
    )


def mean_log_likelihood(
    *, circuit: StructuredDeterministicCircuit, states: np.ndarray
) -> float:
    """
    :return: The mean log-likelihood of the rows under the circuit.
    """
    return circuit.flows(
        states=DistinctStates.from_states(states=states)
    ).log_likelihood() / len(states)


def layered(*, circuit: StructuredDeterministicCircuit) -> LayeredProbabilisticCircuit:
    """
    :param circuit: A circuit under construction.
    :return: The circuit converted into a layered circuit.
    """
    return CircuitRepresentations().convert(
        circuit=circuit.circuit, representation=LayeredProbabilisticCircuit
    )


def assert_valid_deterministic_circuit(
    *, circuit: LayeredProbabilisticCircuit, bits: DependentBits
) -> None:
    """
    Assert that the circuit is decomposable, deterministic and sums to one over every
    assignment.
    """
    total = np.exp(logsumexp(circuit.log_likelihood(events=bits.every_assignment())))
    assert circuit.is_decomposable()
    assert circuit.is_deterministic()
    assert total == pytest.approx(1.0)


# %% Chow-Liu tree rooted at its centre


def test_chain_is_rooted_at_its_middle_variable():
    """
    The centre of a chain of five variables is its third variable.
    """
    chain = ChowLiuTree(
        parents=np.array([-1, 0, 1, 2, 3]), order=np.array([0, 1, 2, 3, 4])
    )

    tree = chain.rooted_at_centre()

    assert tree.parents.tolist() == [1, 2, -1, 2, 3]
    assert tree.order[0] == 2


def test_rerooting_keeps_the_edges_of_the_tree(bits):
    """
    Rooting a tree elsewhere keeps the pairs of variables it connects.
    """
    tree = ChowLiuTree.from_mutual_information(
        mutual_information=BinnedMutualInformation().estimate(
            variables=bits.variables, data=bits.rows()
        )
    )

    rerooted = tree.rooted_at_centre()

    def undirected(*, of: ChowLiuTree) -> set[frozenset[int]]:
        """
        :return: The pairs of variables the tree connects, regardless of direction.
        """
        return {
            frozenset((child, int(parent)))
            for child, parent in enumerate(of.parents)
            if parent >= 0
        }

    assert undirected(of=rerooted) == undirected(of=tree)


# %% the circuit of a Chow-Liu tree


def test_circuit_of_the_chow_liu_tree_is_valid_and_deterministic(strudel, bits):
    """
    The circuit compiled from the Chow-Liu tree is decomposable, deterministic and
    normalized.
    """
    circuit = fitted_circuit(strudel=strudel, bits=bits)

    assert_valid_deterministic_circuit(circuit=layered(circuit=circuit), bits=bits)


def test_circuit_of_the_chow_liu_tree_has_its_maximum_likelihood(bits):
    """
    Without a pseudocount, the circuit gives every row the product of the empirical
    frequencies of the root's state and of every child's state given its parent's.
    """
    strudel = Strudel(pseudocount=0.0)
    tree = chow_liu_tree(bits=bits)
    circuit = fitted_circuit(strudel=strudel, bits=bits)
    states = states_of_rows(strudel=strudel, bits=bits, rows=bits.rows())

    expected = np.zeros(len(states))
    for column, parent in enumerate(tree.parents.tolist()):
        if parent < 0:
            frequencies = np.bincount(states[:, column]) / len(states)
            expected += np.log(frequencies[states[:, column]])
            continue
        joint = np.zeros((2, 2))
        np.add.at(joint, (states[:, parent], states[:, column]), 1.0)
        conditional = joint / joint.sum(axis=1, keepdims=True)
        expected += np.log(conditional[states[:, parent], states[:, column]])

    assert mean_log_likelihood(circuit=circuit, states=states) == pytest.approx(
        expected.mean()
    )


def test_weights_are_the_smoothed_frequencies_of_the_flows(bits):
    """
    Every weight of a sum unit is the number of rows through its edge plus the
    pseudocount, over the rows through all its edges plus a pseudocount per edge.
    """
    pseudocount = 1.0
    strudel = Strudel(pseudocount=pseudocount)
    circuit = fitted_circuit(strudel=strudel, bits=bits)

    flows = circuit.flows(
        states=DistinctStates.from_states(
            states=states_of_rows(strudel=strudel, bits=bits, rows=bits.rows())
        )
    )

    for edge, count in flows.counts_of_edges.items():
        siblings = [
            other_count
            for other, other_count in flows.counts_of_edges.items()
            if other.sum_unit is edge.sum_unit
        ]
        log_weight = circuit.circuit.graph.get_edge_data(
            edge.sum_unit.index, edge.child.index
        )
        assert np.exp(log_weight) == pytest.approx(
            (count + pseudocount) / (sum(siblings) + pseudocount * len(siblings))
        )


def test_integer_variables_are_not_supported():
    """
    Strudel learns from symbolic and continuous variables only.
    """
    variables = SortedSet([Integer(name="x")])

    with pytest.raises(UnsupportedStructureVariableError):
        Strudel().variable_states_of_training_rows(
            variables=variables, data=np.zeros((3, 1))
        )


def test_values_outside_the_domain_are_rejected(strudel, bits):
    """
    A value that is not in the domain of its variable is no state of it.
    """
    rows = bits.rows()
    rows[0, 0] = np.nan

    with pytest.raises(ValueOutsideDomainError):
        states_of_rows(strudel=strudel, bits=bits, rows=rows)


def test_sum_units_without_rows_get_uniform_weights(bits):
    """
    Without a pseudocount, a sum unit no row flows through gets uniform weights instead
    of undefined ones.
    """
    strudel = Strudel(pseudocount=0.0)
    circuit = fitted_circuit(strudel=strudel, bits=bits)
    states = states_of_rows(strudel=strudel, bits=bits, rows=bits.rows()[:1])

    fit(circuit=circuit, strudel=strudel, states=states)

    flows = circuit.flows(states=DistinctStates.from_states(states=states))
    for edge in flows.counts_of_edges:
        siblings = [
            other for other in flows.counts_of_edges if other.sum_unit is edge.sum_unit
        ]
        if any(flows.counts_of_edges[other] for other in siblings):
            continue
        log_weight = circuit.circuit.graph.get_edge_data(
            edge.sum_unit.index, edge.child.index
        )
        assert np.exp(log_weight) == pytest.approx(1.0 / len(siblings))


# %% splitting


def test_split_keeps_the_circuit_valid_and_deterministic(strudel, bits):
    """
    Splitting the edge with the most flow on any of its variables keeps the circuit
    decomposable, deterministic and normalized.
    """
    states = states_of_rows(strudel=strudel, bits=bits, rows=bits.rows())
    circuit = fitted_circuit(strudel=strudel, bits=bits)
    edge = Strudel.edge_with_most_flow(
        circuit=circuit,
        flows=circuit.flows(states=DistinctStates.from_states(states=states)),
    )

    circuit.split(
        edge=edge, column=circuit.split_variables(edge=edge)[-1], copy_depth=1
    )
    fit(circuit=circuit, strudel=strudel, states=states)

    assert_valid_deterministic_circuit(circuit=layered(circuit=circuit), bits=bits)


def test_split_adds_one_product_per_state_of_the_variable(strudel, bits):
    """
    A split replaces the child of the edge by one product per state of the variable.
    """
    states = states_of_rows(strudel=strudel, bits=bits, rows=bits.rows())
    circuit = fitted_circuit(strudel=strudel, bits=bits)
    edge = Strudel.edge_with_most_flow(
        circuit=circuit,
        flows=circuit.flows(states=DistinctStates.from_states(states=states)),
    )
    children_before = len(edge.sum_unit.subcircuits)

    circuit.split(
        edge=edge, column=circuit.split_variables(edge=edge)[-1], copy_depth=1
    )

    assert all(child is not edge.child for child in edge.sum_unit.subcircuits)
    assert len(edge.sum_unit.subcircuits) == children_before - 1 + 2


def test_split_does_not_lower_the_maximum_likelihood(bits):
    """
    A split refines the circuit, so without a pseudocount its maximum likelihood
    parameters fit the training rows at least as well as before.
    """
    strudel = Strudel(pseudocount=0.0)
    states = states_of_rows(strudel=strudel, bits=bits, rows=bits.rows())
    circuit = fitted_circuit(strudel=strudel, bits=bits)
    before = mean_log_likelihood(circuit=circuit, states=states)
    edge = Strudel.edge_with_most_flow(
        circuit=circuit,
        flows=circuit.flows(states=DistinctStates.from_states(states=states)),
    )

    circuit.split(
        edge=edge, column=circuit.split_variables(edge=edge)[-1], copy_depth=1
    )
    fit(circuit=circuit, strudel=strudel, states=states)

    assert mean_log_likelihood(circuit=circuit, states=states) >= before - 1e-9


def test_variables_fixed_by_the_child_are_not_split_on(strudel, bits):
    """
    The variable whose state the child of an edge fixes is no candidate to split on.
    """
    circuit = fitted_circuit(strudel=strudel, bits=bits)
    root_column = int(chow_liu_tree(bits=bits).order[0])
    root = circuit.circuit.root
    edge = SumEdge(sum_unit=root, child=root.subcircuits[0])

    assert root_column not in circuit.split_variables(edge=edge)
    assert len(circuit.split_variables(edge=edge)) == bits.number_of_variables - 1


# %% heuristics


def test_edge_with_most_flow_has_the_most_rows(strudel, bits):
    """
    EFlow chooses an edge no other splittable edge carries more rows through.
    """
    circuit = fitted_circuit(strudel=strudel, bits=bits)
    flows = circuit.flows(
        states=DistinctStates.from_states(
            states=states_of_rows(strudel=strudel, bits=bits, rows=bits.rows())
        )
    )

    edge = Strudel.edge_with_most_flow(circuit=circuit, flows=flows)

    assert flows.counts_of_edges[edge] == max(
        count
        for other, count in flows.counts_of_edges.items()
        if circuit.split_variables(edge=other)
    )


def test_most_dependent_variable_shares_the_most_information():
    """
    VMI chooses the variable two others copy over one independent of all.
    """
    generator = np.random.default_rng(0)
    source = generator.integers(0, 2, 500)
    states = np.stack([generator.integers(0, 2, 500), source, source, source], axis=1)
    states[:50, 2] = 1 - states[:50, 2]
    states[400:, 3] = 1 - states[400:, 3]

    distinct = DistinctStates.from_states(states=states)

    assert (
        Strudel.most_dependent_variable(
            columns=[0, 1, 2, 3],
            states=distinct,
            distinct_rows=np.arange(len(distinct.row_counts)),
        )
        == 1
    )


# %% distinct rows


def test_distinct_states_count_every_row_once():
    """
    The distinct rows are the rows without repetitions, each counted as often as it
    occurs, also when the states of a row need more than one word to compare.
    """
    generator = np.random.default_rng(0)
    states = np.concatenate(
        [
            generator.integers(0, 2, (300, 40)),
            generator.integers(0, 1000, (300, 40)),
        ]
    )
    states = np.concatenate([states, states[:100]])

    distinct = DistinctStates.from_states(states=states)

    expected_rows, expected_counts = np.unique(states, axis=0, return_counts=True)
    order = np.lexsort(distinct.states_by_column[::-1])
    assert np.array_equal(distinct.states_by_column.T[order], expected_rows)
    assert np.array_equal(distinct.row_counts[order], expected_counts)
    assert distinct.number_of_rows == len(states)


def test_flows_of_distinct_rows_count_the_repeated_rows(strudel, bits):
    """
    Repeating every row doubles the number of rows through every edge.
    """
    circuit = fitted_circuit(strudel=strudel, bits=bits)
    states = states_of_rows(strudel=strudel, bits=bits, rows=bits.rows())

    once = circuit.flows(states=DistinctStates.from_states(states=states))
    twice = circuit.flows(
        states=DistinctStates.from_states(states=np.concatenate([states, states]))
    )

    assert twice.counts_of_edges == {
        edge: 2 * count for edge, count in once.counts_of_edges.items()
    }


# %% learning


def test_learned_circuit_is_valid_and_deterministic(bits):
    """
    The learned circuit is decomposable, deterministic and normalized.
    """
    validation = DependentBits(seed=1, number_of_rows=200)
    strudel = Strudel(maximum_splits=20, patience=5)

    run = strudel.learn(
        variables=bits.variables, data=bits.rows(), validation_data=validation.rows()
    )

    assert_valid_deterministic_circuit(circuit=run.circuit, bits=bits)


def test_learned_circuit_has_the_best_validation_log_likelihood(bits):
    """
    The learned circuit is the one with the best validation log-likelihood of the
    search, not necessarily the last one.
    """
    validation = DependentBits(seed=1, number_of_rows=200)
    strudel = Strudel(maximum_splits=40, patience=3)

    run = strudel.learn(
        variables=bits.variables, data=bits.rows(), validation_data=validation.rows()
    )

    log_likelihood = run.circuit.log_likelihood(events=validation.rows()).mean()
    assert log_likelihood == pytest.approx(max(run.mean_validation_log_likelihoods))
    assert len(run.mean_validation_log_likelihoods) <= 40 + 1


def test_search_stops_after_patience_splits_without_improvement(bits):
    """
    The search stops once the best validation log-likelihood lies the patience back.
    """
    validation = DependentBits(seed=1, number_of_rows=200)
    patience = 3
    strudel = Strudel(maximum_splits=500, patience=patience)

    scores = strudel.learn(
        variables=bits.variables, data=bits.rows(), validation_data=validation.rows()
    ).mean_validation_log_likelihoods

    assert len(scores) - 1 - int(np.argmax(scores)) == patience


def test_learning_without_validation_rows_is_refused(strudel, bits):
    """
    The search needs validation rows to stop.
    """
    with pytest.raises(NoRowsToFitError):
        strudel.learn(
            variables=bits.variables, data=bits.rows(), validation_data=bits.rows()[:0]
        )


# %% continuous variables


@pytest.fixture
def mixed_rows() -> np.ndarray:
    """
    Rows of a continuous variable whose half depends on a bit, and of the bit.
    """
    generator = np.random.default_rng(0)
    bit = generator.integers(0, 2, 1000)
    flipped = np.where(generator.random(1000) < 0.1, 1 - bit, bit)
    continuous = generator.random(1000) + flipped
    return np.stack([continuous, [hash(str(value)) for value in bit]], axis=1)


@pytest.fixture
def mixed_variables() -> SortedSet:
    """
    A continuous variable and a bit, in that order.
    """
    return SortedSet(
        [
            Continuous(name="a"),
            Symbolic(name="b", domain=Set.from_iterable(iterable=["0", "1"])),
        ]
    )


def test_intervals_lie_between_the_quantiles_of_the_training_values():
    """
    The inner bounds are the quantiles of the training values, and the outer intervals
    reach past them by the margin.
    """
    values = np.arange(101.0)

    states = IntervalStates.from_training_values(
        variable=Continuous(name="x"),
        values=values,
        number_of_intervals=4,
        support_margin=0.1,
    )

    assert states.bounds.tolist() == [-10.0, 25.0, 50.0, 75.0, 110.0]


def test_a_single_training_value_gets_one_interval_around_it():
    """
    A variable with a single training value gets one interval reaching the margin past
    it on both sides.
    """
    states = IntervalStates.from_training_values(
        variable=Continuous(name="x"),
        values=np.full(5, 3.0),
        number_of_intervals=4,
        support_margin=0.5,
    )

    assert states.bounds.tolist() == [2.5, 3.5]


def test_values_take_the_interval_that_holds_them_or_the_nearest_one():
    """
    A value takes the interval it lies in; one outside all of them the nearest one.
    """
    states = IntervalStates(
        variable=Continuous(name="x"), bounds=np.array([0.0, 1.0, 2.0, 3.0])
    )

    assert states.states_of_values(
        values=np.array([-5.0, 0.0, 0.5, 1.0, 2.5, 3.0, 9.0])
    ).tolist() == [0, 0, 0, 1, 2, 2, 2]


def test_learned_circuit_over_mixed_variables_is_a_deterministic_density(
    mixed_rows, mixed_variables
):
    """
    Over a continuous variable and a bit, the learned circuit is decomposable,
    deterministic and integrates to one, being constant within every interval.
    """
    strudel = Strudel(number_of_intervals=8, maximum_splits=10, patience=3)

    run = strudel.learn(
        variables=mixed_variables,
        data=mixed_rows[:800],
        validation_data=mixed_rows[800:],
    )

    [intervals, _] = strudel.variable_states_of_training_rows(
        variables=mixed_variables, data=mixed_rows[:800]
    )
    midpoints = (intervals.bounds[1:] + intervals.bounds[:-1]) / 2
    widths = np.diff(intervals.bounds)
    total = 0.0
    for value in ["0", "1"]:
        rows = np.stack([midpoints, np.full(len(midpoints), hash(value))], axis=1)
        total += float((np.exp(run.circuit.log_likelihood(events=rows)) * widths).sum())
    assert run.circuit.is_decomposable()
    assert run.circuit.is_deterministic()
    assert total == pytest.approx(1.0)


def test_learned_circuit_over_mixed_variables_has_the_best_validation_log_likelihood(
    mixed_rows, mixed_variables
):
    """
    The validation log-likelihood of the search scores the states, so the density of the
    learned circuit on the validation rows is that score plus the log-densities of the
    uniform leaves the rows fall in.
    """
    strudel = Strudel(number_of_intervals=8, maximum_splits=10, patience=3)

    run = strudel.learn(
        variables=mixed_variables,
        data=mixed_rows[:800],
        validation_data=mixed_rows[800:],
    )

    [intervals, _] = strudel.variable_states_of_training_rows(
        variables=mixed_variables, data=mixed_rows[:800]
    )
    widths = np.diff(intervals.bounds)
    validation_states = intervals.states_of_values(values=mixed_rows[800:, 0])
    log_likelihood = run.circuit.log_likelihood(events=mixed_rows[800:]).mean()
    assert log_likelihood == pytest.approx(
        max(run.mean_validation_log_likelihoods)
        - np.log(widths[validation_states]).mean()
    )


# %% time limit


def test_search_makes_no_split_once_its_time_has_passed(bits):
    """
    With no time to search, the learned circuit is that of the Chow-Liu tree.
    """
    validation = DependentBits(seed=1, number_of_rows=200)
    strudel = Strudel(maximum_duration=timedelta())

    scores = strudel.learn(
        variables=bits.variables, data=bits.rows(), validation_data=validation.rows()
    ).mean_validation_log_likelihoods

    assert len(scores) == 1
