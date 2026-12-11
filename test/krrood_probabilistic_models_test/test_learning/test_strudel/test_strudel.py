"""
Tests of Strudel, the greedy learning of deterministic circuits from a Chow-Liu tree.
"""

from __future__ import annotations

# %% imports
import numpy as np
import pytest
from krrood.random_events.set import Set
from krrood.random_events.variable import Continuous, Symbolic
from scipy.special import logsumexp
from sortedcontainers import SortedSet

from krrood.probabilistic_models.adapters.circuit_representations import (
    CircuitRepresentations,
)
from krrood.probabilistic_models.learning.structure.exceptions import (
    NoRowsToFitError,
    UnsupportedStructureVariableError,
    ValueOutsideDomainError,
)
from krrood.probabilistic_models.learning.structure.hidden_chow_liu_tree.hidden_chow_liu_tree import (
    ChowLiuTree,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
)
from krrood.probabilistic_models.learning.structure.strudel.strudel import (
    Strudel,
    StructuredDeterministicCircuit,
    SumEdge,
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
def strudel(bits) -> Strudel:
    """
    Strudel over the bits.
    """
    return Strudel(variables=bits.variables)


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
        tree=chow_liu_tree(bits=bits), variables=bits.variables
    )
    fit(
        circuit=circuit,
        strudel=strudel,
        states=strudel.states_of_rows(data=bits.rows()),
    )
    return circuit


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
        flows=circuit.flows(states=states), pseudocount=strudel.pseudocount
    )


def mean_log_likelihood(
    *, circuit: StructuredDeterministicCircuit, states: np.ndarray
) -> float:
    """
    :return: The mean log-likelihood of the rows under the circuit.
    """
    return circuit.flows(states=states).log_likelihood() / len(states)


def layered(*, circuit: StructuredDeterministicCircuit) -> LayeredProbabilisticCircuit:
    """
    :param circuit: A circuit under construction.
    :return: The circuit converted into a layered circuit.
    """
    return CircuitRepresentations().convert(
        circuit.circuit, LayeredProbabilisticCircuit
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
    strudel = Strudel(variables=bits.variables, pseudocount=0.0)
    tree = chow_liu_tree(bits=bits)
    circuit = fitted_circuit(strudel=strudel, bits=bits)
    states = strudel.states_of_rows(data=bits.rows())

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
    strudel = Strudel(variables=bits.variables, pseudocount=pseudocount)
    circuit = fitted_circuit(strudel=strudel, bits=bits)

    flows = circuit.flows(states=strudel.states_of_rows(data=bits.rows()))

    for edge, rows in flows.rows_of_edges.items():
        siblings = [
            len(other_rows)
            for other, other_rows in flows.rows_of_edges.items()
            if other.sum_unit is edge.sum_unit
        ]
        log_weight = circuit.circuit.graph.get_edge_data(
            edge.sum_unit.index, edge.child.index
        )
        assert np.exp(log_weight) == pytest.approx(
            (len(rows) + pseudocount) / (sum(siblings) + pseudocount * len(siblings))
        )


def test_continuous_variables_are_not_supported():
    """
    Strudel learns from symbolic variables only.
    """
    variables = SortedSet(
        [
            Continuous(name="x"),
            Symbolic(name="y", domain=Set.from_iterable(iterable=["0", "1"])),
        ]
    )

    with pytest.raises(UnsupportedStructureVariableError):
        Strudel(variables=variables).states_of_rows(data=np.zeros((3, 2)))


def test_values_outside_the_domain_are_rejected(strudel, bits):
    """
    A value that is not in the domain of its variable is no state of it.
    """
    rows = bits.rows()
    rows[0, 0] = np.nan

    with pytest.raises(ValueOutsideDomainError):
        strudel.states_of_rows(data=rows)


def test_sum_units_without_rows_get_uniform_weights(bits):
    """
    Without a pseudocount, a sum unit no row flows through gets uniform weights instead
    of undefined ones.
    """
    strudel = Strudel(variables=bits.variables, pseudocount=0.0)
    circuit = fitted_circuit(strudel=strudel, bits=bits)
    states = strudel.states_of_rows(data=bits.rows()[:1])

    fit(circuit=circuit, strudel=strudel, states=states)

    flows = circuit.flows(states=states)
    for edge, rows in flows.rows_of_edges.items():
        siblings = [
            other for other in flows.rows_of_edges if other.sum_unit is edge.sum_unit
        ]
        if any(len(flows.rows_of_edges[other]) for other in siblings):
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
    states = strudel.states_of_rows(data=bits.rows())
    circuit = fitted_circuit(strudel=strudel, bits=bits)
    edge = Strudel.edge_with_most_flow(
        circuit=circuit, flows=circuit.flows(states=states)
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
    states = strudel.states_of_rows(data=bits.rows())
    circuit = fitted_circuit(strudel=strudel, bits=bits)
    edge = Strudel.edge_with_most_flow(
        circuit=circuit, flows=circuit.flows(states=states)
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
    strudel = Strudel(variables=bits.variables, pseudocount=0.0)
    states = strudel.states_of_rows(data=bits.rows())
    circuit = fitted_circuit(strudel=strudel, bits=bits)
    before = mean_log_likelihood(circuit=circuit, states=states)
    edge = Strudel.edge_with_most_flow(
        circuit=circuit, flows=circuit.flows(states=states)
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
    flows = circuit.flows(states=strudel.states_of_rows(data=bits.rows()))

    edge = Strudel.edge_with_most_flow(circuit=circuit, flows=flows)

    assert len(flows.rows_of_edges[edge]) == max(
        len(rows)
        for other, rows in flows.rows_of_edges.items()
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

    assert Strudel.most_dependent_variable(columns=[0, 1, 2, 3], states=states) == 1


# %% learning


def test_learned_circuit_is_valid_and_deterministic(bits):
    """
    The learned circuit is decomposable, deterministic and normalized.
    """
    validation = DependentBits(seed=1, number_of_rows=200)
    strudel = Strudel(variables=bits.variables, maximum_splits=20, patience=5)

    run = strudel.learn(data=bits.rows(), validation_data=validation.rows())

    assert_valid_deterministic_circuit(circuit=run.circuit, bits=bits)


def test_learned_circuit_has_the_best_validation_log_likelihood(bits):
    """
    The learned circuit is the one with the best validation log-likelihood of the
    search, not necessarily the last one.
    """
    validation = DependentBits(seed=1, number_of_rows=200)
    strudel = Strudel(variables=bits.variables, maximum_splits=40, patience=3)

    run = strudel.learn(data=bits.rows(), validation_data=validation.rows())

    log_likelihood = run.circuit.log_likelihood(events=validation.rows()).mean()
    assert log_likelihood == pytest.approx(max(run.mean_validation_log_likelihoods))
    assert len(run.mean_validation_log_likelihoods) <= 40 + 1


def test_search_stops_after_patience_splits_without_improvement(bits):
    """
    The search stops once the best validation log-likelihood lies the patience back.
    """
    validation = DependentBits(seed=1, number_of_rows=200)
    patience = 3
    strudel = Strudel(variables=bits.variables, maximum_splits=500, patience=patience)

    scores = strudel.learn(
        data=bits.rows(), validation_data=validation.rows()
    ).mean_validation_log_likelihoods

    assert len(scores) - 1 - int(np.argmax(scores)) == patience


def test_learning_without_validation_rows_is_refused(strudel, bits):
    """
    The search needs validation rows to stop.
    """
    with pytest.raises(NoRowsToFitError):
        strudel.learn(data=bits.rows(), validation_data=bits.rows()[:0])
