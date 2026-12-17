"""
Tests of cutset networks: OR trees over conditioned variables with Chow-Liu tree leaves,
their reduced error pruning and their mixtures.
"""

from __future__ import annotations

# %% imports
import numpy as np
import pytest
from krrood.random_events.variable import Integer
from scipy.special import logsumexp
from sortedcontainers import SortedSet

from krrood.probabilistic_models.learning.structure.cutset_network.cutset_network import (
    ChowLiuLeaf,
    ChowLiuLeafFitting,
    CutsetNetwork,
    CutsetNetworkLearning,
    MixtureOfCutsetNetworks,
    OrNode,
    ReducedErrorPruning,
    WeightedStates,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
)
from krrood.probabilistic_models.learning.structure.exceptions import (
    UnsupportedStructureVariableError,
)
from krrood.probabilistic_models.learning.structure.variable_states import (
    SymbolicStates,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer import (
    ProductLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from ..test_hidden_chow_liu_tree.dependent_bits import DependentBits


@pytest.fixture
def bits() -> DependentBits:
    """
    Six binary variables in three pairs that copy each other, drawn from a mixture.
    """
    return DependentBits()


def weighted_states(
    *, bits: DependentBits, rows: np.ndarray, weights: np.ndarray | None = None
) -> WeightedStates:
    """
    :param bits: The dataset whose variables the rows are over.
    :param rows: Rows over the variables.
    :param weights: The weight of every row, one each if ``None``.
    :return: The states of the rows with their weights.
    """
    return WeightedStates.from_states(
        states=rows.astype(np.int64),
        number_of_states=np.full(bits.number_of_variables, 2),
        weights=weights,
    )


# %% splitting heuristic


def test_mean_entropy_is_the_mean_of_the_entropies_of_the_variables():
    """
    The entropy of rows is approximated by the mean entropy of their variables (eq.

    4 of :cite:`rahman2014cutset`).
    """
    rows = np.array([[0, 0], [1, 0], [0, 0], [1, 0]])
    states = WeightedStates.from_states(states=rows, number_of_states=np.array([2, 2]))

    assert states.mean_entropy(columns=np.array([0, 1])) == pytest.approx(np.log(2) / 2)


def test_information_gain_prefers_the_variable_that_determines_the_others():
    """
    Conditioning on a variable that the other variables copy removes all entropy, so its
    gain is the whole mean entropy; an independent variable gains only its own share.
    """
    rows = np.repeat(
        np.array([[0, 0, 0, 0], [0, 1, 1, 1], [1, 0, 0, 0], [1, 1, 1, 1]]), 25, axis=0
    )
    states = WeightedStates.from_states(states=rows, number_of_states=np.full(4, 2))
    columns = np.arange(4)

    gains = states.information_gains(
        columns=columns, mutual_information=BinnedMutualInformation()
    )

    assert int(np.argmax(gains)) in {1, 2, 3}
    assert gains[1] == pytest.approx(
        states.mean_entropy(columns=columns) - states.entropies(columns=columns)[0] / 4
    )


# %% learning


def test_few_rows_become_a_single_chow_liu_tree(bits):
    """
    Rows weighing less than the minimum to split are fitted by one Chow-Liu tree.
    """
    network = CutsetNetworkLearning(minimum_rows_to_split=10.0).learn(
        variables=bits.variables, data=bits.rows()[:9]
    )

    assert isinstance(network.root, ChowLiuLeaf)
    assert network.root.columns.tolist() == list(range(bits.number_of_variables))


def test_or_weights_are_laplace_smoothed_frequencies(bits):
    """
    Every OR edge weighs the rows reaching its branch plus the pseudocount, over the
    rows reaching the node plus a pseudocount per branch.
    """
    rows = bits.rows()
    network = CutsetNetworkLearning(pseudocount=1.0).learn(
        variables=bits.variables, data=rows
    )
    root = network.root
    assert isinstance(root, OrNode)

    counts = np.bincount(rows[:, root.column].astype(np.int64), minlength=2)

    assert np.exp(root.log_weights) == pytest.approx((counts + 1) / (len(rows) + 2))


def test_circuit_gives_every_row_the_likelihood_of_the_network(bits):
    """
    The layered circuit of a cutset network computes the same log-likelihoods as the
    network itself.
    """
    rows = bits.rows()
    network = CutsetNetworkLearning().learn(variables=bits.variables, data=rows)

    circuit = network.to_circuit()

    assert circuit.log_likelihood(events=rows) == pytest.approx(
        network.state_log_probabilities(data=rows)
    )


def test_circuit_is_deterministic_and_normalized(bits):
    """
    The circuit of a cutset network is decomposable, deterministic and sums to one over
    every assignment.
    """
    network = CutsetNetworkLearning().learn(variables=bits.variables, data=bits.rows())

    circuit = network.to_circuit()
    total = np.exp(logsumexp(circuit.log_likelihood(events=bits.every_assignment())))

    assert circuit.is_decomposable()
    assert circuit.is_deterministic()
    assert total == pytest.approx(1.0)


def chain_height(*, network: CutsetNetwork) -> int:
    """
    :param network: A cutset network.
    :return: The most variables on a path from the root down to a variable without
        children, through the OR nodes and the variables of a Chow-Liu tree.
    """
    or_depths = {network.root: 0}
    result = 0
    for placement in network.placements():
        node = placement.node
        if isinstance(node, OrNode):
            for child in node.children:
                or_depths[child] = or_depths[node] + 1
            continue
        tree_depths = np.zeros(len(node.tree.parents), dtype=np.int64)
        for position in node.tree.order[1:].tolist():
            tree_depths[position] = tree_depths[node.tree.parents[position]] + 1
        result = max(result, or_depths[node] + int(tree_depths.max()) + 1)
    return result


def test_circuit_has_a_sum_and_a_product_layer_per_variable_on_the_longest_path(bits):
    """
    The variables of the network at one height above the bottom share one product layer
    and one sum layer.
    """
    network = CutsetNetworkLearning().learn(variables=bits.variables, data=bits.rows())

    layers = list(network.to_circuit().root.all_layers())

    assert sum(isinstance(layer, SumLayer) for layer in layers) == chain_height(
        network=network
    )
    assert sum(isinstance(layer, ProductLayer) for layer in layers) == chain_height(
        network=network
    )


def test_network_conditions_on_the_mixture(bits):
    """
    On rows from a mixture, the cutset network fits the training rows better than a
    single Chow-Liu tree.
    """
    rows = bits.rows()
    network = CutsetNetworkLearning().learn(variables=bits.variables, data=rows)
    single_tree = CutsetNetworkLearning(minimum_rows_to_split=np.inf).learn(
        variables=bits.variables, data=rows
    )

    assert network.state_log_probabilities(data=rows).mean() > (
        single_tree.state_log_probabilities(data=rows).mean()
    )


def test_rows_of_zero_weight_are_ignored(bits):
    """
    Learning from weighted rows, some of weight zero, learns the network of the rows of
    weight one alone.
    """
    rows = bits.rows()
    weights = np.zeros(len(rows))
    weights[:300] = 1.0
    learning = CutsetNetworkLearning()

    weighted = learning.learn(variables=bits.variables, data=rows, row_weights=weights)
    subset = learning.learn(variables=bits.variables, data=rows[:300])

    assert weighted.state_log_probabilities(data=rows) == pytest.approx(
        subset.state_log_probabilities(data=rows)
    )


def test_continuous_variables_are_split_into_intervals(mixed_variables, mixed_rows):
    """
    A continuous variable is split into intervals with a uniform leaf each, so the
    circuit's density is the probability of a row's states over the width of its
    interval.
    """
    network = CutsetNetworkLearning(number_of_intervals=4).learn(
        variables=mixed_variables, data=mixed_rows
    )
    circuit = network.to_circuit()

    intervals = network.variable_states[0]
    widths = np.diff(intervals.bounds)[
        intervals.states_of_values(values=mixed_rows[:, 0])
    ]

    assert circuit.log_likelihood(events=mixed_rows) == pytest.approx(
        network.state_log_probabilities(data=mixed_rows) - np.log(widths)
    )


def test_integer_variables_are_unsupported():
    """
    A variable that is neither symbolic nor continuous cannot be split into states.
    """
    with pytest.raises(UnsupportedStructureVariableError):
        CutsetNetworkLearning().learn(
            variables=SortedSet([Integer(name="n")]), data=np.zeros((5, 1))
        )


# %% Chow-Liu leaves


def test_chow_liu_leaf_has_the_smoothed_conditional_frequencies(bits):
    """
    A Chow-Liu leaf gives every row the product of the Laplace smoothed frequency of the
    root's state and of every child's state given its parent's.
    """
    rows = bits.rows().astype(np.int64)
    states = weighted_states(bits=bits, rows=rows)
    leaf = ChowLiuLeafFitting(pseudocount=1.0).fit(
        states=states, columns=np.arange(bits.number_of_variables)
    )

    expected = np.zeros(len(rows))
    for local, parent in enumerate(leaf.tree.parents.tolist()):
        if parent < 0:
            counts = np.bincount(rows[:, local], minlength=2) + 1.0
            expected += np.log(counts / counts.sum())[rows[:, local]]
            continue
        joint = np.ones((2, 2))
        np.add.at(joint, (rows[:, parent], rows[:, local]), 1.0)
        conditional = joint / joint.sum(axis=1, keepdims=True)
        expected += np.log(conditional[rows[:, parent], rows[:, local]])

    assert leaf.log_likelihoods(states=rows) == pytest.approx(expected)


def test_chow_liu_leaf_spans_the_copied_pairs(bits):
    """
    The tree of a Chow-Liu leaf connects every variable to the one copying it.
    """
    rows = bits.rows().astype(np.int64)
    leaf = ChowLiuLeafFitting().fit(
        states=weighted_states(bits=bits, rows=rows),
        columns=np.arange(bits.number_of_variables),
    )
    edges = {
        frozenset((child, int(parent)))
        for child, parent in enumerate(leaf.tree.parents)
        if parent >= 0
    }

    assert bits.copied_pairs <= edges


# %% reduced error pruning


def test_pruning_keeps_a_network_that_fits_the_validation_rows(bits):
    """
    A node stays when its Chow-Liu tree would fit the validation rows worse; on rows of
    the training distribution the root's conditioning on the mixture is kept.
    """
    learning = CutsetNetworkLearning(
        minimum_rows_to_split=6.0, minimum_mean_entropy=0.0
    )
    rows = bits.rows()
    validation = DependentBits(seed=1, number_of_rows=2000).rows()
    network = learning.learn(variables=bits.variables, data=rows)

    pruned = ReducedErrorPruning(leaf_fitting=learning.leaf_fitting).prune(
        network=network, data=rows, validation_data=validation
    )

    assert isinstance(pruned.root, OrNode)
    assert pruned.state_log_probabilities(data=validation).mean() >= (
        network.state_log_probabilities(data=validation).mean()
    )


def test_pruning_replaces_nodes_that_overfit(bits):
    """
    On validation rows of independent variables, conditioning does not pay off, and the
    whole network is replaced by one Chow-Liu tree.
    """
    learning = CutsetNetworkLearning(
        minimum_rows_to_split=6.0, minimum_mean_entropy=0.0
    )
    rows = DependentBits(component_probabilities=(0.5,), number_of_rows=200).rows()
    validation = DependentBits(
        component_probabilities=(0.5,), number_of_rows=5000, seed=1
    ).rows()
    network = learning.learn(variables=bits.variables, data=rows)

    pruned = ReducedErrorPruning(leaf_fitting=learning.leaf_fitting).prune(
        network=network, data=rows, validation_data=validation
    )

    assert isinstance(network.root, OrNode)
    assert isinstance(pruned.root, ChowLiuLeaf)


# %% mixtures


def test_mixture_learns_the_requested_number_of_components(bits):
    """
    A mixture learns one cutset network per component, with weights that sum to one.
    """
    components = MixtureOfCutsetNetworks(number_of_components=3).learn_components(
        variables=bits.variables, data=bits.rows()
    )

    assert len(components.networks) == 3
    assert logsumexp(components.log_weights) == pytest.approx(0.0)


def test_mixture_circuit_is_normalized(bits):
    """
    The circuit of a mixture of cutset networks sums to one over every assignment.
    """
    circuit = MixtureOfCutsetNetworks(number_of_components=3).build_circuit(
        variables=bits.variables, data=bits.rows()
    )

    total = np.exp(logsumexp(circuit.log_likelihood(events=bits.every_assignment())))

    assert total == pytest.approx(1.0)


def test_mixture_repeats_with_its_seed_sequence(bits):
    """
    Two mixtures from equal seed sequences give every row the same likelihood.
    """
    rows = bits.rows()

    first = MixtureOfCutsetNetworks(number_of_components=2).build_circuit(
        variables=bits.variables, data=rows
    )
    second = MixtureOfCutsetNetworks(number_of_components=2).build_circuit(
        variables=bits.variables, data=rows
    )

    assert first.log_likelihood(events=rows) == pytest.approx(
        second.log_likelihood(events=rows)
    )


def test_symbolic_states_are_used_for_symbolic_variables(bits):
    """
    The network splits a symbolic variable into the elements of its domain.
    """
    network = CutsetNetworkLearning().learn(variables=bits.variables, data=bits.rows())

    assert all(isinstance(states, SymbolicStates) for states in network.variable_states)
