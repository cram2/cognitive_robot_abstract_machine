"""
Tests for folding a layered circuit: the folded circuit answers every query as the
circuit it was folded from, in a few layers.
"""

from __future__ import annotations

# %% imports
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from krrood.random_events.interval import closed
from krrood.random_events.product_algebra import SimpleEvent, VariableMap
from krrood.random_events.set import Set
from krrood.random_events.variable import Continuous, Symbolic
from sortedcontainers import SortedSet

from krrood.probabilistic_models.learning.structure.hidden_chow_liu_tree.hidden_chow_liu_tree import (
    HiddenChowLiuTree,
)
from krrood.probabilistic_models.learning.structure.region_graph.region_graph import (
    RegionGraph,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.folding import (
    LayerFolding,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    BlockEdgeMatrix,
    DenseEdgeMatrix,
    EdgeMatrix,
    SparseEdgeMatrix,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.probability_table import (
    DenseProbabilityTable,
    ProbabilityTable,
    SparseProbabilityTable,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.query_cache import (
    QueryCache,
)

from ..test_learning.test_hidden_chow_liu_tree.dependent_bits import DependentBits
from .test_leaf_variables_per_node import MixtureOverFourVariables

# %% circuits


@pytest.fixture
def variables() -> SortedSet:
    """
    :return: Three continuous variables and two symbolic ones.
    """
    return SortedSet(
        [Continuous(name=f"x{index}") for index in range(3)]
        + [
            Symbolic(
                name="y_colour",
                domain=Set.from_iterable(iterable=["red", "green", "blue"]),
            ),
            Symbolic(
                name="y_size", domain=Set.from_iterable(iterable=["small", "large"])
            ),
        ]
    )


@pytest.fixture
def random_network(variables: SortedSet) -> LayeredProbabilisticCircuit:
    """
    :return: A RAT-SPN over the variables.
    """
    np.random.seed(0)
    return (
        RegionGraph(variables=variables, depth=2, repetitions=3)
        .create_random_region_graph()
        .to_probabilistic_circuit(input_units=3, sum_units=3)
    )


@pytest.fixture
def mixture_over_four_variables() -> MixtureOverFourVariables:
    """
    :return: The mixture over two continuous and two symbolic variables.
    """
    return MixtureOverFourVariables(
        variables=SortedSet(
            [
                Continuous(name="x"),
                Continuous(name="y"),
                Symbolic(
                    name="z_letter", domain=Set.from_iterable(iterable=["a", "b", "c"])
                ),
                Symbolic(
                    name="z_mark", domain=Set.from_iterable(iterable=["off", "on"])
                ),
            ]
        )
    )


@pytest.fixture(params=[DenseProbabilityTable, SparseProbabilityTable])
def table_type(request) -> type[ProbabilityTable]:
    """
    :return: The type of table the discrete layers of :func:`circuit` store.
    """
    return request.param


@pytest.fixture(params=["random_network", "separate_leaves", "mixed_leaves"])
def circuit(
    request, mixture_over_four_variables, table_type
) -> LayeredProbabilisticCircuit:
    """
    :return: A RAT-SPN, which a region graph builds folded, or the mixture with one
        variable per leaf layer or with leaf layers that mix variables, its discrete
        layers storing a table of :func:`table_type`.
    """
    if request.param == "random_network":
        built = request.getfixturevalue("random_network")
    elif request.param == "separate_leaves":
        built = mixture_over_four_variables.separate
    else:
        built = mixture_over_four_variables.mixed
    return built.store_discrete_probabilities_as(table_type=table_type)


@pytest.fixture
def samples(circuit: LayeredProbabilisticCircuit) -> np.ndarray:
    """
    :return: Samples of the circuit.
    """
    np.random.seed(1)
    return circuit.sample(number_of_samples=100)


@pytest.fixture
def event(circuit: LayeredProbabilisticCircuit) -> SimpleEvent:
    """
    :return: A box over the first continuous variable and two states of the first
        symbolic one.
    """
    continuous = next(v for v in circuit.variables if isinstance(v, Continuous))
    symbolic = next(v for v in circuit.variables if isinstance(v, Symbolic))
    elements = [simple_set.element for simple_set in symbolic.domain.simple_sets]
    return SimpleEvent.from_data(
        {
            continuous: closed(-1.0, 0.5),
            symbolic: Set.from_iterable(iterable=[elements[0], elements[-1]]),
        }
    ).fill_missing_variables_pure(variables=circuit.variables)


# %% structure


def test_folding_merges_the_leaf_layers_of_one_type(mixture_over_four_variables):
    """
    The leaf layers of one type of a circuit with one variable per leaf layer fold into
    one layer, and the folded circuit has one layer per type and height.
    """
    separate = mixture_over_four_variables.separate
    folded = separate.folded()
    heights = LayerFolding(root=folded.root).heights
    kinds = [(type(layer), heights[layer]) for layer in folded.layers]
    assert len(separate.layers) == 6
    assert len(folded.layers) == 4
    assert len(kinds) == len(set(kinds))
    assert all(
        isinstance(layer.edges, BlockEdgeMatrix)
        for layer in folded.layers
        if isinstance(layer, SumLayer)
    )


# %% queries agree with the circuit


@pytest.mark.parametrize("number_of_variables", [4, 5, 6, 8])
def test_folded_sums_mix_cross_products(
    number_of_variables: int, array_backend: ModuleType
):
    """
    Every sum layer of a folded RAT-SPN mixes the products of its child layer without
    the logarithm of every product, also where regions of one variable scatter the
    factors, and the likelihood stays that of the network.
    """
    np.random.seed(0)
    variables = SortedSet(
        [Continuous(name=f"x{index}") for index in range(number_of_variables)]
    )
    network = (
        RegionGraph(variables=variables, depth=2, repetitions=3)
        .create_random_region_graph()
        .to_probabilistic_circuit(input_units=3, sum_units=3)
    )
    folded = network.folded()
    samples = np.random.default_rng(0).normal(size=(20, number_of_variables))
    samples[0, 3] = np.nan
    expected = network.store_edges_as(edge_matrix_type=SparseEdgeMatrix).log_likelihood(
        events=samples
    )

    sum_layers = [layer for layer in folded.layers if isinstance(layer, SumLayer)]
    assert len(sum_layers) > 1
    assert None not in [
        product_layer.mixture_of_cross_products(sums=layer.edges, cache=QueryCache())
        for layer in sum_layers
        for product_layer in layer.child_layers
    ]
    result = folded.to_namespace(namespace=array_backend).log_likelihood(
        events=array_backend.asarray(samples)
    )
    np.testing.assert_allclose(np.asarray(result), expected, rtol=1e-5)


def test_folded_log_likelihood(circuit, samples):
    """
    The folded circuit gives every sample the log-likelihood of the circuit.
    """
    np.testing.assert_allclose(
        circuit.folded().log_likelihood(events=samples),
        circuit.log_likelihood(events=samples),
    )


@pytest.mark.parametrize("table_type", [DenseProbabilityTable], indirect=True)
def test_folded_log_likelihood_in_jax(circuit, samples):
    """
    The folded circuit with jax parameters gives every sample the log-likelihood of the
    circuit.
    """
    with jax.enable_x64(True):
        folded = circuit.folded().to_namespace(namespace=jnp)
        np.testing.assert_allclose(
            np.asarray(folded.log_likelihood(events=jnp.asarray(samples))),
            circuit.log_likelihood(events=samples),
        )


def test_folded_probability_of_an_event(circuit, event):
    """
    The folded circuit gives a box the probability the circuit gives it.
    """
    assert circuit.folded().probability_of_simple_event(event=event) == pytest.approx(
        circuit.probability_of_simple_event(event=event)
    )


def test_folded_truncation(circuit, event, samples):
    """
    Truncating the folded circuit gives the probability and the distribution of the
    truncated circuit.
    """
    folded = circuit.folded().log_truncated(event=event.as_composite_set())
    truncated = circuit.log_truncated(event=event.as_composite_set())
    assert folded.log_probability == pytest.approx(truncated.log_probability)
    np.testing.assert_allclose(
        folded.distribution.log_likelihood(events=samples),
        truncated.distribution.log_likelihood(events=samples),
    )


def test_folded_conditioning(circuit, samples):
    """
    Conditioning the folded circuit on the first continuous and the first symbolic
    variable gives the likelihood and the distribution of the conditioned circuit.
    """
    continuous_column = next(
        column
        for column, variable in enumerate(circuit.variables)
        if isinstance(variable, Continuous)
    )
    symbolic_column = next(
        column
        for column, variable in enumerate(circuit.variables)
        if isinstance(variable, Symbolic)
    )
    point = {
        circuit.variables[continuous_column]: float(samples[0, continuous_column]),
        circuit.variables[symbolic_column]: circuit.variables[symbolic_column]
        .domain.simple_sets[0]
        .element,
    }
    folded = circuit.folded().log_conditional(point=point)
    conditioned = circuit.log_conditional(point=point)
    assert folded.log_likelihood == pytest.approx(conditioned.log_likelihood)
    conditioned_samples = samples.copy()
    conditioned_samples[:, continuous_column] = point[
        circuit.variables[continuous_column]
    ]
    symbolic_variable = circuit.variables[symbolic_column]
    conditioned_samples[:, symbolic_column] = symbolic_variable.domain.element_indices[
        point[symbolic_variable]
    ]
    np.testing.assert_allclose(
        folded.distribution.log_likelihood(events=conditioned_samples),
        conditioned.distribution.log_likelihood(events=conditioned_samples),
    )


def test_folded_marginal(circuit, samples):
    """
    Marginalizing the folded circuit to every other variable gives the marginal of the
    circuit.
    """
    kept = list(circuit.variables)[1::2]
    columns = [circuit.variables.index(variable) for variable in kept]
    np.testing.assert_allclose(
        circuit.folded()
        .marginal(variables=kept)
        .log_likelihood(events=samples[:, columns]),
        circuit.marginal(variables=kept).log_likelihood(events=samples[:, columns]),
    )


@pytest.mark.parametrize(
    "edge_matrix_type", [BlockEdgeMatrix, DenseEdgeMatrix, SparseEdgeMatrix]
)
def test_folded_marginal_drops_the_layers_without_nodes_over_the_kept_variable(
    edge_matrix_type: type[EdgeMatrix],
) -> None:
    """
    Folding a hidden Chow-Liu tree makes layers share a child layer, so marginalizing to
    one variable leaves layers with surviving children but none of their own nodes over
    it; the marginal drops them and equals the marginal of the circuit.
    """
    bits = DependentBits()
    rows = bits.rows()
    circuit = HiddenChowLiuTree(
        variables=bits.variables, hidden_states=3
    ).build_circuit(data=rows)
    folded = circuit.folded()
    folded.store_edges_as(edge_matrix_type=edge_matrix_type)

    for column, variable in enumerate(bits.variables):
        np.testing.assert_allclose(
            folded.marginal(variables=[variable]).log_likelihood(
                events=rows[:, [column]]
            ),
            circuit.marginal(variables=[variable]).log_likelihood(
                events=rows[:, [column]]
            ),
        )


def test_folded_moment(circuit):
    """
    The folded circuit has the means of the circuit.
    """
    continuous = [v for v in circuit.variables if isinstance(v, Continuous)]
    order = VariableMap({variable: 1 for variable in continuous})
    center = VariableMap({variable: 0.0 for variable in continuous})
    folded = circuit.folded().moment(order=order, center=center)
    expected = circuit.moment(order=order, center=center)
    assert [folded[v] for v in continuous] == pytest.approx(
        [expected[v] for v in continuous]
    )


def test_folded_samples_follow_the_circuit(circuit):
    """
    Samples of the folded circuit have the means of the circuit.
    """
    continuous = [v for v in circuit.variables if isinstance(v, Continuous)]
    columns = [circuit.variables.index(v) for v in continuous]
    np.random.seed(2)
    samples = circuit.folded().sample(number_of_samples=20000)
    means = circuit.moment(
        order=VariableMap({variable: 1 for variable in continuous}),
        center=VariableMap({variable: 0.0 for variable in continuous}),
    )
    np.testing.assert_allclose(
        samples[:, columns].mean(axis=0), [means[v] for v in continuous], atol=0.1
    )
