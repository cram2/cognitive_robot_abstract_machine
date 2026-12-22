"""
Tests for the probabilistic dropout of :cite:`peharz2020random`, section 3.2: what
marginalizing an input and excluding a child of a sum do to the likelihood of a row,
which nodes are drawn, and gradient descent under dropout on jax and torch.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from array_api_compat import array_namespace
from krrood.random_events.variable import Continuous
from sortedcontainers import SortedSet

from krrood.probabilistic_models.adapters.rustworkx_tensorized.rustworkx_to_tensorized import (
    RustworkxCircuitToLayeredCircuitConverter,
)
from krrood.probabilistic_models.distributions.multivariate_gaussian import (
    Covariance,
    MultivariateGaussianDistribution,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.exceptions import (
    KeepProbabilityError,
    MultivariateInputDropoutError,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.gradient_descent import (
    AverageNegativeLogLikelihood,
    CrossEntropy,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.jax_gradient_descent import (
    JaxGradientDescent,
    JaxRandomNumberStream,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.probabilistic_dropout import (
    DroppedNodes,
    ProbabilisticDropout,
    RandomNumberStream,
)
from krrood.probabilistic_models.learning.structure.region_graph.region_graph import (
    RegionGraph,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    BlockEdgeMatrix,
    SparseEdgeMatrix,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer import (
    ProductLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.multivariate_gaussian.multivariate_gaussian_layer import (
    MultivariateGaussianLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.uniform_layer import (
    UniformLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)
from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence

from ..circuit_building import mixture_of_products_of_mixtures, uniform_leaf
from .test_circuit_parameters_and_training import minimum_improvement

# %% circuits and random numbers


@pytest.fixture
def overlapping_leaves_circuit(
    x: Continuous, y: Continuous
) -> LayeredProbabilisticCircuit:
    """
    An equal mixture of two products of a mixture over x and a mixture over y, whose
    uniform leaves over x overlap, so that every leaf over x is positive at ``x = 0.5``.

    At the point ``(0.5, 0.5)`` its likelihood is 0.3025.
    """
    circuit = ProbabilisticCircuit()
    mixture_of_products_of_mixtures(
        circuit,
        (uniform_leaf(x, 0, 1, circuit), uniform_leaf(x, 0, 2, circuit)),
        (uniform_leaf(y, 0, 1, circuit), uniform_leaf(y, 1, 2, circuit)),
        [((0.8, 0.2), (0.6, 0.4)), ((0.3, 0.7), (0.1, 0.9))],
    )
    return RustworkxCircuitToLayeredCircuitConverter.convert(data=circuit)


@pytest.fixture
def point() -> np.ndarray:
    """
    The row ``(x, y) = (0.5, 0.5)``.
    """
    return np.array([[0.5, 0.5]])


@dataclass(kw_only=True)
class ScriptedUniformNumbers(RandomNumberStream):
    """
    Random numbers that are the arrays of a script, in order, whatever shape is asked
    for.
    """

    script: list[np.ndarray]
    """
    The arrays each draw returns, in order.
    """

    shapes: list[tuple[int, ...]] = field(default_factory=list)
    """
    The shape of every draw so far.
    """

    def draw_uniform(self, *, shape: tuple[int, ...]) -> BackendArray:
        self.shapes.append(shape)
        return self.script.pop(0)


def position_of_layer(
    *, circuit: LayeredProbabilisticCircuit, layer_type: type, variable: int
) -> int:
    """
    :param circuit: A circuit.
    :param layer_type: The type of an input layer of the circuit.
    :param variable: The variable of that layer.
    :return: The position of the layer in ``all_layers`` of the root.
    """
    return next(
        position
        for position, layer in enumerate(circuit.root.all_layers())
        if isinstance(layer, layer_type) and layer.variable == variable
    )


def dropout_log_likelihood(
    *,
    circuit: LayeredProbabilisticCircuit,
    events: BackendArray,
    dropped_nodes: DroppedNodes,
) -> float:
    """
    :return: The log-likelihood of the first row of the events under the dropout.
    """
    root = circuit.root
    return float(
        root.log_likelihood_of_nodes(
            events=events, cache=dropped_nodes.new_query_cache(root=root)
        )[0, 0]
    )


# %% what dropout does to the likelihood


def test_dropping_nothing_keeps_the_likelihood(
    overlapping_leaves_circuit: LayeredProbabilisticCircuit, point: np.ndarray
) -> None:
    """
    Dropout whose masks keep every node is the likelihood of the circuit.
    """
    dropped_nodes = ProbabilisticDropout(
        input_keep_probability=0.5, sum_keep_probability=0.5
    ).dropped_nodes(
        root=overlapping_leaves_circuit.root,
        events=point,
        random_numbers=ScriptedUniformNumbers(
            script=[np.zeros((1, 2)), np.zeros((1, 2)), np.zeros((1, 2))]
        ),
    )

    assert dropout_log_likelihood(
        circuit=overlapping_leaves_circuit, events=point, dropped_nodes=dropped_nodes
    ) == pytest.approx(
        float(overlapping_leaves_circuit.log_likelihood(events=point)[0])
    )


def test_a_dropped_input_is_marginalized(
    overlapping_leaves_circuit: LayeredProbabilisticCircuit, point: np.ndarray
) -> None:
    """
    Dropping the input y of a row marks it as missing: the likelihood of the row is that
    of x alone, 0.5 * 0.9 + 0.5 * 0.65.
    """
    dropped_nodes = ProbabilisticDropout(input_keep_probability=0.5).dropped_nodes(
        root=overlapping_leaves_circuit.root,
        events=point,
        random_numbers=ScriptedUniformNumbers(script=[np.array([[0.0, 0.9]])]),
    )

    assert dropout_log_likelihood(
        circuit=overlapping_leaves_circuit, events=point, dropped_nodes=dropped_nodes
    ) == pytest.approx(np.log(0.5 * 0.9 + 0.5 * 0.65))


def test_a_dropped_child_of_a_sum_is_excluded_without_renormalizing(
    overlapping_leaves_circuit: LayeredProbabilisticCircuit,
    point: np.ndarray,
) -> None:
    """
    Excluding the leaf over x on [0, 1] from the mixtures over x leaves each mixture
    the weighted likelihood of its other leaf: 0.2 * 0.5 and 0.7 * 0.5.
    """
    leaves_over_x = position_of_layer(
        circuit=overlapping_leaves_circuit, layer_type=UniformLayer, variable=0
    )
    on_unit_interval = np.asarray(
        overlapping_leaves_circuit.root.all_layers()[leaves_over_x].upper == 1.0
    )
    dropped_nodes = DroppedNodes(
        sum_children_kept={leaves_over_x: ~on_unit_interval[None, :]}
    )

    assert dropout_log_likelihood(
        circuit=overlapping_leaves_circuit, events=point, dropped_nodes=dropped_nodes
    ) == pytest.approx(np.log(0.5 * (0.2 * 0.5) * 0.6 + 0.5 * (0.7 * 0.5) * 0.1))


def test_masks_found_by_position_apply_to_a_copy_of_the_circuit(
    overlapping_leaves_circuit: LayeredProbabilisticCircuit,
    point: np.ndarray,
) -> None:
    """
    Masks drawn for a circuit drop the same nodes of a copy of it with other parameters.
    """
    root = overlapping_leaves_circuit.root
    dropped_nodes = ProbabilisticDropout(input_keep_probability=0.5).dropped_nodes(
        root=root,
        events=point,
        random_numbers=ScriptedUniformNumbers(script=[np.array([[0.0, 0.9]])]),
    )
    copy = root.copy_with_circuit_parameters(parameters=root.circuit_parameters)

    assert float(
        copy.log_likelihood_of_nodes(
            events=point, cache=dropped_nodes.new_query_cache(root=copy)
        )[0, 0]
    ) == pytest.approx(np.log(0.5 * 0.9 + 0.5 * 0.65))


# %% which nodes are drawn


def test_children_of_the_root_are_never_dropped(
    overlapping_leaves_circuit: LayeredProbabilisticCircuit, point: np.ndarray
) -> None:
    """
    Sum dropout draws masks for the children of every sum layer but the root: here the
    leaves below the two mixtures, not the products below the root.
    """
    root = overlapping_leaves_circuit.root
    random_numbers = ScriptedUniformNumbers(script=[np.ones((1, 2)), np.ones((1, 2))])
    dropped_nodes = ProbabilisticDropout(sum_keep_probability=0.5).dropped_nodes(
        root=root, events=point, random_numbers=random_numbers
    )

    assert set(dropped_nodes.sum_children_kept) == {
        position
        for position, layer in enumerate(root.all_layers())
        if isinstance(layer, UniformLayer)
    }
    assert random_numbers.shapes == [(1, 2), (1, 2)]


def test_keeping_everything_draws_no_numbers(
    overlapping_leaves_circuit: LayeredProbabilisticCircuit, point: np.ndarray
) -> None:
    """
    Dropout with keep probabilities of one draws no masks.
    """
    random_numbers = ScriptedUniformNumbers(script=[])

    dropped_nodes = ProbabilisticDropout().dropped_nodes(
        root=overlapping_leaves_circuit.root,
        events=point,
        random_numbers=random_numbers,
    )

    assert (
        dropped_nodes.input_nodes_kept,
        dropped_nodes.sum_children_kept,
        random_numbers.shapes,
    ) == ({}, {}, [])


def test_an_observed_column_is_never_dropped(
    overlapping_leaves_circuit: LayeredProbabilisticCircuit, point: np.ndarray
) -> None:
    """
    Numbers that drop every input keep the inputs of an observed column, such as the
    predicted column of a cross entropy.
    """
    root = overlapping_leaves_circuit.root
    dropped_nodes = ProbabilisticDropout(input_keep_probability=0.5).dropped_nodes(
        root=root,
        events=point,
        random_numbers=ScriptedUniformNumbers(script=[np.ones((1, 2))]),
        observed_columns=(1,),
    )

    assert {
        root.all_layers()[position].variable: bool(np.all(kept))
        for position, kept in dropped_nodes.input_nodes_kept.items()
    } == {0: False, 1: True}


def test_cross_entropy_observes_its_predicted_column() -> None:
    """
    Dropout under a cross entropy never marks the predicted variable as missing.
    """
    assert CrossEntropy(
        predicted_column=2, number_of_categories=3
    ).observed_columns == (2,)


def test_input_dropout_rejects_a_multivariate_input_layer(
    x: Continuous, y: Continuous, point: np.ndarray
) -> None:
    """
    Input dropout marginalizes univariate input distributions only.
    """
    gaussians = MultivariateGaussianLayer.from_distributions(
        variables=SortedSet([x, y]),
        distributions=[
            MultivariateGaussianDistribution(
                variables=(x, y),
                mean=np.zeros(2),
                covariance=Covariance.from_matrix(matrix=[[1.0, 0.0], [0.0, 1.0]]),
            )
        ],
    )

    with pytest.raises(MultivariateInputDropoutError):
        ProbabilisticDropout(input_keep_probability=0.5).dropped_nodes(
            root=gaussians,
            events=point,
            random_numbers=ScriptedUniformNumbers(script=[np.zeros((1, 2))]),
        )


@pytest.fixture
def random_number_stream(differentiable_backend: ModuleType) -> RandomNumberStream:
    """
    A seeded stream of random numbers of the backend.
    """
    if differentiable_backend is jnp:
        return JaxRandomNumberStream(key=jax.random.PRNGKey(0))
    torch = pytest.importorskip("torch")
    torch_gradient_descent = pytest.importorskip(
        "krrood.probabilistic_models.learning.parameters.gradient_descent.torch_gradient_descent"
    )
    return torch_gradient_descent.TorchRandomNumberStream(
        generator=torch.Generator().manual_seed(0)
    )


def test_dropout_keeps_nodes_with_the_keep_probability(
    overlapping_leaves_circuit: LayeredProbabilisticCircuit,
    differentiable_backend: ModuleType,
    random_number_stream: RandomNumberStream,
) -> None:
    """
    On many rows, the share of kept inputs and kept children of sums is about their keep
    probabilities.
    """
    circuit = overlapping_leaves_circuit.to_namespace(namespace=differentiable_backend)
    events = differentiable_backend.asarray(np.full((4000, 2), 0.5))
    dropped_nodes = ProbabilisticDropout(
        input_keep_probability=0.25, sum_keep_probability=0.75
    ).dropped_nodes(
        root=circuit.root, events=events, random_numbers=random_number_stream
    )

    def share_kept(masks: dict[int, BackendArray]) -> float:
        """
        :return: The share of true entries of all masks.
        """
        return float(
            np.mean(
                np.concatenate([np.asarray(mask).ravel() for mask in masks.values()])
            )
        )

    assert (
        share_kept(dropped_nodes.input_nodes_kept),
        share_kept(dropped_nodes.sum_children_kept),
    ) == (pytest.approx(0.25, abs=0.02), pytest.approx(0.75, abs=0.02))


# %% training under dropout


@pytest.fixture
def random_sum_product_network() -> LayeredProbabilisticCircuit:
    """
    A RAT-SPN over four continuous variables whose inner sums mix a hundred products
    each, so that dropout practically never excludes every child of a sum node.
    """
    return (
        RegionGraph(
            variables=SortedSet([Continuous(name=f"x_{index}") for index in range(4)]),
            depth=2,
            repetitions=2,
            seed_sequence=ComparableSeedSequence(entropy=(0,)),
        )
        .create_random_region_graph()
        .to_probabilistic_circuit(input_units=10, sum_units=10)
    )


def test_dropped_products_are_excluded_from_sums_of_cross_products(
    random_sum_product_network: LayeredProbabilisticCircuit,
) -> None:
    """
    Excluding products from the mixtures of a folded circuit, whose sums read the
    factors of their products otherwise, gives the likelihood of the same circuit with
    sparse edges, whose sums always read the products.
    """
    folded, sparse = (
        random_sum_product_network.folded().store_edges_as(edge_matrix_type=edge_type)
        for edge_type in (BlockEdgeMatrix, SparseEdgeMatrix)
    )
    generator = np.random.default_rng(0)
    layers = folded.root.all_layers()
    dropped_nodes = DroppedNodes(
        sum_children_kept={
            position: generator.uniform(size=(1, layer.number_of_nodes)) < 0.5
            for position, layer in enumerate(layers)
            if isinstance(layer, ProductLayer)
        }
    )
    assert dropped_nodes.sum_children_kept

    dropped, expected = (
        dropout_log_likelihood(
            circuit=circuit, events=np.zeros((1, 4)), dropped_nodes=dropped_nodes
        )
        for circuit in (folded, sparse)
    )

    assert dropped == pytest.approx(expected)
    assert dropped < float(folded.log_likelihood(events=np.zeros((1, 4)))[0])


@pytest.fixture
def two_clusters() -> np.ndarray:
    """
    Rows of four variables around two centers.
    """
    generator = np.random.default_rng(0)
    return np.concatenate(
        [generator.normal(-2.0, 1.0, (250, 4)), generator.normal(2.0, 1.0, (250, 4))]
    )


@pytest.fixture
def dropout() -> ProbabilisticDropout:
    """
    Dropout that keeps three quarters of the inputs and of the children of sums.
    """
    return ProbabilisticDropout(
        input_keep_probability=0.75,
        sum_keep_probability=0.75,
        seed_sequence=ComparableSeedSequence(entropy=(3,)),
    )


def test_jax_training_under_dropout_raises_the_likelihood_of_its_data(
    random_sum_product_network: LayeredProbabilisticCircuit,
    two_clusters: np.ndarray,
    minimum_improvement: float,
    dropout: ProbabilisticDropout,
) -> None:
    """
    Gradient descent under dropout raises the average log-likelihood of the data.
    """
    with jax.enable_x64(True):
        circuit = random_sum_product_network.to_namespace(namespace=jnp)
        events = jnp.asarray(two_clusters)
        before = float(jnp.mean(circuit.log_likelihood(events=events)))
        trained_root = JaxGradientDescent(
            layer=circuit.root,
            loss=AverageNegativeLogLikelihood(),
            optimizer=optax.adam(5e-2),
            dropout=dropout,
        ).minimize(events, epochs=50)
        after = float(
            jnp.mean(trained_root.log_likelihood_of_nodes(events=events)[:, 0])
        )
    assert after > before + minimum_improvement


def test_torch_training_under_dropout_raises_the_likelihood_of_its_data(
    random_sum_product_network: LayeredProbabilisticCircuit,
    two_clusters: np.ndarray,
    minimum_improvement: float,
    dropout: ProbabilisticDropout,
) -> None:
    """
    Gradient descent under dropout with torch raises the average log-likelihood of the
    data.
    """
    torch = pytest.importorskip("torch")
    torch_gradient_descent = pytest.importorskip(
        "krrood.probabilistic_models.learning.parameters.gradient_descent.torch_gradient_descent"
    )
    namespace = array_namespace(torch.zeros(0, dtype=torch.float64))
    circuit = random_sum_product_network.to_namespace(namespace=namespace)
    events = namespace.asarray(two_clusters)
    before = float(circuit.log_likelihood(events=events).mean())
    trained_root = torch_gradient_descent.TorchGradientDescent(
        layer=circuit.root,
        loss=AverageNegativeLogLikelihood(),
        learning_rate=5e-2,
        dropout=dropout,
    ).minimize(events, epochs=50)
    after = float(trained_root.log_likelihood_of_nodes(events=events)[:, 0].mean())
    assert after > before + minimum_improvement


def test_jax_training_under_dropout_repeats_with_its_seed(
    random_sum_product_network: LayeredProbabilisticCircuit,
    two_clusters: np.ndarray,
) -> None:
    """
    Two trainings under dropout with the same seed learn the same parameters, up to the
    rounding of reductions on a graphics processor, and one with another seed learns
    others, because every step draws its masks from the seed.
    """

    def trained_parameters(seed_sequence: ComparableSeedSequence) -> list[np.ndarray]:
        """
        :return: The parameters after five steps under dropout with the seed sequence.
        """
        with jax.enable_x64(True):
            root = JaxGradientDescent(
                layer=random_sum_product_network.to_namespace(namespace=jnp).root,
                loss=AverageNegativeLogLikelihood(),
                optimizer=optax.adam(5e-2),
                dropout=ProbabilisticDropout(
                    input_keep_probability=0.5,
                    sum_keep_probability=0.5,
                    seed_sequence=seed_sequence,
                ),
            ).minimize(jnp.asarray(two_clusters), epochs=5)
            return [np.asarray(parameter) for parameter in root.circuit_parameters]

    first = trained_parameters(ComparableSeedSequence(entropy=(1,)))
    repeated = trained_parameters(ComparableSeedSequence(entropy=(1,)))
    other = trained_parameters(ComparableSeedSequence(entropy=(2,)))

    assert all(
        np.allclose(a, b, rtol=1e-9, atol=1e-9)
        for a, b in zip(first, repeated, strict=True)
    )
    assert not all(
        np.allclose(a, b, rtol=1e-9, atol=1e-9)
        for a, b in zip(first, other, strict=True)
    )


def test_torch_training_under_dropout_starts_from_its_seed_after_a_measured_step(
    random_sum_product_network: LayeredProbabilisticCircuit,
    two_clusters: np.ndarray,
    dropout: ProbabilisticDropout,
) -> None:
    """
    A torch training under dropout draws the masks of its seed even after a step was
    computed to measure its memory, as a fresh learner of the same seed does.
    """
    torch = pytest.importorskip("torch")
    torch_gradient_descent = pytest.importorskip(
        "krrood.probabilistic_models.learning.parameters.gradient_descent.torch_gradient_descent"
    )
    namespace = array_namespace(torch.zeros(0, dtype=torch.float64))
    events = namespace.asarray(two_clusters)

    def learner() -> torch_gradient_descent.TorchGradientDescent:
        """
        :return: A fresh learner of the circuit under the dropout.
        """
        return torch_gradient_descent.TorchGradientDescent(
            layer=random_sum_product_network.to_namespace(namespace=namespace).root,
            loss=AverageNegativeLogLikelihood(),
            learning_rate=5e-2,
            dropout=dropout,
        )

    measured = learner()
    measured.compute_step_without_update(batch=(events,))
    after_measuring = measured.minimize(events, epochs=3)
    fresh = learner().minimize(events, epochs=3)

    assert all(
        torch.equal(a, b)
        for a, b in zip(
            after_measuring.circuit_parameters, fresh.circuit_parameters, strict=True
        )
    )


# %% keep probabilities


@pytest.mark.parametrize("keep_probability", [0.0, -0.5, 1.5])
def test_a_keep_probability_out_of_range_is_rejected(keep_probability: float) -> None:
    """
    Keep probabilities outside (0, 1] are rejected, for inputs and for sums alike.
    """
    with pytest.raises(KeepProbabilityError):
        ProbabilisticDropout(input_keep_probability=keep_probability)
    with pytest.raises(KeepProbabilityError):
        ProbabilisticDropout(sum_keep_probability=keep_probability)
