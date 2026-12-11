"""
Tests of the entropy regularization of :cite:`liu2021tractable`: the regularized weights
solve the regularized objective of every mixture, and expectation maximization and
gradient descent learn with it.
"""

from __future__ import annotations

# %% imports
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from krrood.probabilistic_models.learning.parameters.expectation_maximization.layer_maximization import (
    EdgeCounts,
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.entropy import (
    NodeEntropies,
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.entropy_regularization import (
    EntropyRegularization,
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.exceptions import (
    NegativeEntropyStrengthError,
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.regularized_negative_log_likelihood import (
    RegularizedNegativeLogLikelihood,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.gradient_descent import (
    AverageNegativeLogLikelihood,
)
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    Convergence,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.exceptions import (
    RootIsNotOneSumUnitError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)

from ...test_tensorized.conftest import differentiable_backend, edge_matrix_type
from .regularization_circuits import SharedProductsCase, expectation_maximization_of


# %% helpers


def edge_counts_of(*, root: Layer, counts: dict[int, np.ndarray]) -> dict:
    """
    :param root: The root of a circuit whose sum layers have sparse edges.
    :param counts: The count of every edge of a sum layer, by its position among the
        sum layers in the order of ``all_layers``.
    :return: The edge counts of every sum layer, arrays of the backend of the circuit.
    """
    sum_layers = [layer for layer in root.all_layers() if isinstance(layer, SumLayer)]
    return {
        layer: EdgeCounts(counts=layer.namespace.asarray(counts[position]))
        for position, layer in enumerate(sum_layers)
    }


def edge_weights(*, layer: SumLayer, counts: EdgeCounts) -> np.ndarray:
    """
    :return: The proportions of the counts of every node of a sum layer with sparse
        edges.
    """
    values = np.asarray(counts.counts)
    totals = np.bincount(layer.edges.rows, weights=values)
    return values / totals[layer.edges.rows]


# %% regularized weights


@pytest.fixture
def double_precision():
    """
    Let jax compute in double precision during the test.
    """
    with jax.enable_x64(True):
        yield


@pytest.fixture
def case() -> SharedProductsCase:
    """
    The circuit of shared products.
    """
    return SharedProductsCase()


def test_without_strength_the_weights_are_the_proportions_of_the_counts(
    double_precision, case
):
    """
    With a strength of zero the objective is the likelihood alone, which the proportions
    of the counts maximize.
    """
    root = case.circuit(namespace=jnp).root
    counts = {0: np.array([4.0, 3.0, 1.0]), 1: np.array([2.0, 1.0, 0.5, 2.5])}
    regularized = EntropyRegularization(strength=0.0).regularized_edge_counts(
        root=root, statistics=edge_counts_of(root=root, counts=counts)
    )
    for layer, layer_counts in regularized.items():
        position = 0 if layer is root else 1
        np.testing.assert_allclose(
            edge_weights(layer=layer, counts=layer_counts),
            counts[position]
            / np.bincount(layer.edges.rows, weights=counts[position])[layer.edges.rows],
            rtol=1e-12,
        )


def test_the_weights_of_every_mixture_satisfy_its_optimality_condition(
    double_precision, case
):
    """
    The regularized weights of every mixture maximize the average count-weighted.

    log-likelihood plus the strength times the top-down probability times the entropy:
    ``d / w + pull * (entropy - log w)`` is the same for every child of a mixture.
    """
    root = case.circuit(namespace=jnp).root
    [mixtures, products] = root.child_layers
    counts = {0: np.array([4.0, 3.0, 1.0]), 1: np.array([2.0, 1.0, 0.5, 2.5])}
    number_of_rows = counts[0].sum()
    regularization = EntropyRegularization(strength=0.5)
    regularized = regularization.regularized_edge_counts(
        root=root, statistics=edge_counts_of(root=root, counts=counts)
    )
    root_weights = edge_weights(layer=root, counts=regularized[root])
    mixture_weights = edge_weights(layer=mixtures, counts=regularized[mixtures])
    entropies = NodeEntropies.from_root(root=root).by_layer
    child_entropies_of_root = np.concatenate(
        [np.asarray(entropies[mixtures]), np.asarray(entropies[products])]
    )[root.edges.columns]
    child_entropies_of_mixtures = np.asarray(entropies[products])[
        mixtures.edges.columns
    ]
    mixture_top_down = root_weights[:2]
    conditions = [
        (
            counts[0] / number_of_rows / root_weights
            + regularization.strength
            * (child_entropies_of_root - np.log(root_weights)),
            root.edges.rows,
        ),
        (
            counts[1] / number_of_rows / mixture_weights
            + regularization.strength
            * mixture_top_down[mixtures.edges.rows]
            * (child_entropies_of_mixtures - np.log(mixture_weights)),
            mixtures.edges.rows,
        ),
    ]
    for condition, nodes in conditions:
        for node in np.unique(nodes):
            np.testing.assert_allclose(
                condition[nodes == node], condition[nodes == node][0], rtol=1e-9
            )


def test_a_strong_regularization_without_counts_weights_children_by_their_entropy(
    double_precision, case
):
    """
    When the entropy dominates, every mixture weights its children in proportion to the
    exponential of their entropies, which maximizes its entropy.
    """
    root = case.circuit(namespace=jnp).root
    [mixtures, products] = root.child_layers
    counts = {0: np.ones(3), 1: np.full(4, 1e-9)}
    regularized = EntropyRegularization(strength=1e3).regularized_edge_counts(
        root=root, statistics=edge_counts_of(root=root, counts=counts)
    )
    product_entropies = case.product_entropies()
    expected = np.exp(product_entropies) / np.exp(product_entropies).sum()
    np.testing.assert_allclose(
        edge_weights(layer=mixtures, counts=regularized[mixtures]),
        np.tile(expected, 2),
        rtol=1e-6,
    )


def test_a_mixture_without_counts_weights_its_children_by_their_entropy(
    double_precision, case
):
    """
    A mixture that no row reached but the circuit reaches maximizes its entropy alone:
    its weights are proportional to the exponential of its children's entropies.
    """
    root = case.circuit(namespace=jnp).root
    [mixtures, _] = root.child_layers
    counts = {0: np.array([4.0, 3.0, 1.0]), 1: np.array([2.0, 1.0, 0.0, 0.0])}
    regularized = EntropyRegularization(strength=0.5).regularized_edge_counts(
        root=root, statistics=edge_counts_of(root=root, counts=counts)
    )
    product_entropies = case.product_entropies()
    unreached = mixtures.edges.rows == 1
    np.testing.assert_allclose(
        edge_weights(layer=mixtures, counts=regularized[mixtures])[unreached],
        np.exp(product_entropies) / np.exp(product_entropies).sum(),
        rtol=1e-9,
    )


def test_a_negative_strength_is_refused():
    """
    A negative strength would reward a low entropy.
    """
    with pytest.raises(NegativeEntropyStrengthError):
        EntropyRegularization(strength=-0.01)


def test_a_negative_entropy_strength_of_the_loss_is_refused():
    """
    A negative weight of the entropy in the gradient descent loss would reward a low
    entropy.
    """
    with pytest.raises(NegativeEntropyStrengthError):
        RegularizedNegativeLogLikelihood(entropy_strength=-0.01)


def test_a_root_that_is_not_one_sum_unit_is_refused(double_precision, case):
    """
    The number of rows is read from the counts of the root, so it has to be one sum
    unit.
    """
    products = case.products(namespace=jnp)
    with pytest.raises(RootIsNotOneSumUnitError):
        EntropyRegularization(strength=0.1).regularized_statistics(
            root=products, layers=[], statistics=[]
        )


# %% learning with entropy regularization


def test_regularized_expectation_maximization_raises_the_entropy(
    differentiable_backend, case
):
    """
    A full-batch update with entropy regularization learns a circuit of higher entropy
    than one without, and without strength it learns what expectation maximization does.
    """
    rows = differentiable_backend.asarray(case.rows())
    convergence = Convergence(maximum_epochs=1, patience=1)

    def trained_root(regularization: EntropyRegularization | None) -> Layer:
        """
        :return: The root after one full-batch update with the regularization.
        """
        return (
            expectation_maximization_of(
                namespace=differentiable_backend,
                root=case.circuit(namespace=differentiable_backend).root,
                entropy_regularization=regularization,
            )
            .minimize_until_converged(rows, convergence=convergence)
            .trained_root
        )

    def root_entropy(root: Layer) -> float:
        """
        :return: The entropy of the one node of the root.
        """
        return float(NodeEntropies.from_root(root=root).by_layer[root][0])

    plain = trained_root(None)
    np.testing.assert_allclose(
        root_entropy(trained_root(EntropyRegularization(strength=0.0))),
        root_entropy(plain),
        rtol=1e-9,
    )
    assert root_entropy(trained_root(EntropyRegularization(strength=0.5))) > (
        root_entropy(plain)
    )


def test_the_regularized_loss_subtracts_the_weighted_root_entropy(
    differentiable_backend, case
):
    """
    The regularized loss without softening is the negative average log-likelihood minus
    the strength times the entropy of the root.
    """
    root = case.circuit(namespace=differentiable_backend).root
    rows = differentiable_backend.asarray(case.rows())
    loss = RegularizedNegativeLogLikelihood(entropy_strength=0.25)
    np.testing.assert_allclose(
        float(loss.evaluate(layer=root, arguments=(rows,))),
        float(AverageNegativeLogLikelihood().evaluate(layer=root, arguments=(rows,)))
        - loss.entropy_strength * case.root_entropy(),
        rtol=1e-12,
    )
