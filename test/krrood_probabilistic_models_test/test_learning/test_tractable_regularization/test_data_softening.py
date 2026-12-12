"""
Tests of the data softening of :cite:`liu2021tractable`: the softened leaf tables, and
expectation maximization and gradient descent on softened rows.
"""

from __future__ import annotations

# %% imports
from types import ModuleType

import numpy as np
import pytest

from krrood.probabilistic_models.learning.parameters.tractable_regularization.data_softening import (
    DataSoftening,
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.exceptions import (
    KeepProbabilityOutOfRangeError,
    UnsupportedSofteningLayerError,
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.regularized_negative_log_likelihood import (
    RegularizedNegativeLogLikelihood,
)
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    Convergence,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.discrete_layer import (
    SymbolicLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.probability_table import (
    DenseProbabilityTable,
    SparseProbabilityTable,
)

from ...test_tensorized.conftest import array_backend, differentiable_backend
from .regularization_circuits import expectation_maximization_of


# %% helpers


def letter_layer(*, namespace: ModuleType, probabilities: np.ndarray) -> SymbolicLayer:
    """
    :param namespace: The array namespace of the parameters.
    :param probabilities: The probabilities of three states for every node.
    :return: A layer of nodes over one variable of three states.
    """
    with np.errstate(divide="ignore"):
        log_probabilities = np.log(probabilities)
    return SymbolicLayer(
        node_variables=np.zeros(len(probabilities), dtype=np.int64),
        states=np.arange(3),
        table=DenseProbabilityTable(
            log_probabilities=namespace.asarray(log_probabilities)
        ),
    )


def softened_probabilities(
    *, layer: SymbolicLayer, softening: DataSoftening
) -> np.ndarray:
    """
    :return: The probabilities of the softened table of the layer.
    """
    softened = softening.softened_root(root=layer)
    return np.asarray(softened.table.normalized_probabilities)


# %% softened tables


def test_every_state_is_mixed_with_the_other_states(array_backend):
    """
    A softened state keeps its probability with the keep probability and takes an equal
    share of the probability of every other state otherwise.
    """
    probabilities = np.array([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]])
    softening = DataSoftening(keep_probability=0.9)
    np.testing.assert_allclose(
        softened_probabilities(
            layer=letter_layer(namespace=array_backend, probabilities=probabilities),
            softening=softening,
        ),
        softening.keep_probability * probabilities
        + (1 - softening.keep_probability) * (1 - probabilities) / 2,
        rtol=1e-12,
    )


def test_a_state_of_probability_zero_stays_impossible(array_backend):
    """
    A state of probability zero neither takes nor gives probability, so the others are
    softened among themselves.
    """
    softening = DataSoftening(keep_probability=0.9)
    keep = softening.keep_probability
    np.testing.assert_allclose(
        softened_probabilities(
            layer=letter_layer(
                namespace=array_backend, probabilities=np.array([[0.25, 0.75, 0.0]])
            ),
            softening=softening,
        ),
        [[keep * 0.25 + (1 - keep) * 0.75, keep * 0.75 + (1 - keep) * 0.25, 0.0]],
        rtol=1e-12,
    )


def test_nodes_of_one_variable_soften_over_the_same_states(array_backend):
    """
    A state that one node of a variable gives probability zero is still possible when
    another node over the variable gives it a positive probability, so every node
    softens a value over the same other states.
    """
    probabilities = np.array([[0.25, 0.75, 0.0], [0.2, 0.3, 0.5]])
    softening = DataSoftening(keep_probability=0.9)
    np.testing.assert_allclose(
        softened_probabilities(
            layer=letter_layer(namespace=array_backend, probabilities=probabilities),
            softening=softening,
        ),
        softening.keep_probability * probabilities
        + (1 - softening.keep_probability) * (1 - probabilities) / 2,
        rtol=1e-12,
    )


def test_a_layer_with_a_sparse_table_is_refused():
    """
    Only dense tables are softened.
    """
    layer = letter_layer(
        namespace=np, probabilities=np.array([[0.2, 0.3, 0.5]])
    ).stored_as(table_type=SparseProbabilityTable)
    with pytest.raises(UnsupportedSofteningLayerError):
        DataSoftening(keep_probability=0.9).softened_root(root=layer)


@pytest.mark.parametrize("keep_probability", [-0.1, 1.5])
def test_a_keep_probability_outside_zero_and_one_is_refused(keep_probability: float):
    """
    The keep probability is a probability.
    """
    with pytest.raises(KeepProbabilityOutOfRangeError):
        DataSoftening(keep_probability=keep_probability)


def test_a_node_with_one_possible_state_keeps_it(array_backend):
    """
    A value of a node with one possible state has nowhere to move.
    """
    probabilities = np.array([[0.0, 1.0, 0.0]])
    np.testing.assert_allclose(
        softened_probabilities(
            layer=letter_layer(namespace=array_backend, probabilities=probabilities),
            softening=DataSoftening(keep_probability=0.9),
        ),
        probabilities,
    )


# %% learning on softened rows


def test_expectation_maximization_counts_the_softened_rows(differentiable_backend):
    """
    One full-batch update learns the probability of every state as its expected count in
    the softened rows: every observed value is the state with the keep probability and
    one of the others otherwise, weighted by the current probabilities.
    """
    probabilities = np.array([[0.2, 0.3, 0.5]])
    rows = np.array([[0.0], [0.0], [1.0], [2.0], [0.0]])
    softening = DataSoftening(keep_probability=0.8)
    keep = softening.keep_probability
    softening_matrix = np.full((3, 3), (1 - keep) / 2) + np.eye(3) * (
        keep - (1 - keep) / 2
    )
    observed = rows[:, 0].astype(int)
    posterior = softening_matrix[observed] * probabilities
    posterior /= posterior.sum(axis=1, keepdims=True)
    run = expectation_maximization_of(
        namespace=differentiable_backend,
        root=letter_layer(
            namespace=differentiable_backend, probabilities=probabilities
        ),
        data_softening=softening,
    ).minimize_until_converged(
        differentiable_backend.asarray(rows),
        convergence=Convergence(maximum_epochs=1, patience=1),
    )
    np.testing.assert_allclose(
        np.asarray(run.trained_root.table.normalized_probabilities),
        posterior.mean(axis=0, keepdims=True),
        rtol=1e-10,
    )


def test_the_loss_of_softened_rows_is_their_likelihood_under_the_softened_table(
    differentiable_backend,
):
    """
    The regularized loss with softening and no entropy is the negative average log-
    likelihood of the rows under the softened table.
    """
    probabilities = np.array([[0.2, 0.3, 0.5]])
    rows = np.array([[0.0], [1.0], [2.0], [2.0]])
    softening = DataSoftening(keep_probability=0.9)
    keep = softening.keep_probability
    softened = keep * probabilities + (1 - keep) * (1 - probabilities) / 2
    loss = RegularizedNegativeLogLikelihood(data_softening=softening).evaluate(
        layer=letter_layer(
            namespace=differentiable_backend, probabilities=probabilities
        ),
        arguments=(differentiable_backend.asarray(rows),),
    )
    np.testing.assert_allclose(
        float(loss), -np.mean(np.log(softened[0, rows[:, 0].astype(int)])), rtol=1e-12
    )
