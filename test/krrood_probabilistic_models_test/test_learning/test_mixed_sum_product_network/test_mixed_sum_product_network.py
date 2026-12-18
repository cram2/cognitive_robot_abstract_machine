"""
Tests of the structure learning of mixed sum product networks.
"""

from __future__ import annotations

# %% imports
import numpy as np
import pytest
from krrood.random_events.interval import closed
from krrood.random_events.product_algebra import SimpleEvent
from krrood.random_events.variable import Continuous
from scipy.special import logsumexp
from sortedcontainers import SortedSet

from krrood.probabilistic_models.learning.structure.mixed_sum_product_network.mixed_sum_product_network import (
    MixedSumProductNetwork,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)

from ..test_hidden_chow_liu_tree.dependent_bits import DependentBits

# %% fixtures


@pytest.fixture
def bits() -> DependentBits:
    """
    Six binary variables in three pairs that copy each other, drawn from a mixture.
    """
    return DependentBits()


@pytest.fixture
def independent_pairs() -> DependentBits:
    """
    Six binary variables in three pairs that copy each other, every pair independent of
    the others.
    """
    return DependentBits(component_probabilities=(0.5,))


# %% splitting variables and clustering rows


def test_variable_groups_are_the_pairs_that_copy_each_other(independent_pairs):
    learner = MixedSumProductNetwork(variables=independent_pairs.variables)
    rows = independent_pairs.rows()
    learner.start_learning(data=rows)

    groups = learner.variable_groups(
        rows=np.arange(len(rows)),
        columns=np.arange(independent_pairs.number_of_variables),
        weights=np.ones(len(rows)),
    )

    assert {frozenset(group.tolist()) for group in groups} == (
        independent_pairs.copied_pairs
    )


def test_rows_beyond_the_compared_ones_join_their_nearest_cluster():
    generator = np.random.default_rng(0)
    group = np.repeat([0, 1], 500)
    rows = generator.normal(loc=group[:, None] * 10.0, size=(1000, 3))
    variables = SortedSet(Continuous(name=f"x{index}") for index in range(3))
    learner = MixedSumProductNetwork(variables=variables, most_rows_compared=100)
    learner.start_learning(data=rows)

    memberships = learner.cluster_memberships(
        rows=np.arange(len(rows)), columns=np.arange(3), weights=np.ones(len(rows))
    )

    labels = memberships.argmax(axis=1)
    assert memberships.shape == (len(rows), learner.number_of_clusters)
    assert len(np.unique(labels[group == 0])) == 1
    assert len(np.unique(labels[group == 1])) == 1
    assert labels[0] != labels[-1]


# %% learned circuits


def test_learned_mixed_sum_product_network_is_a_normalized_decomposable_circuit(bits):
    circuit = MixedSumProductNetwork(variables=bits.variables).build_circuit(
        data=bits.rows()
    )

    total = np.exp(logsumexp(circuit.log_likelihood(events=bits.every_assignment())))
    assert circuit.is_decomposable()
    assert total == pytest.approx(1.0)


def test_learned_mixed_sum_product_network_mixes_rows_of_a_mixture(bits):
    circuit = MixedSumProductNetwork(variables=bits.variables).build_circuit(
        data=bits.rows()
    )

    assert any(isinstance(layer, SumLayer) for layer in circuit.layers)


def test_too_few_rows_are_factorized_fully(bits):
    rows = bits.rows()
    learner = MixedSumProductNetwork(
        variables=bits.variables, minimum_rows=len(rows) + 1
    )

    circuit = learner.build_circuit(data=rows)

    ones = bits.rows_of_bits(bits=np.ones(1, dtype=int))
    frequency_of_ones = (rows == ones).mean(axis=0)
    pseudocount = learner.discrete_leaf_fitting.pseudocount
    probability_of_ones = (frequency_of_ones * len(rows) + pseudocount) / (
        len(rows) + 2 * pseudocount
    )
    assignments = bits.every_assignment()
    expected = np.where(
        assignments == ones, np.log(probability_of_ones), np.log1p(-probability_of_ones)
    ).sum(axis=1)
    np.testing.assert_allclose(
        circuit.log_likelihood(events=assignments), expected, rtol=1e-6
    )


def test_learned_mixed_circuit_is_a_density_over_its_training_rows(
    mixed_rows, mixed_variables
):
    circuit = MixedSumProductNetwork(
        variables=mixed_variables, minimum_rows=100
    ).build_circuit(data=mixed_rows)

    assert np.isfinite(circuit.log_likelihood(events=mixed_rows)).all()
    continuous = mixed_variables[0]
    whole_range = SimpleEvent.from_data(
        {continuous: closed(mixed_rows[:, 0].min() - 1, mixed_rows[:, 0].max() + 1)}
    ).as_composite_set()
    assert circuit.probability(
        event=whole_range.fill_missing_variables_pure(variables=mixed_variables)
    ) == pytest.approx(1.0)


def test_a_row_between_clusters_is_possible():
    generator = np.random.default_rng(0)
    group = np.repeat([0, 1], 500)
    rows = generator.normal(loc=group[:, None] * 10.0, size=(1000, 3))
    variables = SortedSet(Continuous(name=f"x{index}") for index in range(3))

    circuit = MixedSumProductNetwork(variables=variables).build_circuit(data=rows)

    assert np.isfinite(circuit.log_likelihood(events=np.full((1, 3), 5.0)))[0]
