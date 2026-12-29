"""
Tests of the layer of distributions whose densities are straight lines on intervals,
against the distributions it holds.
"""

from __future__ import annotations

import numpy as np
import pytest
from krrood.random_events.interval import Bound, SimpleInterval, closed
from krrood.random_events.product_algebra import VariableMap
from sortedcontainers import SortedSet

from krrood.probabilistic_models.distributions.linear_density import (
    LinearDensityDistribution,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.linear_density_layer import (
    LinearDensityLayer,
)

# %% fixtures


@pytest.fixture
def distributions(x) -> list[LinearDensityDistribution]:
    """
    A rising density on [0, 2] and a falling one on (1, 5].
    """
    return [
        LinearDensityDistribution(
            variable=x,
            interval=SimpleInterval.from_data(
                lower=0, upper=2, left=Bound.CLOSED, right=Bound.CLOSED
            ),
            anchor=0.0,
            height=0.5,
            slope=1.0,
        ),
        LinearDensityDistribution(
            variable=x,
            interval=SimpleInterval.from_data(
                lower=1, upper=5, left=Bound.OPEN, right=Bound.CLOSED
            ),
            anchor=0.0,
            height=6.0,
            slope=-1.0,
        ),
    ]


@pytest.fixture
def layer(distributions) -> LinearDensityLayer:
    """
    The layer of the distributions.
    """
    return LinearDensityLayer.from_distributions(
        variable_index=0, distributions=distributions
    )


@pytest.fixture
def values() -> np.ndarray:
    """
    Values inside, at the bounds of and outside the supports, as events.
    """
    return np.array([[-1.0], [0.0], [1.0], [1.5], [2.0], [4.0], [5.0], [6.0]])


# %% queries agree with the distributions


def test_the_nodes_are_the_distributions(layer, distributions, x):
    assert layer.node_distributions(variables=SortedSet([x])) == distributions


def test_log_likelihood(layer, distributions, values):
    expected = np.stack(
        [distribution.log_likelihood(events=values) for distribution in distributions],
        axis=1,
    )
    np.testing.assert_allclose(layer.log_likelihood_of_nodes(events=values), expected)


def test_cumulative_distribution(layer, distributions, values):
    expected = np.stack(
        [
            distribution.cumulative_distribution_function(events=values)
            for distribution in distributions
        ],
        axis=1,
    )
    np.testing.assert_allclose(
        layer.cumulative_distribution_of_nodes_from_column(values=values[:, 0]),
        expected,
    )


def test_moments(layer, distributions, x):
    expected = [
        distribution.moment(order=VariableMap({x: 2}), center=VariableMap({x: 0.5}))[x]
        for distribution in distributions
    ]
    np.testing.assert_allclose(
        layer.moment_of_nodes_own(order=2, center=0.5, variable=x), expected
    )


def test_truncation_keeps_the_lines(layer, distributions, x):
    interval = closed(1.5, 3).simple_sets[0]
    truncated = layer.log_truncated_of_non_singleton_interval(interval=interval)
    expected = [
        distribution.log_conditional_from_simple_interval_if_not_singleton(
            interval=interval
        )
        for distribution in distributions
    ]
    assert truncated.layer.node_distributions(variables=SortedSet([x])) == [
        truncation.distribution for truncation in expected
    ]
    np.testing.assert_allclose(
        truncated.log_probabilities,
        [truncation.log_probability for truncation in expected],
    )


def test_samples_lie_in_the_supports(layer, x):
    np.random.seed(0)
    nodes = np.repeat([0, 1], 1000)
    samples = layer.sample_of_nodes(nodes=nodes, variables=SortedSet([x]))
    log_likelihoods = layer.log_likelihood_of_nodes(events=samples[:, None])
    assert np.all(log_likelihoods[np.arange(len(nodes)), nodes] > -np.inf)


def test_translation_and_scaling_move_the_lines_like_the_distributions(
    layer, distributions, x
):
    layer.apply_translation_own(translation=np.array([2.0]))
    layer.apply_scaling_own(scaling=np.array([3.0]))
    for distribution in distributions:
        distribution.apply_translation(translation={x: 2.0})
        distribution.apply_scaling(scaling={x: 3.0})
    assert layer.node_distributions(variables=SortedSet([x])) == distributions
