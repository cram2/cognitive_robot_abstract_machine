from __future__ import annotations

import numpy as np
import pytest
from krrood.random_events.interval import Bound, SimpleInterval
from krrood.random_events.variable import Continuous

from krrood.probabilistic_models.distributions.gaussian import GaussianDistribution
from krrood.probabilistic_models.distributions.uniform import UniformDistribution
from krrood.probabilistic_models.monte_carlo_estimator import MonteCarloEstimator

# %% total variation distance


def test_total_variation_distance_of_nearly_identical_models_is_accurate(
    x: Continuous,
):
    model = GaussianDistribution(variable=x, location=0.0, scale=1.0)
    other = GaussianDistribution(variable=x, location=0.01, scale=1.0)

    # The densities intersect at the midpoint of the locations, so the event where the
    # model is more likely than the other is everything below it.
    midpoint = np.array([[(model.location + other.location) / 2]])
    exact_total_variation_distance = (
        model.cumulative_distribution_function(events=midpoint)[0]
        - other.cumulative_distribution_function(events=midpoint)[0]
    )

    estimate = MonteCarloEstimator(
        model=model, sample_size=1000
    ).total_variation_distance(other=other)

    assert estimate == pytest.approx(exact_total_variation_distance, abs=1e-3)


def test_total_variation_distance_of_disjoint_models_is_one(x: Continuous):
    model = UniformDistribution(
        variable=x,
        interval=SimpleInterval.from_data(
            lower=0, upper=1, left=Bound.CLOSED, right=Bound.OPEN
        ),
    )
    other = UniformDistribution(
        variable=x,
        interval=SimpleInterval.from_data(
            lower=2, upper=3, left=Bound.CLOSED, right=Bound.OPEN
        ),
    )

    assert MonteCarloEstimator(model=model).total_variation_distance(other=other) == 1


def test_total_variation_distance_of_identical_models_is_zero(x: Continuous):
    model = GaussianDistribution(variable=x, location=0.0, scale=1.0)

    assert MonteCarloEstimator(model=model).total_variation_distance(other=model) == 0
