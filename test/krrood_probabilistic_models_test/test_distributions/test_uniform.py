"""
Tests of the uniform distribution.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import pytest
from krrood.random_events.interval import Bound, SimpleInterval, closed, singleton
from krrood.random_events.product_algebra import SimpleEvent, VariableMap

from krrood.probabilistic_models.distributions.distributions import (
    DiracDeltaDistribution,
)
from krrood.probabilistic_models.distributions.uniform import UniformDistribution

# %% fixtures


@pytest.fixture
def uniform(x) -> UniformDistribution:
    """
    A uniform distribution over [0, 2).
    """
    return UniformDistribution(
        variable=x,
        interval=SimpleInterval.from_data(
            lower=0, upper=2, left=Bound.CLOSED, right=Bound.OPEN
        ),
    )


# %% density and probability


def test_support_is_the_interval(uniform):
    assert uniform.univariate_support == uniform.interval.as_composite_set()
    assert uniform.probability(event=uniform.support) == 1


def test_likelihood(uniform):
    assert list(uniform.likelihood(events=np.array([[-1], [1], [2]]))) == [0, 0.5, 0]


def test_cumulative_distribution_function(uniform):
    cdf = uniform.cumulative_distribution_function(events=np.array([[-1], [1], [2]]))
    assert list(cdf) == [0, 0.5, 1]


def test_probability(uniform, x):
    event = SimpleEvent.from_data({x: closed(0, 1) | closed(1.5, 2)}).as_composite_set()
    assert uniform.probability(event=event) == 0.75


def test_mode_is_the_support(uniform):
    mode = uniform.mode()
    assert mode.event == uniform.support
    assert mode.likelihood == 0.5


def test_samples_have_the_density(uniform):
    samples = uniform.sample(number_of_samples=100)
    assert len(samples) == 100
    assert np.all(uniform.likelihood(events=samples) == 0.5)


def test_moments(uniform, x):
    expectation = uniform.moment(order=VariableMap({x: 1}), center=VariableMap({x: 0}))
    assert expectation[x] == 1
    assert uniform.moment(order=VariableMap({x: 2}), center=expectation)[x] == 1 / 3


def test_plot_builds_a_figure(uniform):
    assert len(go.Figure(data=uniform.plot()).data) > 0


# %% truncation


def test_truncation_to_a_disjoint_event(uniform, x):
    event = SimpleEvent.from_data({x: closed(3, 4)}).as_composite_set()
    truncation = uniform.truncated(event=event)
    assert truncation.distribution is None
    assert truncation.probability == 0


def test_truncation_to_an_interval(uniform, x):
    event = SimpleEvent.from_data({x: closed(1, 2)}).as_composite_set()
    truncation = uniform.truncated(event=event)
    assert truncation.distribution == UniformDistribution(
        variable=x,
        interval=SimpleInterval.from_data(
            lower=1, upper=2, left=Bound.CLOSED, right=Bound.OPEN
        ),
    )
    assert truncation.probability == 0.5


def test_truncation_to_a_singleton(uniform, x):
    event = SimpleEvent.from_data({x: singleton(1)}).as_composite_set()

    truncation = uniform.truncated(event=event)
    assert truncation.distribution is None
    assert truncation.probability == 0.0

    truncation = uniform.truncated(event=event, singleton_allowed=True)
    assert isinstance(truncation.distribution, DiracDeltaDistribution)
    assert truncation.distribution.location == 1.0
    assert truncation.probability == pytest.approx(0.5)


def test_conditioning_on_a_point(uniform, x):
    conditioning = uniform.conditional(point={x: 1.0})
    assert isinstance(conditioning.distribution, DiracDeltaDistribution)
    assert conditioning.likelihood == 0.5


# %% translation


def test_translation_shifts_the_interval(x):
    """
    Translated, a uniform distribution moves its interval.
    """
    distribution = UniformDistribution(
        variable=x, interval=SimpleInterval.from_data(lower=0, upper=1)
    )
    distribution.apply_translation(translation={x: 2.0})
    assert distribution == UniformDistribution(
        variable=x, interval=SimpleInterval.from_data(lower=2, upper=3)
    )
