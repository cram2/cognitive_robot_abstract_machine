"""
Tests of the distribution whose density is a straight line on an interval.
"""

from __future__ import annotations

import numpy as np
import pytest
from krrood.random_events.interval import Bound, SimpleInterval, closed, singleton
from krrood.random_events.product_algebra import SimpleEvent, VariableMap

from krrood.probabilistic_models.distributions.linear_density import (
    LinearDensityDistribution,
)
from krrood.probabilistic_models.distributions.exceptions import NegativeDensityError

# %% fixtures


@pytest.fixture
def rising(x) -> LinearDensityDistribution:
    """
    The density x / 2 on [0, 2].
    """
    return LinearDensityDistribution(
        variable=x,
        interval=SimpleInterval.from_data(
            lower=0, upper=2, left=Bound.CLOSED, right=Bound.CLOSED
        ),
        anchor=0.0,
        height=0.0,
        slope=1.0,
    )


# %% validation


def test_a_line_negative_on_the_interval_is_no_density(x):
    with pytest.raises(NegativeDensityError):
        LinearDensityDistribution(
            variable=x,
            interval=SimpleInterval.from_data(lower=0, upper=2),
            anchor=0.0,
            height=1.0,
            slope=-1.0,
        )


# %% density and probability


def test_likelihood(rising):
    likelihood = rising.likelihood(events=np.array([[-1.0], [1.0], [2.0], [3.0]]))
    assert list(likelihood) == [0.0, 0.5, 1.0, 0.0]


def test_cumulative_distribution_function(rising):
    cdf = rising.cumulative_distribution_function(
        events=np.array([[-1.0], [1.0], [2.0], [3.0]])
    )
    assert list(cdf) == [0.0, 0.25, 1.0, 1.0]


def test_mode_is_the_highest_bound(rising):
    mode = rising.mode()
    assert (
        mode.event
        == SimpleEvent.from_data({rising.variable: singleton(2.0)}).as_composite_set()
    )
    assert mode.likelihood == pytest.approx(1.0)


def test_mode_of_a_flat_line_is_the_interval(x):
    flat = LinearDensityDistribution(
        variable=x,
        interval=SimpleInterval.from_data(lower=0, upper=2),
        anchor=0.0,
        height=3.0,
        slope=0.0,
    )
    assert flat.mode().event == flat.support


def test_moments(rising, x):
    expectation = rising.moment(order=VariableMap({x: 1}), center=VariableMap({x: 0}))
    assert expectation[x] == pytest.approx(4 / 3)
    variance = rising.moment(order=VariableMap({x: 2}), center=expectation)
    assert variance[x] == pytest.approx(2 / 9)


def test_samples_follow_the_cumulative_distribution_function(rising):
    np.random.seed(0)
    samples = rising.sample(number_of_samples=20000)
    assert np.all((samples >= 0) & (samples <= 2))
    assert np.mean(samples <= 1.0) == pytest.approx(0.25, abs=0.01)


# %% truncation


def test_truncation_keeps_the_line(rising, x):
    event = SimpleEvent.from_data({x: closed(1, 3)}).as_composite_set()
    truncation = rising.truncated(event=event)
    assert truncation.distribution == LinearDensityDistribution(
        variable=x,
        interval=SimpleInterval.from_data(
            lower=1, upper=2, left=Bound.CLOSED, right=Bound.CLOSED
        ),
        anchor=0.0,
        height=0.0,
        slope=1.0,
    )
    assert truncation.probability == pytest.approx(0.75)


def test_truncation_to_a_disjoint_event(rising, x):
    event = SimpleEvent.from_data({x: closed(3, 4)}).as_composite_set()
    assert rising.truncated(event=event).distribution is None


# %% translation and scaling


def test_translation_moves_the_density(rising, x):
    rising.apply_translation(translation={x: 2.0})
    assert rising.likelihood(events=np.array([[3.0], [4.0]])).tolist() == [0.5, 1.0]


def test_scaling_stretches_the_density(rising, x):
    rising.apply_scaling(scaling={x: 2.0})
    assert rising.likelihood(events=np.array([[2.0], [4.0]])).tolist() == [0.25, 0.5]


# %% precision


def test_a_line_far_from_zero_keeps_its_density(x):
    """
    A segment at a timestamp rising from zero to a half has an area of a quarter.
    """
    start = 1.6e9
    segment = LinearDensityDistribution(
        variable=x,
        interval=SimpleInterval.from_data(
            lower=start, upper=start + 1, left=Bound.CLOSED, right=Bound.CLOSED
        ),
        anchor=start,
        height=0.0,
        slope=0.5,
    )
    assert segment.normalizing_constant == pytest.approx(0.25)
    assert segment.likelihood(events=np.array([[start + 1]]))[0] == pytest.approx(2.0)
