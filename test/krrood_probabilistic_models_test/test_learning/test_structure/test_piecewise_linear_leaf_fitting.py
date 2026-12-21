"""
Tests of fitting piecewise linear densities to the values of a continuous variable.
"""

from __future__ import annotations

import numpy as np
import pytest
from krrood.random_events.interval import closed
from krrood.random_events.product_algebra import SimpleEvent
from krrood.random_events.variable import Continuous
from sortedcontainers import SortedSet

from krrood.probabilistic_models.learning.structure.piecewise_linear_leaf_fitting import (
    PiecewiseLinearDensity,
    PiecewiseLinearLeafFitting,
)
from krrood.probabilistic_models.learning.structure.training_rows import TrainingRows
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
)

# %% fixtures


@pytest.fixture
def values() -> np.ndarray:
    """
    Normally distributed values.
    """
    return np.random.default_rng(0).normal(size=1000)


@pytest.fixture
def density(values) -> PiecewiseLinearDensity:
    """
    The unimodal piecewise linear density fitted to the values.
    """
    return PiecewiseLinearLeafFitting().density(
        values=values,
        weights=np.ones(len(values)),
        lower=float(values.min()),
        upper=float(values.max()),
    )


# %% the fitted density


def test_the_density_has_an_area_of_one_and_is_zero_at_its_ends(density):
    assert density.segment_masses().sum() == pytest.approx(1.0)
    assert density.densities[0] == density.densities[-1] == 0.0


def test_the_knots_are_the_centers_of_the_bins_and_half_a_bin_beyond(density, values):
    edges = np.histogram_bin_edges(values, bins="auto")
    widths = np.diff(edges)
    np.testing.assert_allclose(
        density.locations[[0, -1]],
        [edges[0] - widths[0] / 2, edges[-1] + widths[-1] / 2],
    )
    np.testing.assert_allclose(density.locations[1:-1], (edges[:-1] + edges[1:]) / 2)


def test_every_value_has_a_positive_density(density, values):
    circuit = ProbabilisticCircuit()
    density.subcircuit(circuit=circuit, variable=Continuous(name="x"))
    assert np.all(circuit.likelihood(events=values[:, None]) > 0)


def test_the_unimodal_density_rises_to_its_mode_and_falls_after(density):
    mode = int(np.argmax(density.densities))
    assert np.all(np.diff(density.densities[: mode + 1]) >= 0)
    assert np.all(np.diff(density.densities[mode:]) <= 0)


def test_unimodal_regression_pools_the_values_that_break_the_order():
    regression = PiecewiseLinearLeafFitting.unimodal_regression(
        densities=np.array([1.0, 3.0, 2.0, 4.0, 1.0])
    )
    np.testing.assert_allclose(regression, [1.0, 2.5, 2.5, 4.0, 1.0])


def test_the_pseudocount_gives_empty_bins_mass():
    values = np.array([0.0, 0.0, 0.0, 10.0])
    fitting = PiecewiseLinearLeafFitting(pseudocount=1.0, is_unimodal=False)
    density = fitting.density(
        values=values, weights=np.ones(len(values)), lower=0.0, upper=10.0
    )
    assert np.all(density.densities[1:-1] > 0)


# %% the leaf


def test_the_leaf_has_the_density_at_every_knot(density, values, x):
    circuit = ProbabilisticCircuit()
    PiecewiseLinearLeafFitting().leaf(
        circuit=circuit,
        training_rows=TrainingRows(data=values[:, None], variables=SortedSet([x])),
        column=0,
        values=values,
        weights=np.ones(len(values)),
    )
    np.testing.assert_allclose(
        circuit.likelihood(events=density.locations[1:-1, None]),
        density.densities[1:-1],
        rtol=1e-9,
    )
    support = SimpleEvent.from_data(
        {x: closed(density.locations[0], density.locations[-1])}
    ).as_composite_set()
    assert circuit.probability(event=support) == pytest.approx(1.0)


def test_the_density_is_positive_up_to_bounds_beyond_the_values():
    values = np.random.default_rng(0).normal(size=200)
    density = PiecewiseLinearLeafFitting().density(
        values=values, weights=np.ones(len(values)), lower=-20.0, upper=30.0
    )
    circuit = ProbabilisticCircuit()
    density.subcircuit(circuit=circuit, variable=Continuous(name="x"))
    assert np.all(circuit.likelihood(events=np.array([[-20.0], [10.0], [30.0]])) > 0)


def test_an_outlier_does_not_give_more_than_the_most_bins():
    values = np.concatenate([np.random.default_rng(0).normal(size=10000), [1e6]])
    fitting = PiecewiseLinearLeafFitting(most_bins=50)
    density = fitting.density(
        values=values,
        weights=np.ones(len(values)),
        lower=float(values.min()),
        upper=float(values.max()),
    )
    # the bins and the two zero-density knots beyond them
    assert len(density.locations) == fitting.most_bins + 2


# %% the range the leaf covers


@pytest.fixture
def cluster_rows(values) -> TrainingRows:
    """
    Training rows whose variable ranges far beyond the values of the fixture.
    """
    return TrainingRows(
        data=np.concatenate([values, [-50.0, 50.0]])[:, None],
        variables=SortedSet([Continuous(name="x")]),
    )


def test_the_leaf_is_positive_over_the_training_range_by_default(values, cluster_rows):
    circuit = ProbabilisticCircuit()
    PiecewiseLinearLeafFitting().leaf(
        circuit=circuit,
        training_rows=cluster_rows,
        column=0,
        values=values,
        weights=np.ones(len(values)),
    )
    assert np.all(circuit.likelihood(events=np.array([[-50.0], [50.0]])) > 0)


def test_the_leaf_fitted_on_the_values_alone_is_their_density(
    density, values, cluster_rows
):
    circuit = ProbabilisticCircuit()
    PiecewiseLinearLeafFitting(reaches_training_range=False).leaf(
        circuit=circuit,
        training_rows=cluster_rows,
        column=0,
        values=values,
        weights=np.ones(len(values)),
    )
    np.testing.assert_allclose(
        circuit.likelihood(events=density.locations[1:-1, None]),
        density.densities[1:-1],
        rtol=1e-9,
    )
    np.testing.assert_array_equal(
        circuit.likelihood(events=np.array([[-50.0], [50.0]])), [0.0, 0.0]
    )
