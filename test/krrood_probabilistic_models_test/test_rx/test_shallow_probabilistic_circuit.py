from __future__ import annotations

import numpy as np
import pytest
from krrood.random_events.interval import SimpleInterval
from krrood.random_events.variable import Continuous

from krrood.probabilistic_models.distributions.uniform import UniformDistribution
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProductUnit,
    ShallowProbabilisticCircuit,
    SumUnit,
    leaf,
)

# %% fixtures


@pytest.fixture
def variable() -> Continuous:
    return Continuous(name="x")


def shallow_uniform_mixture(
    variable: Continuous, intervals: list[SimpleInterval]
) -> ShallowProbabilisticCircuit:
    """
    Create a shallow circuit that mixes uniform distributions over the given intervals
    with equal weights.
    """
    circuit = ShallowProbabilisticCircuit()
    root = SumUnit(probabilistic_circuit=circuit)
    for interval in intervals:
        product = ProductUnit(probabilistic_circuit=circuit)
        product.add_subcircuit(
            subcircuit=leaf(
                UniformDistribution(variable=variable, interval=interval), circuit
            )
        )
        root.add_subcircuit(subcircuit=product, log_weight=np.log(1 / len(intervals)))
    return circuit


# %% total variation distance


def test_total_variation_distance_of_overlapping_models(variable: Continuous):
    model = shallow_uniform_mixture(
        variable, [SimpleInterval.from_data(lower=0, upper=2)]
    )
    other = shallow_uniform_mixture(
        variable, [SimpleInterval.from_data(lower=1, upper=3)]
    )

    # Both densities are 1/2 and overlap on [1, 2), so half of the mass differs.
    assert model.total_variation_distance(other=other) == pytest.approx(0.5)


def test_total_variation_distance_of_mixtures(variable: Continuous):
    model = shallow_uniform_mixture(
        variable,
        [
            SimpleInterval.from_data(lower=0, upper=1),
            SimpleInterval.from_data(lower=1, upper=2),
        ],
    )
    other = shallow_uniform_mixture(
        variable, [SimpleInterval.from_data(lower=0, upper=4)]
    )

    # The model has density 1/2 on [0, 2), the other 1/4 on [0, 4).
    assert model.total_variation_distance(other=other) == pytest.approx(0.5)


def test_total_variation_distance_of_disjoint_models_is_one(variable: Continuous):
    model = shallow_uniform_mixture(
        variable, [SimpleInterval.from_data(lower=0, upper=1)]
    )
    other = shallow_uniform_mixture(
        variable, [SimpleInterval.from_data(lower=2, upper=3)]
    )

    assert model.total_variation_distance(other=other) == pytest.approx(1)


def test_total_variation_distance_of_identical_models_is_zero(variable: Continuous):
    model = shallow_uniform_mixture(
        variable, [SimpleInterval.from_data(lower=0, upper=1)]
    )

    assert model.total_variation_distance(other=model) == pytest.approx(0)


def test_total_variation_distance_where_a_component_boundary_splits_an_overlap(
    variable: Continuous,
):
    model = shallow_uniform_mixture(
        variable,
        [
            SimpleInterval.from_data(lower=0, upper=2),
            SimpleInterval.from_data(lower=1, upper=3),
        ],
    )
    other = shallow_uniform_mixture(
        variable, [SimpleInterval.from_data(lower=0, upper=3)]
    )

    # The model has density 1/4, 1/2, 1/4 on [0, 1), [1, 2), [2, 3); the other has 1/3.
    assert model.total_variation_distance(other=other) == pytest.approx(1 / 6)
