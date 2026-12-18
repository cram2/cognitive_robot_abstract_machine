"""
Tests of the randomized dependence coefficient between variables of mixed types.
"""

from __future__ import annotations

import numpy as np
import pytest
from krrood.random_events.set import Set
from krrood.random_events.variable import Continuous, Symbolic
from sortedcontainers import SortedSet

from krrood.probabilistic_models.learning.structure.randomized_dependence_coefficient import (
    RandomizedDependenceCoefficient,
)
from krrood.probabilistic_models.learning.structure.training_rows import TrainingRows

# %% fixtures


@pytest.fixture
def random_number_generator() -> np.random.Generator:
    """
    The source of the data and of the random features.
    """
    return np.random.default_rng(0)


@pytest.fixture
def colour() -> Symbolic:
    """
    A symbolic variable with three values.
    """
    return Symbolic(
        name="colour", domain=Set.from_iterable(iterable=["red", "green", "blue"])
    )


@pytest.fixture
def mixed_data(random_number_generator, colour) -> tuple[list, np.ndarray]:
    """
    The variables and rows of a continuous variable, its square up to noise, a symbolic
    variable that is its sign and an independent continuous variable.
    """
    rows = 2000
    first = random_number_generator.normal(size=rows)
    square = first**2 + 0.05 * random_number_generator.normal(size=rows)
    sign = (first > 0).astype(float) + (first > 1).astype(float)
    independent = random_number_generator.normal(size=rows)
    variables = [
        Continuous(name="first"),
        Continuous(name="square"),
        colour,
        Continuous(name="independent"),
    ]
    return variables, np.column_stack([first, square, sign, independent])


@pytest.fixture
def coefficients(mixed_data, random_number_generator) -> np.ndarray:
    """
    The coefficients of every pair of the mixed variables.
    """
    variables, data = mixed_data
    dependence = RandomizedDependenceCoefficient()
    features = dependence.features(
        data=data,
        variables=variables,
        random_number_generator=random_number_generator,
    )
    return dependence.coefficients(features=features)


# %% coefficients


def test_a_nonlinear_dependence_is_found(coefficients):
    assert coefficients[0, 1] > 0.9


def test_a_symbolic_variable_depending_on_a_continuous_one_is_found(coefficients):
    assert coefficients[0, 2] > 0.9


def test_independent_variables_have_a_small_coefficient(coefficients):
    assert np.all(coefficients[3, :3] < 0.2)


def test_the_coefficients_are_symmetric_correlations(coefficients):
    np.testing.assert_allclose(coefficients, coefficients.T)
    assert np.all((coefficients >= 0) & (coefficients <= 1 + 1e-9))


def test_a_constant_variable_is_independent_of_everything(random_number_generator):
    data = np.column_stack([np.ones(100), random_number_generator.normal(size=100)])
    dependence = RandomizedDependenceCoefficient()
    features = dependence.features(
        data=data,
        variables=[Continuous(name="constant"), Continuous(name="noise")],
        random_number_generator=random_number_generator,
    )
    assert dependence.coefficients(features=features)[0, 1] == 0.0


# %% feature maps


def test_the_copula_of_new_values_is_the_share_of_reference_values_below(
    random_number_generator, colour
):
    data = np.array([[1.0, 0.0], [2.0, 2.0], [3.0, 2.0], [4.0, 1.0]])
    continuous_map, symbolic_map = RandomizedDependenceCoefficient().feature_maps(
        data=data,
        variables=[Continuous(name="value"), colour],
        random_number_generator=random_number_generator,
    )
    np.testing.assert_allclose(
        continuous_map.copula(values=np.array([0.0, 2.5, 9.0])), [[0.0], [0.5], [1.0]]
    )
    # one column per state: a row in the state counts every reference, else the others
    np.testing.assert_allclose(
        symbolic_map.copula(values=np.array([2.0])), [[0.75, 0.75, 1.0]]
    )


def test_column_features_are_those_of_the_selected_columns(colour):
    """
    The features of columns of the training rows are those of the rows' values in these
    columns, under the same random projections.
    """
    data = np.random.default_rng(1).integers(0, 3, size=(50, 3)).astype(float)
    variables = SortedSet([Continuous(name="a"), Continuous(name="b"), colour])
    columns = np.array([2, 0])
    rows = np.arange(10, 40)
    dependence = RandomizedDependenceCoefficient()

    training_rows = TrainingRows(data=data, variables=variables)

    maps = dependence.column_feature_maps(
        training_rows=training_rows,
        rows=rows,
        columns=columns,
        random_number_generator=np.random.default_rng(0),
    )

    expected = dependence.features(
        data=data[np.ix_(rows, columns)],
        variables=[variables[2], variables[0]],
        random_number_generator=np.random.default_rng(0),
    )
    for features, expected_features in zip(
        maps.features(training_rows=training_rows, rows=rows),
        expected,
    ):
        np.testing.assert_allclose(features, expected_features)
