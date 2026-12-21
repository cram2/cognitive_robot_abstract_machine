"""
Tests of the tests of which pairs of variables weighted rows show dependent.
"""

from __future__ import annotations

# %% imports
import numpy as np
import pytest
from scipy.stats import chi2_contingency

from krrood.probabilistic_models.learning.structure.dependence_tests import (
    GTest,
    PairwiseDependenceTest,
    PearsonChiSquareTest,
    RandomizedDependenceTest,
)
from krrood.probabilistic_models.learning.structure.learn_sum_product_network.learn_sum_product_network import (
    SumProductNetworkLearning,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
)
from krrood.probabilistic_models.learning.structure.training_rows import TrainingRows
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


# %% groups of dependent variables


@pytest.mark.parametrize(
    "dependence_test", [GTest(), PearsonChiSquareTest(), RandomizedDependenceTest()]
)
def test_dependent_pairs_are_the_pairs_that_copy_each_other(
    independent_pairs, dependence_test: PairwiseDependenceTest
):
    """
    Every test finds every pair dependent within and independent of the others.
    """
    rows = independent_pairs.rows()
    columns = np.arange(independent_pairs.number_of_variables)

    dependent = dependence_test.dependent_pairs(
        training_rows=TrainingRows(data=rows, variables=independent_pairs.variables),
        rows=np.arange(len(rows)),
        columns=columns,
        weights=np.ones(len(rows)),
        random_number_generator=np.random.default_rng(0),
    )

    groups = SumProductNetworkLearning.connected_groups(
        dependent=dependent, columns=columns
    )
    assert {frozenset(group.tolist()) for group in groups} == (
        independent_pairs.copied_pairs
    )


# %% Pearson's chi-square statistic


def test_pearson_statistic_of_unit_weights_is_that_of_the_contingency_table(bits):
    """
    With rows of weight one, the statistic of a pair of variables is Pearson's chi-
    square statistic of their contingency table.
    """
    levels = bits.rows().astype(np.int64)

    statistics = PearsonChiSquareTest().statistics(
        levels=levels,
        weights=np.ones(len(levels)),
        mutual_information=BinnedMutualInformation(),
    )

    table = np.zeros((2, 2))
    np.add.at(table, (levels[:, 0], levels[:, 1]), 1.0)
    expected, *_ = chi2_contingency(table, correction=False)
    assert statistics[0, 1] == pytest.approx(expected, rel=1e-5)
    assert statistics[1, 0] == pytest.approx(expected, rel=1e-5)
    np.testing.assert_array_equal(np.diag(statistics), 0.0)


def test_pearson_statistic_counts_a_row_of_weight_two_twice(bits):
    """
    A row of weight two adds to the weighted contingency tables as two copies of it.
    """
    test = PearsonChiSquareTest()
    levels = bits.rows().astype(np.int64)
    weights = np.ones(len(levels))
    weights[:10] = 2.0

    weighted = test.statistics(
        levels=levels, weights=weights, mutual_information=BinnedMutualInformation()
    )
    duplicated = test.statistics(
        levels=np.vstack([levels[:10], levels]),
        weights=np.ones(len(levels) + 10),
        mutual_information=BinnedMutualInformation(),
    )

    np.testing.assert_allclose(weighted, duplicated, rtol=1e-5)


def test_pearson_statistic_of_fractional_weights_is_that_of_the_weighted_table():
    """
    Rows of large fractional weights that are nearly independent give the small
    statistic of the contingency table of their weights.
    """
    levels = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    weights = np.array([250000.3, 250040.7, 250040.1, 250000.9])

    statistics = PearsonChiSquareTest().statistics(
        levels=levels, weights=weights, mutual_information=BinnedMutualInformation()
    )

    expected, *_ = chi2_contingency(weights.reshape(2, 2), correction=False)
    assert statistics[0, 1] == pytest.approx(expected, rel=1e-2)


# %% the G statistic


def test_g_statistic_is_twice_the_weighted_rows_times_the_mutual_information(bits):
    """
    The G statistic of a pair is twice the summed weight times their mutual information
    in nats.
    """
    levels = bits.rows().astype(np.int64)
    weights = np.linspace(0.5, 1.5, len(levels))
    mutual_information = BinnedMutualInformation()

    statistics = GTest().statistics(
        levels=levels, weights=weights, mutual_information=mutual_information
    )

    np.testing.assert_allclose(
        statistics,
        2
        * weights.sum()
        * mutual_information.estimate_from_levels(levels=levels, row_counts=weights),
    )


# %% randomized dependence coefficient


def test_no_pair_exceeds_a_threshold_of_one(bits):
    """
    The coefficient is at most one, so a threshold of one finds even copies of each
    other independent.
    """
    rows = bits.rows()

    dependent = RandomizedDependenceTest(threshold=1.0).dependent_pairs(
        training_rows=TrainingRows(data=rows, variables=bits.variables),
        rows=np.arange(len(rows)),
        columns=np.arange(bits.number_of_variables),
        weights=np.ones(len(rows)),
        random_number_generator=np.random.default_rng(0),
    )

    assert not dependent.any()
