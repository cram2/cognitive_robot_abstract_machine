"""
Tests of observed and expected counts of levels and the statistics comparing them.
"""

from __future__ import annotations

# %% imports
import numpy as np
import pytest
from scipy.stats import chi2_contingency

from krrood.probabilistic_models.contingency_counts import ContingencyCounts

# %% fixtures


@pytest.fixture
def levels() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Two dependent variables of three and two levels in rows that fall into two groups.
    """
    generator = np.random.default_rng(0)
    first = generator.integers(0, 3, size=500)
    second = (first + generator.integers(0, 2, size=500) > 1).astype(np.int64)
    groups = generator.integers(0, 2, size=500)
    return first, second, groups


# %% one group


def test_likelihood_ratio_statistic_of_one_group_is_the_g_statistic(levels):
    """
    In a single group the statistic is the G statistic of the contingency table.
    """
    first, second, _ = levels

    counts = ContingencyCounts.from_levels_within_groups(
        first=first, second=second, groups=np.zeros(len(first), dtype=np.int64)
    )

    expected, *_ = chi2_contingency(
        counts.observed[0], correction=False, lambda_="log-likelihood"
    )
    assert counts.likelihood_ratio_statistic() == pytest.approx(expected)


def test_pearson_terms_of_one_group_sum_to_the_chi_square_statistic(levels):
    """
    In a single group the Pearson terms sum to the chi-square statistic of the table.
    """
    first, second, _ = levels

    counts = ContingencyCounts.from_levels_within_groups(
        first=first, second=second, groups=np.zeros(len(first), dtype=np.int64)
    )

    expected, *_ = chi2_contingency(counts.observed[0], correction=False)
    assert counts.pearson_terms().sum() == pytest.approx(expected)


# %% several groups


def test_likelihood_ratio_statistic_within_groups_is_summed_over_the_groups(levels):
    """
    Independence is expected within every group, so the statistic is the sum of the
    statistics of the groups.
    """
    first, second, groups = levels

    statistic = ContingencyCounts.from_levels_within_groups(
        first=first, second=second, groups=groups
    ).likelihood_ratio_statistic()

    assert statistic == pytest.approx(
        sum(
            ContingencyCounts.from_levels_within_groups(
                first=first[groups == group],
                second=second[groups == group],
                groups=np.zeros(int((groups == group).sum()), dtype=np.int64),
            ).likelihood_ratio_statistic()
            for group in np.unique(groups)
        )
    )
