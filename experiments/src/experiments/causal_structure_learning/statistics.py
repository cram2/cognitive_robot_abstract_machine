"""
Paired tests of whether learners differ, over the datasets they all ran on
:cite:p:`demsar2006statistical`: the Wilcoxon signed-rank test for two learners, the
Friedman test for more, and Holm's correction across tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy import stats

from experiments.experiment_definitions import ExperimentResult

# %% the result of a test


@dataclass(kw_only=True)
class PairedTest(ExperimentResult):
    """
    One test of whether learners differ in one measurement over the same datasets.
    """

    measurement: str
    """
    The measurement compared.
    """

    learners: str
    """
    The learners compared, joined by commas.
    """

    test: str
    """
    The test's name.
    """

    dataset_count: int
    """
    How many datasets every learner finished on.
    """

    mean_difference: float | None
    """
    The first learner's mean measurement minus the second's, over those datasets;
    ``None`` for more than two learners.
    """

    statistic: float
    """
    The test's statistic.
    """

    p_value: float
    """
    The test's p-value.
    """

    holm_adjusted_p_value: float
    """
    The p-value corrected for the other tests of the table by Holm's step-down method.
    """


# %% the tests


@dataclass(kw_only=True)
class SignificanceTestResult:
    """
    A test's statistic and its p-value.
    """

    statistic: float
    """
    The statistic.
    """

    p_value: float
    """
    The p-value.
    """


@dataclass(kw_only=True)
class PairedTests:
    """
    Runs the paired tests over learners' measurements on the same datasets.
    """

    @staticmethod
    def wilcoxon(*, first: npt.NDArray, second: npt.NDArray) -> SignificanceTestResult:
        """
        :param first: One learner's measurement per dataset.
        :param second: Another's, on the same datasets in the same order.
        :return: The signed-rank statistic and its two-sided p-value.
        """
        result = stats.wilcoxon(first, second)
        return SignificanceTestResult(
            statistic=float(result.statistic), p_value=float(result.pvalue)
        )

    @staticmethod
    def friedman(*, measurements: npt.NDArray) -> SignificanceTestResult:
        """
        :param measurements: One row per learner, one column per dataset.
        :return: Friedman's statistic and its p-value.
        """
        result = stats.friedmanchisquare(*measurements)
        return SignificanceTestResult(
            statistic=float(result.statistic), p_value=float(result.pvalue)
        )

    @staticmethod
    def holm_adjusted(*, p_values: list[float]) -> list[float]:
        """
        :param p_values: The p-values of several tests.
        :return: Each corrected by Holm's step-down method, in the same order.
        """
        order = np.argsort(p_values)
        adjusted = np.empty(len(p_values))
        running = 0.0
        for rank, index in enumerate(order):
            running = max(running, (len(p_values) - rank) * p_values[index])
            adjusted[index] = min(1.0, running)
        return [float(value) for value in adjusted]
