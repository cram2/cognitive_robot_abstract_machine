"""
Counts of co-occurring levels against the counts independence would lead to expect, and
the statistics of tests of independence that compare the two.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

# %% observed and expected counts


@dataclass(kw_only=True)
class ContingencyCounts:
    """
    Observed counts of combinations of levels and the counts expected of them if the
    levels were independent, of the same shape.
    """

    observed: npt.NDArray[np.float64]
    """
    How often every combination of levels occurs.
    """

    expected: npt.NDArray[np.float64]
    """
    How often every combination of levels would occur if the levels were independent.
    """

    @classmethod
    def from_levels_within_groups(
        cls,
        *,
        first: npt.NDArray[np.integer],
        second: npt.NDArray[np.integer],
        groups: npt.NDArray[np.integer],
    ) -> ContingencyCounts:
        """
        :param first: The level of the first variable in every row.
        :param second: The level of the second variable in every row.
        :param groups: The group of every row.
        :return: One contingency table of the two variables per group, the groups along
            the first axis, each expecting independence within its group.
        """
        shape = (groups.max() + 1, first.max() + 1, second.max() + 1)
        observed = (
            np.bincount(
                np.ravel_multi_index((groups, first, second), shape),
                minlength=int(np.prod(shape)),
            )
            .reshape(shape)
            .astype(np.float64)
        )
        return cls(
            observed=observed,
            expected=observed.sum(axis=2, keepdims=True)
            * observed.sum(axis=1, keepdims=True)
            / np.maximum(observed.sum(axis=(1, 2), keepdims=True), 1),
        )

    def likelihood_ratio_terms(self) -> npt.NDArray[np.float64]:
        """
        :return: The term :math:`2 O \\log(O / E)` of the likelihood-ratio statistic
            (G²) of every combination, zero where none was observed.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(
                self.observed > 0,
                2 * self.observed * np.log(self.observed / self.expected),
                0.0,
            )

    def likelihood_ratio_statistic(self) -> float:
        """
        :return: The likelihood-ratio statistic (G²), summed over every combination.
        """
        return float(self.likelihood_ratio_terms().sum())

    def pearson_terms(self) -> npt.NDArray[np.float64]:
        """
        :return: The term :math:`(O - E)^2 / E` of Pearson's chi-square statistic of
            every combination, zero where none was expected.
        """
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(
                self.expected > 0,
                (self.observed - self.expected) ** 2 / self.expected,
                0.0,
            )
