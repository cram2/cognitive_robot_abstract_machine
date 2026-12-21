"""
Estimators of the mutual information between every pair of variables of a dataset, which
Chow-Liu trees are built on.
"""

from __future__ import annotations

# %% imports
from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from krrood.random_events.variable import Continuous
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.preprocessing import OrdinalEncoder
from sortedcontainers import SortedSet

from krrood.probabilistic_models.causal_structure.discretization import Discretizer
from krrood.probabilistic_models.contingency_counts import ContingencyCounts
from krrood.probabilistic_models.seed_sequence import DependsOnSeedSequence
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    HostSampleValues,
    LevelPairValues,
    SampleLevels,
    VariablePairValues,
)
from krrood.probabilistic_models.learning.structure.exceptions import (
    UnsupportedMutualInformationVariableError,
)


# %% estimators


@dataclass(kw_only=True)
class MutualInformationEstimator(ABC):
    """
    A way of estimating the mutual information in nats between every pair of columns of
    a dataset.
    """

    @abstractmethod
    def estimate(
        self, *, variables: SortedSet, data: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        :param variables: The variables, one per column.
        :param data: The rows, encoded as the circuits read them.
        :return: The symmetric matrix of mutual information, zero on the diagonal.
        """
        raise NotImplementedError


@dataclass(kw_only=True)
class BinnedMutualInformation(MutualInformationEstimator):
    """
    The mutual information of the empirical distribution of the rows discretized by the
    :class:`~krrood.probabilistic_models.causal_structure.discretization.Discretizer`.
    """

    number_of_bins: int = 10
    """
    The number of quantile bins a continuous variable with many values is cut into.
    """

    rows_per_chunk: int = 65536
    """
    The number of rows counted at once, which bounds the memory of the count to about
    four bytes per row of a chunk and level of every variable.
    """

    def discretize_rows(
        self, *, variables: SortedSet, data: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.int64]:
        """
        :param variables: The variables, one per column.
        :param data: The rows, encoded as the circuits read them.
        :return: The level of every value, counted from zero per variable; every state
            of a symbolic variable is a level of its own.
        """
        result = np.zeros(data.shape, dtype=np.int64)
        continuous_columns = [
            index
            for index, variable in enumerate(variables)
            if isinstance(variable, Continuous)
        ]
        if continuous_columns:
            frame = pd.DataFrame(
                {variables[index].name: data[:, index] for index in continuous_columns}
            )
            result[:, continuous_columns] = (
                Discretizer(bin_count=self.number_of_bins)
                .fit_transform(frame)
                .to_numpy(dtype=np.int64)
            )
        for index, variable in enumerate(variables):
            if isinstance(variable, Continuous):
                continue
            result[:, index] = self.symbolic_levels(values=data[:, index])
        return result

    @staticmethod
    def symbolic_levels(*, values: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
        """
        :param values: The values of a symbolic variable, encoded as the circuits read
            them.
        :return: The level of every value: the rank of its text among the texts of the
            distinct values, as the :class:`Discretizer` gives a column of text.
        """
        distinct_values, value_of_rows = np.unique(values, return_inverse=True)
        level_of_distinct_values = OrdinalEncoder().fit_transform(
            distinct_values.astype(str)[:, None]
        )[:, 0]
        return level_of_distinct_values.astype(np.int64).take(value_of_rows)

    def estimate(
        self, *, variables: SortedSet, data: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        return self.estimate_from_levels(
            levels=self.discretize_rows(variables=variables, data=data)
        )

    def estimate_from_levels(
        self,
        *,
        levels: SampleLevels,
        row_counts: HostSampleValues | None = None,
    ) -> VariablePairValues:
        """
        :param levels: The level of every value, counted from zero per column, as
            :meth:`discretize_rows` gives them.
        :param row_counts: How often every row occurs, once each if ``None``.
        :return: The symmetric matrix of the mutual information of the empirical
            distribution of the levels, zero on the diagonal.
        """
        counts = self.joint_level_counts(levels=levels, row_counts=row_counts)
        joint = counts.counts / counts.total
        marginal = np.diag(joint)
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(
                joint > 0, joint * np.log(joint / np.outer(marginal, marginal)), 0.0
            )
        return counts.summed_per_pair_of_variables(terms=terms)

    def joint_level_counts(
        self,
        *,
        levels: SampleLevels,
        row_counts: HostSampleValues | None = None,
    ) -> JointLevelCounts:
        """
        :param levels: The level of every value, counted from zero per column, as
            :meth:`discretize_rows` gives them.
        :param row_counts: How often every row occurs, once each if ``None``.
        :return: How often every pair of levels of every pair of columns occurs together.
        """
        number_of_variables = levels.shape[1]
        if row_counts is None:
            row_counts = np.ones(len(levels), dtype=np.int64)
        number_of_levels = levels.max(axis=0) + 1
        offsets = np.concatenate([[0], np.cumsum(number_of_levels)])
        total_levels = int(offsets[-1])
        joint_counts = np.zeros((total_levels, total_levels))
        for start in range(0, len(levels), self.rows_per_chunk):
            chunk = levels[start : start + self.rows_per_chunk]
            one_hot = np.zeros((len(chunk), total_levels), dtype=np.float32)
            one_hot[
                np.repeat(np.arange(len(chunk)), number_of_variables),
                (chunk + offsets[:-1]).ravel(),
            ] = 1.0
            counts_of_chunk = row_counts[start : start + self.rows_per_chunk]
            joint_counts += (
                one_hot * counts_of_chunk[:, None].astype(np.float32)
            ).T @ one_hot
        return JointLevelCounts(
            counts=joint_counts,
            number_of_levels=number_of_levels,
            total=float(row_counts.sum()),
        )


@dataclass(kw_only=True)
class JointLevelCounts:
    """
    How often every pair of levels of every pair of columns of discretized rows occurs
    together.
    """

    counts: LevelPairValues
    """
    The count of every pair of levels, the levels of all columns one after another along
    both axes; the diagonal holds the count of every level.
    """

    number_of_levels: npt.NDArray[np.int64]
    """
    The number of levels of every column.
    """

    total: float
    """
    The number of rows.
    """

    def contingency_counts(self) -> ContingencyCounts:
        """
        :return: The counts of every pair of levels against the product of the counts of
            the two levels over the number of rows.
        """
        marginal = np.diag(self.counts)
        return ContingencyCounts(
            observed=self.counts, expected=np.outer(marginal, marginal) / self.total
        )

    def summed_per_pair_of_variables(
        self, *, terms: LevelPairValues
    ) -> VariablePairValues:
        """
        :param terms: A number for every pair of levels, shaped as :attr:`counts`.
        :return: The sum of the terms over the levels of every pair of columns, zero on
            the diagonal.
        """
        number_of_variables = len(self.number_of_levels)
        total_levels = int(self.number_of_levels.sum())
        level_of_variable = np.zeros((total_levels, number_of_variables))
        level_of_variable[
            np.arange(total_levels),
            np.repeat(np.arange(number_of_variables), self.number_of_levels),
        ] = 1.0
        result = level_of_variable.T @ terms @ level_of_variable
        np.fill_diagonal(result, 0.0)
        return result


@dataclass(kw_only=True)
class GaussianMutualInformation(MutualInformationEstimator):
    """
    The mutual information of the Gaussian with the correlations of the rows,
    :math:`-\\frac{1}{2} \\log(1 - \\rho^2)` for a pair of correlation :math:`\\rho`.

    It measures linear dependence only and is defined for continuous variables only.
    """

    def estimate(
        self, *, variables: SortedSet, data: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        :raises UnsupportedMutualInformationVariableError: If a variable is not
            continuous.
        """
        for variable in variables:
            if not isinstance(variable, Continuous):
                raise UnsupportedMutualInformationVariableError(
                    variable=variable, estimator=self
                )
        with np.errstate(divide="ignore", invalid="ignore"):
            correlation = np.nan_to_num(np.corrcoef(data, rowvar=False))
        # a perfect correlation has infinite information; keep it the largest finite one
        squared = np.minimum(np.atleast_2d(correlation) ** 2, np.nextafter(1.0, 0.0))
        result = -0.5 * np.log1p(-squared)
        np.fill_diagonal(result, 0.0)
        return result


@dataclass(kw_only=True)
class NearestNeighbourMutualInformation(
    MutualInformationEstimator, DependsOnSeedSequence
):
    """
    The nearest neighbour estimate of the mutual information
    :cite:`kraskov2004estimating` as :mod:`sklearn.feature_selection` computes it, for
    symbolic and continuous variables alike, averaged over both directions of every
    pair.
    """

    neighbours: int = 3
    """
    The number of neighbours of every row the estimate counts in.
    """

    maximum_rows: int | None = 10000
    """
    The most rows the estimate is computed on, sampled without replacement from more;
    every row if ``None``.
    """

    def rows_to_estimate_on(
        self, *, data: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        """
        :param data: The rows.
        :return: The rows themselves if there are at most :attr:`maximum_rows`, else
            that many of them drawn without replacement.
        """
        if self.maximum_rows is None or len(data) <= self.maximum_rows:
            return data
        return data[
            self.seed_sequence.random_number_generator().choice(
                len(data), size=self.maximum_rows, replace=False
            )
        ]

    def estimate(
        self, *, variables: SortedSet, data: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.float64]:
        rows = self.rows_to_estimate_on(data=data)
        [noise_seed_sequence] = self.seed_sequence.children(number=1)
        symbolic = np.array(
            [not isinstance(variable, Continuous) for variable in variables]
        )
        columns = rows.copy()
        for index in np.flatnonzero(symbolic).tolist():
            columns[:, index] = np.unique(rows[:, index], return_inverse=True)[1]
        directed = np.stack(
            [
                (mutual_info_classif if symbolic[index] else mutual_info_regression)(
                    columns,
                    columns[:, index],
                    discrete_features=symbolic,
                    n_neighbors=self.neighbours,
                    random_state=noise_seed_sequence.integer_seed(),
                )
                for index in range(len(variables))
            ]
        )
        result = (directed + directed.T) / 2.0
        np.fill_diagonal(result, 0.0)
        return result
