"""
Tests of which pairs of variables the rows below a product of a sum product network show
dependent.
"""

from __future__ import annotations

# %% imports
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import chi2

from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
)
from krrood.probabilistic_models.learning.structure.randomized_dependence_coefficient import (
    RandomizedDependenceCoefficient,
)
from krrood.probabilistic_models.learning.structure.training_rows import (
    RowSample,
    TrainingRows,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    HostSampleValues,
    SampleLevels,
    SampleRows,
    VariableIndices,
    VariablePairMask,
    VariablePairValues,
)

# %% pairwise dependence


@dataclass(kw_only=True)
class PairwiseDependenceTest(ABC):
    """
    Decides for every pair of variables whether weighted rows show them dependent.
    """

    @abstractmethod
    def dependent_pairs(
        self,
        *,
        training_rows: TrainingRows,
        rows: SampleRows,
        columns: VariableIndices,
        weights: HostSampleValues,
        random_number_generator: np.random.Generator,
    ) -> VariablePairMask:
        """
        :param training_rows: All training rows.
        :param rows: The indices of the rows to test on.
        :param columns: The indices of the variables.
        :param weights: The positive weight of each of the rows.
        :param random_number_generator: The source of the randomness of the test.
        :return: The symmetric matrix of whether every pair of the variables counts as
            dependent.
        """
        raise NotImplementedError


# %% chi-square tests on discretized rows


@dataclass(kw_only=True)
class ChiSquareDependenceTest(PairwiseDependenceTest, ABC):
    """
    A test of independence on the discretized rows whose statistic is chi-square
    distributed under independence, with the product of the numbers of observed levels
    less one of the two variables as degrees of freedom.
    """

    significance_level: float = 0.0015
    """
    The p-value below which two variables count as dependent.
    """

    def dependent_pairs(
        self,
        *,
        training_rows: TrainingRows,
        rows: SampleRows,
        columns: VariableIndices,
        weights: HostSampleValues,
        random_number_generator: np.random.Generator,
    ) -> VariablePairMask:
        levels = training_rows.levels[np.ix_(rows, columns)]
        statistic = self.statistics(
            levels=levels,
            weights=weights,
            mutual_information=training_rows.mutual_information,
        )
        observed_levels = np.array([len(np.unique(column)) for column in levels.T])
        freedom = np.outer(observed_levels - 1, observed_levels - 1)
        return (freedom > 0) & (
            chi2.sf(statistic, np.maximum(freedom, 1)) < self.significance_level
        )

    @abstractmethod
    def statistics(
        self,
        *,
        levels: SampleLevels,
        weights: HostSampleValues,
        mutual_information: BinnedMutualInformation,
    ) -> VariablePairValues:
        """
        :param levels: The rows, discretized.
        :param weights: The weight of every row.
        :param mutual_information: The counting of the levels.
        :return: The symmetric matrix of the statistic of every pair of variables.
        """
        raise NotImplementedError


@dataclass(kw_only=True)
class GTest(ChiSquareDependenceTest):
    """
    The G-test of :cite:`gens2013learning`: twice the weighted number of rows times the
    mutual information in nats.
    """

    def statistics(
        self,
        *,
        levels: SampleLevels,
        weights: HostSampleValues,
        mutual_information: BinnedMutualInformation,
    ) -> VariablePairValues:
        return (
            2
            * weights.sum()
            * mutual_information.estimate_from_levels(levels=levels, row_counts=weights)
        )


@dataclass(kw_only=True)
class PearsonChiSquareTest(ChiSquareDependenceTest):
    """
    Pearson's chi-square test of :cite:`ghandi2024soft` on the weighted contingency
    tables of the levels.
    """

    def statistics(
        self,
        *,
        levels: SampleLevels,
        weights: HostSampleValues,
        mutual_information: BinnedMutualInformation,
    ) -> VariablePairValues:
        counts = mutual_information.joint_level_counts(
            levels=levels, row_counts=weights
        )
        marginal = np.diag(counts.counts)
        expected = np.outer(marginal, marginal) / counts.total
        with np.errstate(divide="ignore", invalid="ignore"):
            terms = np.where(
                expected > 0, (counts.counts - expected) ** 2 / expected, 0.0
            )
        return counts.summed_per_pair_of_variables(terms=terms)


# %% randomized dependence coefficient


@dataclass(kw_only=True)
class RandomizedDependenceTest(PairwiseDependenceTest):
    """
    Counts two variables as dependent if their randomized dependence coefficient exceeds
    a threshold, as in :cite:`molina2018mixed`; the weights are not read.
    """

    dependence: RandomizedDependenceCoefficient = field(
        default_factory=RandomizedDependenceCoefficient
    )
    """
    The measure of dependence between the variables.
    """

    threshold: float = 0.3
    """
    The coefficient above which two variables count as dependent, :math:`\\alpha` of
    :cite:`molina2018mixed`.
    """

    row_sample: RowSample = field(default_factory=lambda: RowSample(most_rows=10000))
    """
    The rows the coefficient is computed on.
    """

    def dependent_pairs(
        self,
        *,
        training_rows: TrainingRows,
        rows: SampleRows,
        columns: VariableIndices,
        weights: HostSampleValues,
        random_number_generator: np.random.Generator,
    ) -> VariablePairMask:
        compared = self.row_sample.drawn(
            rows=rows, random_number_generator=random_number_generator
        )
        maps = self.dependence.column_feature_maps(
            training_rows=training_rows,
            rows=compared,
            columns=columns,
            random_number_generator=random_number_generator,
        )
        return (
            self.dependence.coefficients(
                features=maps.features(training_rows=training_rows, rows=compared)
            )
            > self.threshold
        )
