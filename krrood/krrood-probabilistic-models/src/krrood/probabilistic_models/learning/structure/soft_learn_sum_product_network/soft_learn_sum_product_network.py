"""
Structure learning of sum product networks by soft clustering, SoftLearn of
:cite:`ghandi2024soft`: LearnSPN in which every row carries a weight that a sum shares
among its clusters, instead of giving the row wholly to one.
"""

from __future__ import annotations

# %% imports
from abc import ABC
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_array
from scipy.special import logsumexp, softmax

from krrood.probabilistic_models.learning.structure.learn_sum_product_network.learn_sum_product_network import (
    NaiveBayesMixture,
    SumProductNetworkLearning,
)
from krrood.probabilistic_models.learning.structure.continuous_leaf_fitting import (
    ContinuousLeafFitting,
    UnbiasedGaussianLeafFitting,
)
from krrood.probabilistic_models.learning.structure.dependence_tests import (
    PairwiseDependenceTest,
    PearsonChiSquareTest,
)
from krrood.probabilistic_models.learning.structure.row_clustering import (
    LevelClustering,
    RowClustering,
)
from krrood.probabilistic_models.learning.structure.soft_learn_sum_product_network.exceptions import (
    NoClustersError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    ClusterLevelValues,
    HostSampleValues,
    SampleClusterValues,
    SampleLevels,
)


# %% soft clustering of rows


@dataclass(kw_only=True)
class SoftRowClustering(LevelClustering, ABC):
    """
    Shares every weighted row of discrete levels among a fixed number of clusters.
    """

    number_of_clusters: int = 2
    """
    The number of clusters, the targeted number of children of a sum.
    """

    maximum_iterations: int = 100
    """
    The most iterations the clustering runs.
    """

    tolerance: float = 1e-4
    """
    The change of an iteration below which the clustering counts as converged.
    """

    def __post_init__(self) -> None:
        """
        :raises NoClustersError: If :attr:`number_of_clusters` is smaller than one.
        """
        if self.number_of_clusters < 1:
            raise NoClustersError(number_of_clusters=self.number_of_clusters)


@dataclass(kw_only=True)
class WeightedExpectationMaximization(SoftRowClustering):
    """
    Fits a naive Bayes mixture to the weighted rows by expectation maximization,
    starting from shares drawn from a flat Dirichlet; the share of a row in a cluster is
    the cluster's posterior probability given the row.

    The tolerance bounds the gain of the mean log-likelihood of a row.
    """

    pseudocount: float = 0.1
    """
    The count added to every level of every column in every cluster, as to the leaves.
    """

    def level_memberships(
        self,
        *,
        levels: SampleLevels,
        weights: HostSampleValues,
        random_number_generator: np.random.Generator,
    ) -> SampleClusterValues:
        mixture = NaiveBayesMixture.from_levels(
            levels=levels, pseudocount=self.pseudocount
        )
        shares = random_number_generator.dirichlet(
            np.ones(self.number_of_clusters), size=len(levels)
        )
        previous_mean = -np.inf
        for _ in range(self.maximum_iterations):
            joint = mixture.weighted_logarithmic_probability_tables(
                routed_weights=shares * weights[:, None]
            ).logarithmic_joint_probabilities(indicators=mixture.indicators)
            logarithmic_likelihoods = logsumexp(joint, axis=1)
            shares = np.exp(joint - logarithmic_likelihoods[:, None])
            mean = float(weights @ logarithmic_likelihoods / weights.sum())
            if mean - previous_mean < self.tolerance:
                break
            previous_mean = mean
        return shares


@dataclass(kw_only=True)
class WeightedKMeans(SoftRowClustering):
    """
    Soft k-means of :cite:`ghandi2024soft` on the indicators of the levels of the rows.

    A row :math:`d` is shared among the clusters by the softmax of
    :math:`\\beta (1 - \\|d - C_i\\| / \\sum_k \\|d - C_k\\|)`, so the nearer centroid
    :math:`C_i` is than the others, the larger the row's share in cluster :math:`i`.
    Every centroid is the mean of the rows, each weighted by its weight times its share.

    The tolerance bounds the largest move of a centroid's coordinate. The initial
    centroids are distinct rows, drawn by their summed weight.
    """

    sharpness: float = 10.0
    """
    The factor :math:`\\beta` of the softmax: the larger it is, the more of a row goes
    to its nearest centroid; zero shares every row equally.

    The paper gives no value; 10, chosen here, gives a row 1.5 times as far from one of
    two centroids as from the other 88 % of its weight in the nearer.
    """

    def level_memberships(
        self,
        *,
        levels: SampleLevels,
        weights: HostSampleValues,
        random_number_generator: np.random.Generator,
    ) -> SampleClusterValues:
        mixture = NaiveBayesMixture.from_levels(levels=levels, pseudocount=0.0)
        indicators = mixture.indicators
        _, first_rows, distinct_row_of_rows = np.unique(
            levels, axis=0, return_index=True, return_inverse=True
        )
        distinct_row_weights = np.bincount(
            distinct_row_of_rows.ravel(), weights=weights, minlength=len(first_rows)
        )
        centroids = indicators[
            first_rows[
                random_number_generator.choice(
                    len(first_rows),
                    size=min(self.number_of_clusters, len(first_rows)),
                    replace=False,
                    p=distinct_row_weights / distinct_row_weights.sum(),
                )
            ]
        ].toarray()
        for _ in range(self.maximum_iterations):
            routed_weights = (
                self.shares_of_rows(
                    indicators=indicators,
                    number_of_columns=levels.shape[1],
                    centroids=centroids,
                )
                * weights[:, None]
            )
            moved = (
                mixture.weighted_level_counts(routed_weights=routed_weights)
                / routed_weights.sum(axis=0)[:, None]
            )
            largest_move = float(np.abs(moved - centroids).max())
            centroids = moved
            if largest_move < self.tolerance:
                break
        return self.shares_of_rows(
            indicators=indicators,
            number_of_columns=levels.shape[1],
            centroids=centroids,
        )

    def shares_of_rows(
        self,
        *,
        indicators: csr_array,
        number_of_columns: int,
        centroids: ClusterLevelValues,
    ) -> SampleClusterValues:
        """
        :param indicators: The indicators of the levels of the rows.
        :param number_of_columns: The number of columns, the squared norm of every
            row's indicators.
        :param centroids: The centroid of every cluster, one row per cluster.
        :return: The share of every row in every cluster; a row as far from every
            centroid shares equally.
        """
        squared_distances = (
            number_of_columns
            - 2 * (indicators @ centroids.T)
            + (centroids**2).sum(axis=1)
        )
        distances = np.sqrt(np.maximum(squared_distances, 0.0))
        totals = distances.sum(axis=1, keepdims=True)
        relative_distances = np.divide(
            distances,
            totals,
            out=np.full_like(distances, 1.0 / len(centroids)),
            where=totals > 0,
        )
        return softmax(self.sharpness * (1 - relative_distances), axis=1)


# %% learning sum product networks by soft clustering


@dataclass(kw_only=True)
class SoftLearnSumProductNetwork(SumProductNetworkLearning):
    """
    SoftLearn of :cite:`ghandi2024soft`: a sum shares the weight of every row among the
    clusters of a soft clustering, independence is Pearson's chi-square test on the
    weighted counts, and a Gaussian leaf has the unbiased weighted scale.
    """

    dependence_test: PairwiseDependenceTest = field(
        default_factory=PearsonChiSquareTest
    )
    """
    The test of which pairs of variables the rows below a product show dependent.
    """

    clustering: RowClustering = field(default_factory=WeightedExpectationMaximization)
    """
    The soft clustering of the rows below a sum.
    """

    continuous_leaf_fitting: ContinuousLeafFitting = field(
        default_factory=UnbiasedGaussianLeafFitting
    )
    """
    The fitting of the leaves of continuous variables.
    """
