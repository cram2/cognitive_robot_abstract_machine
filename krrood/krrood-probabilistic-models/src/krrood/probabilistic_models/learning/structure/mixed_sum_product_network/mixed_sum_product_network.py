"""
Structure learning of mixed sum product networks of :cite:`molina2018mixed`: LearnSPN
for continuous and discrete variables alike, splitting variables by the randomized
dependence coefficient, clustering rows on its random features and fitting piecewise
linear leaves.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import numpy as np
from sklearn.cluster import KMeans

from krrood.probabilistic_models.learning.structure.continuous_leaf_fitting import (
    ContinuousLeafFitting,
)
from krrood.probabilistic_models.learning.structure.dependence_tests import (
    PairwiseDependenceTest,
    RandomizedDependenceTest,
)
from krrood.probabilistic_models.learning.structure.discrete_leaf_fitting import (
    DiscreteLeafFitting,
)
from krrood.probabilistic_models.learning.structure.learn_sum_product_network.learn_sum_product_network import (
    SumProductNetworkLearning,
)
from krrood.probabilistic_models.learning.structure.piecewise_linear_leaf_fitting import (
    PiecewiseLinearLeafFitting,
)
from krrood.probabilistic_models.learning.structure.randomized_dependence_coefficient import (
    RandomizedDependenceCoefficient,
)
from krrood.probabilistic_models.learning.structure.row_clustering import (
    RowClustering,
)
from krrood.probabilistic_models.learning.structure.training_rows import (
    RowSample,
    TrainingRows,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    HostSampleValues,
    SampleClusterValues,
    SampleRows,
    VariableIndices,
)

# %% clustering on random features


@dataclass(kw_only=True)
class RandomFeatureKMeans(RowClustering):
    """
    Clusters the rows by k-means on the random features of the randomized dependence
    coefficient, as in :cite:`molina2018mixed`; every row belongs wholly to its cluster
    and the weights are not read.
    """

    dependence: RandomizedDependenceCoefficient = field(
        default_factory=RandomizedDependenceCoefficient
    )
    """
    The coefficient whose random features the rows are clustered on.
    """

    number_of_clusters: int = 2
    """
    The number of clusters.
    """

    restarts: int = 10
    """
    The number of k-means runs from different centroids, of which the one with the
    smallest inertia is kept.
    """

    row_sample: RowSample = field(default_factory=lambda: RowSample(most_rows=10000))
    """
    The rows k-means is fitted to; every row joins its nearest cluster.
    """

    rows_per_chunk: int = 100000
    """
    The most rows whose features are computed at once to assign them to clusters.
    """

    def memberships(
        self,
        *,
        training_rows: TrainingRows,
        rows: SampleRows,
        columns: VariableIndices,
        weights: HostSampleValues,
        random_number_generator: np.random.Generator,
    ) -> SampleClusterValues:
        compared = self.row_sample.drawn(
            rows=rows, random_number_generator=random_number_generator
        )
        maps = self.dependence.column_feature_maps(
            training_rows=training_rows,
            rows=compared,
            columns=columns,
            random_number_generator=random_number_generator,
        )
        clustering = KMeans(
            n_clusters=min(self.number_of_clusters, len(compared)),
            n_init=self.restarts,
            random_state=int(random_number_generator.integers(np.iinfo(np.int32).max)),
        ).fit(
            np.column_stack(maps.features(training_rows=training_rows, rows=compared))
        )
        labels = np.concatenate(
            [
                clustering.predict(
                    np.column_stack(
                        maps.features(
                            training_rows=training_rows,
                            rows=rows[start : start + self.rows_per_chunk],
                        )
                    )
                )
                for start in range(0, len(rows), self.rows_per_chunk)
            ]
        )
        return np.eye(self.number_of_clusters)[labels]


# %% mixed sum product networks


@dataclass(kw_only=True)
class MixedSumProductNetwork(SumProductNetworkLearning):
    """
    The structure learning of :cite:`molina2018mixed`: variables whose randomized
    dependence coefficient exceeds a threshold are in one factor of a product, rows are
    clustered by k-means on the coefficient's random features, too few rows are fully
    factorized, and continuous leaves are piecewise linear.
    """

    dependence_test: PairwiseDependenceTest = field(
        default_factory=RandomizedDependenceTest
    )
    """
    The test of which pairs of variables the rows below a product show dependent.
    """

    clustering: RowClustering = field(default_factory=RandomFeatureKMeans)
    """
    The clustering of the rows below a sum.
    """

    continuous_leaf_fitting: ContinuousLeafFitting = field(
        default_factory=PiecewiseLinearLeafFitting
    )
    """
    The piecewise linear densities of continuous variables, each positive over the range
    of its variable in the training rows.
    """

    minimum_rows: int = 200
    """
    The fewest rows whose variables are split by dependence rather than fully
    factorized, :math:`\\eta` of :cite:`molina2018mixed`.
    """

    discrete_leaf_fitting: DiscreteLeafFitting = field(
        default_factory=lambda: DiscreteLeafFitting(pseudocount=1.0)
    )
    """
    The histograms of symbolic and integer variables, smoothed as the continuous ones.
    """
