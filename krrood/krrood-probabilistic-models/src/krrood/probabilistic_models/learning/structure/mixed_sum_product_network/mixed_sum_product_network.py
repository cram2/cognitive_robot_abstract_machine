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

from krrood.probabilistic_models.learning.structure.discrete_leaf_fitting import (
    DiscreteLeafFitting,
)
from krrood.probabilistic_models.learning.structure.learn_sum_product_network.learn_sum_product_network import (
    RowsAndVariablesToLearn,
    SumProductNetworkLearning,
)
from krrood.probabilistic_models.learning.structure.piecewise_linear_leaf_fitting import (
    PiecewiseLinearLeafFitting,
)
from krrood.probabilistic_models.learning.structure.randomized_dependence_coefficient import (
    RandomFeatureMap,
    RandomizedDependenceCoefficient,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    Unit,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    HostSampleArray,
    HostSampleValues,
    SampleClusterValues,
    SampleFeatureValues,
    SampleRows,
    VariableIndices,
    VariableValues,
)

# %% mixed sum product networks


@dataclass(kw_only=True)
class MixedSumProductNetwork(SumProductNetworkLearning):
    """
    The structure learning of :cite:`molina2018mixed`: variables whose randomized
    dependence coefficient exceeds a threshold are in one factor of a product, rows are
    clustered by k-means on the coefficient's random features, too few rows are fully
    factorized, and continuous leaves are piecewise linear.
    """

    dependence: RandomizedDependenceCoefficient = field(
        default_factory=RandomizedDependenceCoefficient
    )
    """
    The measure of dependence between the variables, whose features the rows are
    clustered on.
    """

    dependence_threshold: float = 0.3
    """
    The coefficient above which two variables count as dependent, :math:`\\alpha` of
    :cite:`molina2018mixed`.
    """

    minimum_rows: int = 200
    """
    The fewest rows whose variables are split by dependence rather than fully
    factorized, :math:`\\eta` of :cite:`molina2018mixed`.
    """

    number_of_clusters: int = 2
    """
    The number of clusters of the rows below a sum.
    """

    clustering_restarts: int = 10
    """
    The number of k-means runs from different centroids, of which the one with the
    smallest inertia is kept.
    """

    most_rows_compared: int | None = 10000
    """
    The most rows the coefficient and k-means are computed on, drawn without replacement
    from more; the other rows join their nearest cluster.

    Every row is compared if ``None``.
    """

    rows_per_chunk: int = 100000
    """
    The most rows whose features are computed at once to assign them to clusters.
    """

    discrete_leaf_fitting: DiscreteLeafFitting = field(
        default_factory=lambda: DiscreteLeafFitting(pseudocount=1.0)
    )
    """
    The histograms of symbolic and integer variables, smoothed as the continuous ones.
    """

    continuous_leaf_fitting: PiecewiseLinearLeafFitting = field(
        default_factory=PiecewiseLinearLeafFitting
    )
    """
    The piecewise linear densities of continuous variables, each positive over the range
    of its variable in the training rows.
    """

    smallest_values: VariableValues = field(init=False, repr=False, compare=False)
    """
    The smallest value of every variable in the training rows.
    """

    largest_values: VariableValues = field(init=False, repr=False, compare=False)
    """
    The largest value of every variable in the training rows.
    """

    def start_learning(self, *, data: HostSampleArray) -> None:
        """
        Like :meth:`SumProductNetworkLearning.start_learning`, finding the range of
        every variable.
        """
        super().start_learning(data=data)
        self.smallest_values = data.min(axis=0)
        self.largest_values = data.max(axis=0)

    def expand(
        self, *, subcircuit_to_learn: RowsAndVariablesToLearn
    ) -> list[RowsAndVariablesToLearn]:
        """
        Like :meth:`SumProductNetworkLearning.expand`, factorizing the variables fully
        if fewer than :attr:`minimum_rows` rows remain.
        """
        columns = subcircuit_to_learn.columns
        if len(columns) > 1 and len(subcircuit_to_learn.rows) < self.minimum_rows:
            return self.factors(
                subcircuit_to_learn=subcircuit_to_learn,
                groups=[columns[[index]] for index in range(len(columns))],
            )
        return super().expand(subcircuit_to_learn=subcircuit_to_learn)

    def compared_rows(self, *, rows: SampleRows) -> SampleRows:
        """
        :param rows: The indices of the rows.
        :return: At most :attr:`most_rows_compared` of them, drawn without replacement.
        """
        if self.most_rows_compared is None or len(rows) <= self.most_rows_compared:
            return rows
        return np.sort(
            self.clustering_random_number_generator.choice(
                rows, size=self.most_rows_compared, replace=False
            )
        )

    def feature_maps(
        self, *, rows: SampleRows, columns: VariableIndices
    ) -> list[RandomFeatureMap]:
        """
        :param rows: The indices of the rows the copulas are taken from.
        :param columns: The indices of the variables.
        :return: The random features of every variable.
        """
        return self.dependence.feature_maps(
            data=self.data[np.ix_(rows, columns)],
            variables=[self.variables[int(column)] for column in columns],
            random_number_generator=self.clustering_random_number_generator,
        )

    def features(
        self,
        *,
        maps: list[RandomFeatureMap],
        rows: SampleRows,
        columns: VariableIndices,
    ) -> list[SampleFeatureValues]:
        """
        :param maps: The random features of every variable.
        :param rows: The indices of the rows.
        :param columns: The indices of the variables.
        :return: The features of every variable of the rows.
        """
        return [
            feature_map.features(values=self.data[rows, column])
            for feature_map, column in zip(maps, columns)
        ]

    def variable_groups(
        self,
        *,
        rows: SampleRows,
        columns: VariableIndices,
        weights: HostSampleValues,
    ) -> list[VariableIndices]:
        compared = self.compared_rows(rows=rows)
        maps = self.feature_maps(rows=compared, columns=columns)
        coefficients = self.dependence.coefficients(
            features=self.features(maps=maps, rows=compared, columns=columns)
        )
        return self.connected_groups(
            dependent=coefficients > self.dependence_threshold, columns=columns
        )

    def cluster_memberships(
        self,
        *,
        rows: SampleRows,
        columns: VariableIndices,
        weights: HostSampleValues,
    ) -> SampleClusterValues:
        compared = self.compared_rows(rows=rows)
        maps = self.feature_maps(rows=compared, columns=columns)
        clustering = KMeans(
            n_clusters=min(self.number_of_clusters, len(compared)),
            n_init=self.clustering_restarts,
            random_state=int(
                self.clustering_random_number_generator.integers(np.iinfo(np.int32).max)
            ),
        ).fit(np.column_stack(self.features(maps=maps, rows=compared, columns=columns)))
        labels = np.concatenate(
            [
                clustering.predict(
                    np.column_stack(
                        self.features(
                            maps=maps,
                            rows=rows[start : start + self.rows_per_chunk],
                            columns=columns,
                        )
                    )
                )
                for start in range(0, len(rows), self.rows_per_chunk)
            ]
        )
        return np.eye(self.number_of_clusters)[labels]

    def continuous_leaf(
        self,
        *,
        values: HostSampleValues,
        column: int,
        weights: HostSampleValues,
    ) -> Unit:
        """
        The piecewise linear leaf of the :attr:`continuous_leaf_fitting`.
        """
        return self.continuous_leaf_fitting.leaf(
            circuit=self.circuit,
            variable=self.variables[column],
            values=values,
            weights=weights,
            lower=float(self.smallest_values[column]),
            upper=float(self.largest_values[column]),
        )
