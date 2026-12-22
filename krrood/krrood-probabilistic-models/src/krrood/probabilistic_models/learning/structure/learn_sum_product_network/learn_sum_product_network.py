"""
Structure learning of sum product networks of :cite:`gens2013learning`: split the
variables into the groups the data shows independent below a product, else cluster the
rows below a sum, and recurse until single variables remain; the rows carry weights, so
that a cluster may hold a share of a row.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field
from functools import cached_property

import numpy as np
import numpy.typing as npt
from krrood.random_events.variable import Continuous, Integer, Symbolic, Variable
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components
from sortedcontainers import SortedSet

from krrood.probabilistic_models.adapters.circuit_representations import (
    CircuitRepresentations,
)
from krrood.probabilistic_models.seed_sequence import DependsOnSeedSequence
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    ClusterLevelValues,
    ComponentValues,
    HostSampleArray,
    HostSampleValues,
    SampleClusterValues,
    SampleLevels,
    SampleRows,
    VariableIndices,
    VariablePairMask,
)
from krrood.probabilistic_models.learning.structure.exceptions import (
    UnsupportedStructureVariableError,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
)
from krrood.probabilistic_models.learning.structure.learn_sum_product_network.exceptions import (
    NoRestartsError,
)
from krrood.probabilistic_models.learning.structure.discrete_leaf_fitting import (
    DiscreteLeafFitting,
)
from krrood.probabilistic_models.learning.structure.continuous_leaf_fitting import (
    ContinuousLeafFitting,
    MaximumLikelihoodGaussianLeafFitting,
)
from krrood.probabilistic_models.learning.structure.dependence_tests import (
    GTest,
    PairwiseDependenceTest,
)
from krrood.probabilistic_models.learning.structure.row_clustering import (
    LevelClustering,
    RowClustering,
)
from krrood.probabilistic_models.learning.structure.training_rows import (
    RowSample,
    TrainingRows,
)
from krrood.probabilistic_models.learning.structure.top_down import (
    SubcircuitToLearn,
    TopDownStructureLearning,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
    Unit,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)


# %% clustering of rows


@dataclass(kw_only=True)
class HardIncrementalExpectationMaximization(LevelClustering):
    """
    Clusters rows of discrete levels by hard incremental expectation maximization
    :cite:`neal1998view` over a naive Bayes mixture, with the prior
    :math:`P(S) \\propto e^{-\\lambda C K}` on the number of clusters :math:`C`, where
    :math:`K` is the number of free parameters a cluster has, :math:`|V|` for binary
    variables.

    Every visited row moves to its most probable cluster, possibly a new one.
    """

    cluster_penalty: float = 0.2
    """
    The penalty :math:`\\lambda` per cluster and free parameter of a cluster on the log
    posterior.
    """

    row_sample: RowSample = field(default_factory=RowSample)
    """
    The rows the restarts visit; the other rows join their most probable cluster.
    """

    pseudocount: float = 0.1
    """
    The count added to every level of every variable in every cluster.
    """

    restarts: int = 10
    """
    The number of clusterings started from no cluster, of which the one with the highest
    posterior is kept.
    """

    passes: int = 4
    """
    The number of times every restart visits the rows, each time in a new random order.
    """

    def __post_init__(self) -> None:
        """
        :raises NoRestartsError: If :attr:`restarts` is smaller than one.
        """
        if self.restarts < 1:
            raise NoRestartsError(restarts=self.restarts)

    def cluster(
        self,
        *,
        levels: npt.NDArray[np.int64],
        random_number_generator: np.random.Generator,
    ) -> npt.NDArray[np.int64]:
        """
        :param levels: The level of every value, counted from zero per column.
        :param random_number_generator: The source of the orders the rows are visited
            in.
        :return: The cluster of every row, numbered from zero without gaps.
        """
        mixture = NaiveBayesMixture.from_levels(
            levels=levels, pseudocount=self.pseudocount
        )
        visited = self.row_sample.drawn(
            rows=np.arange(len(levels)),
            random_number_generator=random_number_generator,
        )
        sample = mixture.restricted_to_rows(rows=visited)
        every_sampled_row = np.arange(sample.number_of_rows)
        best_labels, best_posterior = None, -np.inf
        for _ in range(self.restarts):
            labels = self.restart(
                mixture=sample, random_number_generator=random_number_generator
            )
            posterior = sample.logarithmic_likelihood(
                rows=every_sampled_row, labels=labels
            ) - (
                self.cluster_penalty
                * (labels.max() + 1)
                * sample.number_of_free_parameters
            )
            if posterior > best_posterior:
                best_labels, best_posterior = labels, posterior
        if len(visited) == len(levels):
            return best_labels
        return mixture.most_probable_clusters(rows=visited, labels=best_labels)

    def level_memberships(
        self,
        *,
        levels: SampleLevels,
        weights: HostSampleValues,
        random_number_generator: np.random.Generator,
    ) -> SampleClusterValues:
        """
        Every row belongs wholly to its cluster of :meth:`cluster`; the weights are not
        read.
        """
        labels = self.cluster(
            levels=levels, random_number_generator=random_number_generator
        )
        return np.eye(int(labels.max()) + 1)[labels]

    def restart(
        self,
        *,
        mixture: NaiveBayesMixture,
        random_number_generator: np.random.Generator,
    ) -> npt.NDArray[np.int64]:
        """
        :param mixture: The mixture over the rows to visit.
        :param random_number_generator: The source of the orders the rows are visited
            in.
        :return: The cluster of every row after :attr:`passes` passes, numbered from
            zero without gaps.
        """
        mixture.clear()
        new_cluster_score = (
            mixture.logarithmic_likelihood_in_new_cluster
            - self.cluster_penalty * mixture.number_of_free_parameters
        )
        for _ in range(self.passes):
            for row in random_number_generator.permutation(mixture.number_of_rows):
                mixture.remove(row=int(row))
                scores = mixture.logarithmic_joint_probabilities(row=int(row))
                if len(scores) and scores.max() >= new_cluster_score:
                    mixture.add(row=int(row), cluster=int(scores.argmax()))
                else:
                    mixture.add(row=int(row), cluster=len(scores))
        return mixture.labels.copy()


@dataclass(kw_only=True)
class LogarithmicProbabilityTables:
    """
    The logarithmic probabilities of a naive Bayes mixture fitted to clustered rows.
    """

    levels: ClusterLevelValues
    """
    The smoothed log-probability of every level in every cluster, one row per cluster.
    """

    clusters: ComponentValues
    """
    The log-probability of every cluster.
    """

    def logarithmic_joint_probabilities(
        self, *, indicators: csr_array | npt.NDArray[np.float64]
    ) -> SampleClusterValues:
        """
        :param indicators: Every row as the indicator of its levels, one column per level
            of every column.
        :return: The log-probability of every row and every cluster jointly.
        """
        return indicators @ self.levels.T + self.clusters


@dataclass(kw_only=True)
class NaiveBayesMixture:
    """
    The counts of a naive Bayes mixture whose clusters hold rows of discrete levels
    wholly, and the logarithms that score a row in each cluster.
    """

    flat_levels: npt.NDArray[np.int64]
    """
    The level of every value offset by the levels of the columns before it, so that
    every level of every column has one index.
    """

    number_of_levels: npt.NDArray[np.int64]
    """
    The number of levels of every column.
    """

    pseudocount: float
    """
    The count added to every level of every column in every cluster.
    """

    number_of_clusters: int = field(init=False, default=0)
    """
    The number of clusters; the leading rows of the tables below belong to them.
    """

    counts: npt.NDArray[np.float64] = field(init=False)
    """
    The number of rows of every cluster with every level, one row per cluster.
    """

    logarithmic_smoothed_counts: npt.NDArray[np.float64] = field(init=False)
    """
    The logarithm of :attr:`counts` plus :attr:`pseudocount`.
    """

    sizes: npt.NDArray[np.float64] = field(init=False)
    """
    The number of rows of every cluster.
    """

    logarithmic_normalizers: npt.NDArray[np.float64] = field(init=False)
    """
    The logarithm of the smoothed number of rows of every cluster, summed over the
    columns.
    """

    labels: npt.NDArray[np.int64] = field(init=False)
    """
    The cluster of every row, ``-1`` for a row in none; the clusters stay numbered from
    zero without gaps.
    """

    def __post_init__(self) -> None:
        """
        Starts without clusters.
        """
        self.clear()

    @classmethod
    def from_levels(
        cls, *, levels: npt.NDArray[np.int64], pseudocount: float
    ) -> NaiveBayesMixture:
        """
        :param levels: The level of every value, counted from zero per column.
        :param pseudocount: The count added to every level.
        :return: The mixture over the rows, without clusters, counting only the
            levels the rows hold.
        """
        observed_levels = np.column_stack(
            [np.unique(column, return_inverse=True)[1] for column in levels.T]
        )
        number_of_levels = observed_levels.max(axis=0) + 1
        offsets = np.concatenate([[0], np.cumsum(number_of_levels)[:-1]])
        return cls(
            flat_levels=observed_levels + offsets,
            number_of_levels=number_of_levels,
            pseudocount=pseudocount,
        )

    def restricted_to_rows(self, *, rows: npt.NDArray[np.int64]) -> NaiveBayesMixture:
        """
        :param rows: The indices of some rows.
        :return: The mixture over only those rows, without clusters, with the levels of
            every column counted as in this mixture.
        """
        return NaiveBayesMixture(
            flat_levels=self.flat_levels[rows],
            number_of_levels=self.number_of_levels,
            pseudocount=self.pseudocount,
        )

    @property
    def number_of_rows(self) -> int:
        """
        The number of rows.
        """
        return len(self.flat_levels)

    @cached_property
    def indicators(self) -> csr_array:
        """
        Every row as the indicator of its levels, one column per level of every column.
        """
        number_of_rows, number_of_columns = self.flat_levels.shape
        return csr_array(
            (
                np.ones(self.flat_levels.size),
                self.flat_levels.ravel(),
                np.arange(0, number_of_rows * number_of_columns + 1, number_of_columns),
            ),
            shape=(number_of_rows, int(self.number_of_levels.sum())),
        )

    @property
    def number_of_free_parameters(self) -> int:
        """
        The number of probabilities of levels a cluster has that its normalization does
        not fix, one per binary column.
        """
        return int((self.number_of_levels - 1).sum())

    @property
    def logarithmic_likelihood_in_new_cluster(self) -> float:
        """
        The log-likelihood of any row in a new cluster of that row alone, whose every
        level is smoothed by :attr:`pseudocount`.
        """
        return float(
            (
                np.log1p(self.pseudocount)
                - np.log1p(self.pseudocount * self.number_of_levels)
            ).sum()
        )

    def clear(self) -> None:
        """
        Removes every cluster.
        """
        self.number_of_clusters = 0
        self.counts = np.zeros((1, int(self.number_of_levels.sum())))
        self.logarithmic_smoothed_counts = np.zeros_like(self.counts)
        self.sizes = np.zeros(1)
        self.logarithmic_normalizers = np.zeros(1)
        self.labels = np.full(self.number_of_rows, -1)

    def add(self, *, row: int, cluster: int) -> None:
        """
        :param row: The index of a row in no cluster.
        :param cluster: The cluster the row joins, a new one if it is the number of
            clusters.
        """
        if cluster == self.number_of_clusters:
            self.open_cluster()
        self.change_counts(row=row, cluster=cluster, change=1.0)
        self.labels[row] = cluster

    def open_cluster(self) -> None:
        """
        Adds a cluster without rows.
        """
        if self.number_of_clusters == len(self.sizes):
            self.counts = np.vstack([self.counts, np.zeros_like(self.counts)])
            self.logarithmic_smoothed_counts = np.vstack(
                [
                    self.logarithmic_smoothed_counts,
                    np.zeros_like(self.logarithmic_smoothed_counts),
                ]
            )
            self.sizes = np.concatenate([self.sizes, np.zeros_like(self.sizes)])
            self.logarithmic_normalizers = np.concatenate(
                [
                    self.logarithmic_normalizers,
                    np.zeros_like(self.logarithmic_normalizers),
                ]
            )
        cluster = self.number_of_clusters
        self.counts[cluster] = 0.0
        self.logarithmic_smoothed_counts[cluster] = np.log(self.pseudocount)
        self.sizes[cluster] = 0.0
        self.logarithmic_normalizers[cluster] = np.log(
            self.pseudocount * self.number_of_levels
        ).sum()
        self.number_of_clusters += 1

    def remove(self, *, row: int) -> None:
        """
        Takes a row out of its cluster; a cluster left empty is replaced by the last.

        :param row: The index of a row.
        """
        cluster = int(self.labels[row])
        if cluster < 0:
            return
        self.change_counts(row=row, cluster=cluster, change=-1.0)
        self.labels[row] = -1
        if self.sizes[cluster] > 0:
            return
        last = self.number_of_clusters - 1
        for table in (
            self.counts,
            self.logarithmic_smoothed_counts,
            self.sizes,
            self.logarithmic_normalizers,
        ):
            table[cluster] = table[last]
        self.labels[self.labels == last] = cluster
        self.number_of_clusters = last

    def change_counts(self, *, row: int, cluster: int, change: float) -> None:
        """
        :param row: The index of a row.
        :param cluster: The cluster whose counts change.
        :param change: The count the row's levels and the cluster's size change by.
        """
        levels = self.flat_levels[row]
        self.counts[cluster, levels] += change
        self.logarithmic_smoothed_counts[cluster, levels] = np.log(
            self.counts[cluster, levels] + self.pseudocount
        )
        self.sizes[cluster] += change
        self.logarithmic_normalizers[cluster] = np.log(
            self.sizes[cluster] + self.pseudocount * self.number_of_levels
        ).sum()

    def logarithmic_joint_probabilities(self, *, row: int) -> npt.NDArray[np.float64]:
        """
        :param row: The index of a row in no cluster.
        :return: The log-probability of every cluster and the row in it, up to a
            constant shared by every cluster.
        """
        clusters = self.number_of_clusters
        return (
            np.log(self.sizes[:clusters])
            + self.logarithmic_smoothed_counts[:clusters, self.flat_levels[row]].sum(
                axis=1
            )
            - self.logarithmic_normalizers[:clusters]
        )

    def logarithmic_probability_tables(
        self, *, rows: npt.NDArray[np.int64], labels: npt.NDArray[np.int64]
    ) -> LogarithmicProbabilityTables:
        """
        :param rows: The indices of some rows.
        :param labels: The cluster of each of those rows, numbered from zero without
            gaps.
        :return: The tables of the mixture fitted to the rows.
        """
        number_of_clusters = int(labels.max()) + 1
        counts = np.zeros((number_of_clusters, int(self.number_of_levels.sum())))
        np.add.at(counts, (labels[:, None], self.flat_levels[rows]), 1.0)
        return self.smoothed_logarithmic_probability_tables(
            counts=counts,
            sizes=np.bincount(labels, minlength=number_of_clusters).astype(float),
        )

    def weighted_level_counts(
        self, *, routed_weights: SampleClusterValues
    ) -> ClusterLevelValues:
        """
        :param routed_weights: The weight of every row in every cluster.
        :return: The summed weight of the rows with every level in every cluster, one
            row per cluster.
        """
        return (self.indicators.T @ routed_weights).T

    def weighted_logarithmic_probability_tables(
        self, *, routed_weights: SampleClusterValues
    ) -> LogarithmicProbabilityTables:
        """
        :param routed_weights: The weight of every row in every cluster.
        :return: The tables of the mixture fitted to the rows, every row counting in
            every cluster with its weight there.
        """
        return self.smoothed_logarithmic_probability_tables(
            counts=self.weighted_level_counts(routed_weights=routed_weights),
            sizes=routed_weights.sum(axis=0),
        )

    def smoothed_logarithmic_probability_tables(
        self, *, counts: ClusterLevelValues, sizes: ComponentValues
    ) -> LogarithmicProbabilityTables:
        """
        :param counts: How much of the rows of every cluster has every level, one row per
            cluster.
        :param sizes: How much of the rows every cluster holds.
        :return: The tables whose every level and cluster is as probable as its count,
            the counts of the levels smoothed by :attr:`pseudocount`; a cluster that
            holds nothing has probability zero.
        """
        normalizers = sizes[:, None] + self.pseudocount * np.repeat(
            self.number_of_levels, self.number_of_levels
        )
        with np.errstate(divide="ignore"):
            return LogarithmicProbabilityTables(
                levels=np.log(counts + self.pseudocount) - np.log(normalizers),
                clusters=np.log(sizes / sizes.sum()),
            )

    def logarithmic_likelihood(
        self, *, rows: npt.NDArray[np.int64], labels: npt.NDArray[np.int64]
    ) -> float:
        """
        :param rows: The indices of some rows.
        :param labels: The cluster of each of those rows, numbered from zero without
            gaps.
        :return: The log-likelihood of the rows in the mixture fitted to them.
        """
        tables = self.logarithmic_probability_tables(rows=rows, labels=labels)
        return float(
            tables.clusters[labels].sum()
            + tables.levels[labels[:, None], self.flat_levels[rows]].sum()
        )

    def most_probable_clusters(
        self,
        *,
        rows: npt.NDArray[np.int64],
        labels: npt.NDArray[np.int64],
        most_scores_at_once: int = 2**24,
    ) -> npt.NDArray[np.int64]:
        """
        :param rows: The indices of some rows.
        :param labels: The cluster of each of those rows, numbered from zero without
            gaps.
        :param most_scores_at_once: The most numbers a chunk of rows is scored with at
            once, which bounds the memory of the scoring.
        :return: The most probable cluster of every row in the mixture fitted to those
            rows, numbered from zero without gaps.
        """
        tables = self.logarithmic_probability_tables(rows=rows, labels=labels)
        number_of_levels = tables.levels.shape[1]
        rows_per_chunk = max(
            1, most_scores_at_once // max(len(tables.clusters), number_of_levels)
        )
        result = np.empty(self.number_of_rows, dtype=np.int64)
        for start in range(0, self.number_of_rows, rows_per_chunk):
            chunk = self.flat_levels[start : start + rows_per_chunk]
            # every row as the indicator of its levels, so one product scores all clusters
            indicators = np.zeros((len(chunk), number_of_levels))
            indicators[np.arange(len(chunk))[:, None], chunk] = 1.0
            result[start : start + len(chunk)] = tables.logarithmic_joint_probabilities(
                indicators=indicators
            ).argmax(axis=1)
        return np.unique(result, return_inverse=True)[1]


# %% learning sum product networks from weighted rows


@dataclass(kw_only=True)
class RowsAndVariablesToLearn(SubcircuitToLearn):
    """
    Weighted rows and variables that a subcircuit still has to be learned for.
    """

    rows: SampleRows
    """
    The indices of the rows.
    """

    columns: VariableIndices
    """
    The indices of the variables.
    """

    weights: HostSampleValues
    """
    The positive weight of each of the rows, how much of the row the subcircuit is
    learned from.
    """


@dataclass(kw_only=True)
class SumProductNetworkLearning(
    TopDownStructureLearning[RowsAndVariablesToLearn], DependsOnSeedSequence
):
    """
    Learns a tree-shaped circuit top down from rows weighing one each: a single variable
    becomes a leaf fitted to the weighted rows, the groups of variables the
    :attr:`dependence_test` finds independent the factors of a product, and otherwise
    the clusters of the :attr:`clustering` the children of a sum, each weighted by its
    share of the weight.
    """

    variables: SortedSet
    """
    The variables, one per column of the data.
    """

    dependence_test: PairwiseDependenceTest
    """
    The test of which pairs of variables the rows below a product show dependent.
    """

    clustering: RowClustering
    """
    The clustering of the rows below a sum.
    """

    continuous_leaf_fitting: ContinuousLeafFitting
    """
    The fitting of the leaves of continuous variables.
    """

    discrete_leaf_fitting: DiscreteLeafFitting = field(
        default_factory=lambda: DiscreteLeafFitting(pseudocount=0.1)
    )
    """
    The fitting of symbolic and integer leaves; the candidate values of an integer leaf
    are the values the training rows hold.
    """

    minimum_rows: int = 0
    """
    The fewest rows whose variables are split by dependence rather than fully
    factorized.
    """

    discretization: BinnedMutualInformation = field(
        default_factory=BinnedMutualInformation
    )
    """
    The discretization of the training rows into the levels that tests and clusterings
    on discretized rows count in.
    """

    circuit: ProbabilisticCircuit = field(init=False, repr=False, compare=False)
    """
    The circuit being learned.
    """

    training_rows: TrainingRows = field(init=False, repr=False, compare=False)
    """
    The rows the circuit is learned from.
    """

    random_number_generator: np.random.Generator = field(
        init=False, repr=False, compare=False
    )
    """
    The source of the randomness of the tests and the clustering, started anew from the
    seed sequence by every :meth:`build_circuit`.
    """

    def build_circuit(self, *, data: HostSampleArray) -> LayeredProbabilisticCircuit:
        """
        :param data: The rows, encoded as the circuits read them.
        :return: The learned circuit with numpy parameters.
        """
        self.start_learning(data=data)
        self.learn_structure(
            root=RowsAndVariablesToLearn(
                rows=np.arange(len(data)),
                columns=np.arange(len(self.variables)),
                weights=np.ones(len(data)),
            )
        )
        return CircuitRepresentations().convert(
            circuit=self.circuit, representation=LayeredProbabilisticCircuit
        )

    def start_learning(self, *, data: HostSampleArray) -> None:
        """
        Starts a new circuit learned from the rows.

        :param data: The rows, encoded as the circuits read them.
        """
        self.circuit = ProbabilisticCircuit()
        self.training_rows = TrainingRows(
            data=data,
            variables=self.variables,
            mutual_information=self.discretization,
        )
        self.random_number_generator = self.seed_sequence.random_number_generator()

    def expand(
        self, *, subcircuit_to_learn: RowsAndVariablesToLearn
    ) -> list[RowsAndVariablesToLearn]:
        rows, columns, weights = (
            subcircuit_to_learn.rows,
            subcircuit_to_learn.columns,
            subcircuit_to_learn.weights,
        )
        if len(columns) == 1:
            subcircuit_to_learn.attach(
                unit=self.leaf_unit(
                    values=self.training_rows.data[rows, columns[0]],
                    column=int(columns[0]),
                    weights=weights,
                )
            )
            return []
        if len(rows) < self.minimum_rows:
            return self.factors(
                subcircuit_to_learn=subcircuit_to_learn,
                groups=[columns[[index]] for index in range(len(columns))],
            )
        groups = self.connected_groups(
            dependent=self.dependence_test.dependent_pairs(
                training_rows=self.training_rows,
                rows=rows,
                columns=columns,
                weights=weights,
                random_number_generator=self.random_number_generator,
            ),
            columns=columns,
        )
        if len(groups) > 1:
            return self.factors(subcircuit_to_learn=subcircuit_to_learn, groups=groups)
        routed_weights = (
            self.clustering.memberships(
                training_rows=self.training_rows,
                rows=rows,
                columns=columns,
                weights=weights,
                random_number_generator=self.random_number_generator,
            )
            * weights[:, None]
        )
        shares = routed_weights.sum(axis=0)
        clusters = np.flatnonzero(shares > 0)
        if len(clusters) < 2:
            return self.factors(
                subcircuit_to_learn=subcircuit_to_learn,
                groups=[columns[[index]] for index in range(len(columns))],
            )
        unit = subcircuit_to_learn.attach(
            unit=SumUnit(probabilistic_circuit=self.circuit)
        )
        children = []
        for cluster in clusters:
            kept = routed_weights[:, cluster] > 0
            children.append(
                RowsAndVariablesToLearn(
                    rows=rows[kept],
                    columns=columns,
                    weights=routed_weights[kept, cluster],
                    parent=unit,
                    logarithmic_weight=float(np.log(shares[cluster] / shares.sum())),
                )
            )
        return children

    def factors(
        self,
        *,
        subcircuit_to_learn: RowsAndVariablesToLearn,
        groups: list[VariableIndices],
    ) -> list[RowsAndVariablesToLearn]:
        """
        :param subcircuit_to_learn: The weighted rows and variables.
        :param groups: The groups the variables are split into.
        :return: The weighted rows and the variables of every group, below a new
            product.
        """
        unit = subcircuit_to_learn.attach(
            unit=ProductUnit(probabilistic_circuit=self.circuit)
        )
        return [
            RowsAndVariablesToLearn(
                rows=subcircuit_to_learn.rows,
                columns=group,
                weights=subcircuit_to_learn.weights,
                parent=unit,
            )
            for group in groups
        ]

    @staticmethod
    def connected_groups(
        *, dependent: VariablePairMask, columns: VariableIndices
    ) -> list[VariableIndices]:
        """
        :param dependent: Whether every pair of the variables counts as dependent.
        :param columns: The indices of the variables.
        :return: The connected components of the graph that joins every dependent pair
            of variables.
        """
        number_of_components, labels = connected_components(
            csr_array(dependent & ~np.eye(len(columns), dtype=bool)), directed=False
        )
        return [columns[labels == label] for label in range(number_of_components)]

    def leaf_unit(
        self,
        *,
        values: HostSampleValues,
        column: int,
        weights: HostSampleValues,
    ) -> Unit:
        """
        :param values: The values of the variable.
        :param column: The index of the variable.
        :param weights: The weight of every value.
        :return: The leaf of the smoothed weighted frequencies of a symbolic or integer
            variable's values, or the subcircuit the :attr:`continuous_leaf_fitting`
            fits to a continuous variable's values.
        :raises UnsupportedStructureVariableError: If the variable is neither symbolic,
            integer nor continuous.
        """
        variable: Variable = self.variables[column]
        if isinstance(variable, Symbolic):
            return self.discrete_leaf_fitting.symbolic_leaf(
                circuit=self.circuit,
                variable=variable,
                indices=np.asarray(values).astype(np.int64),
                weights=weights,
            )
        if isinstance(variable, Integer):
            return self.discrete_leaf_fitting.integer_leaf(
                circuit=self.circuit,
                variable=variable,
                values=values,
                candidates=self.training_rows.integer_candidates[column],
                weights=weights,
            )
        if isinstance(variable, Continuous):
            return self.continuous_leaf_fitting.leaf(
                circuit=self.circuit,
                training_rows=self.training_rows,
                column=column,
                values=values,
                weights=weights,
            )
        raise UnsupportedStructureVariableError(variable=variable)


# %% learning sum product networks by hard clustering


@dataclass(kw_only=True)
class LearnSumProductNetwork(SumProductNetworkLearning):
    """
    The structure learning of :cite:`gens2013learning`: every row of a cluster below a
    sum belongs to it wholly, independence is the G-test, and a Gaussian leaf has the
    maximum likelihood scale.
    """

    dependence_test: PairwiseDependenceTest = field(default_factory=GTest)
    """
    The test of which pairs of variables the rows below a product show dependent.
    """

    clustering: RowClustering = field(
        default_factory=HardIncrementalExpectationMaximization
    )
    """
    The clustering of the rows below a sum.
    """

    continuous_leaf_fitting: ContinuousLeafFitting = field(
        default_factory=MaximumLikelihoodGaussianLeafFitting
    )
    """
    The fitting of the leaves of continuous variables.
    """
