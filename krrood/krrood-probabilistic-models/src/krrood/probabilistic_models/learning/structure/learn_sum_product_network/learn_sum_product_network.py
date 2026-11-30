"""
LearnSPN structure learning of :cite:`gens2013learning`: split the variables into the
groups the data shows independent below a product, else cluster the rows below a sum,
and recurse until single variables remain.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
from krrood.random_events.variable import Continuous, Integer, Symbolic, Variable
from scipy.sparse import csr_array
from scipy.sparse.csgraph import connected_components
from scipy.stats import chi2
from sortedcontainers import SortedSet

from krrood.probabilistic_models.adapters.circuit_representations import (
    CircuitRepresentations,
)
from krrood.probabilistic_models.distributions.distributions import (
    IntegerDistribution,
    SymbolicDistribution,
)
from krrood.probabilistic_models.distributions.gaussian import GaussianDistribution
from krrood.probabilistic_models.learning.structure.exceptions import (
    UnsupportedStructureVariableError,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    InnerUnit,
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
    Unit,
    leaf,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.gaussian_layer import (
    GaussianLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.symbolic_encoding import (
    SymbolicEncoding,
)
from krrood.probabilistic_models.utils import MissingDict


# %% clustering of rows


@dataclass(kw_only=True)
class HardIncrementalExpectationMaximization:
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

    most_rows_clustered: int | None = None
    """
    The most rows the restarts visit, drawn without replacement from more; the other
    rows join their most probable cluster. Every row is visited if ``None``.
    """

    pseudocount: float = 0.1
    """
    The count added to every level of every variable in every cluster.
    """

    restarts: int = 10
    """
    The number of clusterings started from no cluster, of which the one with the
    highest posterior is kept.
    """

    passes: int = 4
    """
    The number of times every restart visits the rows, each time in a new random order.
    """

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
        visited = (
            np.arange(len(levels))
            if self.most_rows_clustered is None
            or len(levels) <= self.most_rows_clustered
            else np.sort(
                random_number_generator.choice(
                    len(levels), size=self.most_rows_clustered, replace=False
                )
            )
        )
        best_labels, best_posterior = None, -np.inf
        for _ in range(self.restarts):
            labels = self.restart(
                mixture=mixture,
                rows=visited,
                random_number_generator=random_number_generator,
            )[visited]
            posterior = mixture.logarithmic_likelihood(rows=visited, labels=labels) - (
                self.cluster_penalty
                * (labels.max() + 1)
                * mixture.number_of_free_parameters
            )
            if posterior > best_posterior:
                best_labels, best_posterior = labels, posterior
        if len(visited) == len(levels):
            return best_labels
        return mixture.most_probable_clusters(rows=visited, labels=best_labels)

    def restart(
        self,
        *,
        mixture: NaiveBayesMixture,
        rows: npt.NDArray[np.int64],
        random_number_generator: np.random.Generator,
    ) -> npt.NDArray[np.int64]:
        """
        :param mixture: The mixture over the rows, without clusters.
        :param rows: The indices of the rows to visit.
        :param random_number_generator: The source of the orders the rows are visited
            in.
        :return: The cluster of every row after :attr:`passes` passes, numbered from
            zero without gaps, ``-1`` for the rows not visited.
        """
        mixture.clear()
        new_cluster_score = (
            mixture.logarithmic_likelihood_in_new_cluster
            - self.cluster_penalty * mixture.number_of_free_parameters
        )
        for _ in range(self.passes):
            for row in random_number_generator.permutation(rows):
                mixture.remove(row=int(row))
                scores = mixture.logarithmic_joint_probabilities(row=int(row))
                if len(scores) and scores.max() >= new_cluster_score:
                    mixture.add(row=int(row), cluster=int(scores.argmax()))
                else:
                    mixture.add(row=int(row), cluster=len(scores))
        return mixture.labels.copy()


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
    The cluster of every row, ``-1`` for a row in none; the clusters stay numbered
    from zero without gaps.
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

    @property
    def number_of_rows(self) -> int:
        """
        The number of rows.
        """
        return len(self.flat_levels)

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
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """
        :param rows: The indices of some rows.
        :param labels: The cluster of each of those rows, numbered from zero without
            gaps.
        :return: The smoothed log-probability of every level in every cluster, and the
            log-probability of every cluster, in the mixture fitted to the rows.
        """
        number_of_clusters = int(labels.max()) + 1
        counts = np.zeros((number_of_clusters, int(self.number_of_levels.sum())))
        np.add.at(counts, (labels[:, None], self.flat_levels[rows]), 1.0)
        sizes = np.bincount(labels, minlength=number_of_clusters).astype(float)
        normalizers = sizes[:, None] + self.pseudocount * np.repeat(
            self.number_of_levels, self.number_of_levels
        )
        return np.log(counts + self.pseudocount) - np.log(normalizers), np.log(
            sizes / len(rows)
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
        level_tables, cluster_table = self.logarithmic_probability_tables(
            rows=rows, labels=labels
        )
        return float(
            cluster_table[labels].sum()
            + level_tables[labels[:, None], self.flat_levels[rows]].sum()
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
        :param most_scores_at_once: The most log-probabilities of a level in a cluster
            held at once, which bounds the memory of the scoring.
        :return: The most probable cluster of every row in the mixture fitted to those
            rows, numbered from zero without gaps.
        """
        level_tables, cluster_table = self.logarithmic_probability_tables(
            rows=rows, labels=labels
        )
        rows_per_chunk = max(
            1, most_scores_at_once // (len(cluster_table) * self.flat_levels.shape[1])
        )
        result = np.concatenate(
            [
                (
                    cluster_table
                    + level_tables[:, self.flat_levels[start : start + rows_per_chunk]]
                    .sum(axis=2)
                    .T
                ).argmax(axis=1)
                for start in range(0, self.number_of_rows, rows_per_chunk)
            ]
        )
        return np.unique(result, return_inverse=True)[1]


# %% LearnSPN


@dataclass(kw_only=True)
class SubcircuitToLearn:
    """
    Rows and variables still to be learned a subcircuit for, and where it attaches.
    """

    rows: npt.NDArray[np.int64]
    """
    The indices of the rows.
    """

    columns: npt.NDArray[np.int64]
    """
    The indices of the variables.
    """

    parent: InnerUnit | None = None
    """
    The unit the subcircuit is a child of, ``None`` for the root.
    """

    logarithmic_weight: float | None = None
    """
    The log-weight of the edge from a sum parent, ``None`` below a product.
    """


@dataclass(kw_only=True)
class LearnSumProductNetwork:
    """
    Learns the structure and parameters of a tree-shaped circuit top down.

    A single variable becomes a leaf, groups of variables the G-test finds independent
    become the factors of a product, and otherwise the clusters of the rows become the
    children of a sum weighted by their share of the rows.
    """

    variables: SortedSet
    """
    The variables, one per column of the data.
    """

    significance_level: float = 0.0015
    """
    The p-value of the G-test below which two variables count as dependent.
    """

    clustering: HardIncrementalExpectationMaximization = field(
        default_factory=HardIncrementalExpectationMaximization
    )
    """
    The clustering of the rows below a sum.
    """

    pseudocount: float = 0.1
    """
    The count added to every state of a symbolic leaf, and to every value of an
    integer leaf that the training rows hold.
    """

    mutual_information: BinnedMutualInformation = field(
        default_factory=BinnedMutualInformation
    )
    """
    The discretization of the rows that the G-test and the clustering count in, and
    the mutual information the G-test is computed from.
    """

    seed: int = 0
    """
    The seed of the orders the clustering visits the rows in.
    """

    def build_circuit(
        self, *, data: npt.NDArray[np.float64]
    ) -> LayeredProbabilisticCircuit:
        """
        :param data: The rows, encoded as the circuits read them.
        :return: The learned circuit with numpy parameters.
        """
        levels = self.mutual_information.discretize_rows(
            variables=self.variables, data=data
        )
        observed_integers = {
            column: np.unique(data[:, column])
            for column, variable in enumerate(self.variables)
            if isinstance(variable, Integer)
        }
        random_number_generator = np.random.default_rng(self.seed)
        circuit = ProbabilisticCircuit()
        pending = [
            SubcircuitToLearn(
                rows=np.arange(len(data)), columns=np.arange(len(self.variables))
            )
        ]
        while pending:
            pending.extend(
                self.expand(
                    subcircuit_to_learn=pending.pop(),
                    circuit=circuit,
                    data=data,
                    levels=levels,
                    observed_integers=observed_integers,
                    random_number_generator=random_number_generator,
                )
            )
        return CircuitRepresentations().convert(circuit, LayeredProbabilisticCircuit)

    def expand(
        self,
        *,
        subcircuit_to_learn: SubcircuitToLearn,
        circuit: ProbabilisticCircuit,
        data: npt.NDArray[np.float64],
        levels: npt.NDArray[np.int64],
        observed_integers: dict[int, npt.NDArray[np.float64]],
        random_number_generator: np.random.Generator,
    ) -> list[SubcircuitToLearn]:
        """
        Adds the unit of a subcircuit to learn to the circuit, below its parent.

        :param subcircuit_to_learn: The rows and variables of the unit.
        :param circuit: The circuit the unit is added to.
        :param data: All rows.
        :param levels: All rows, discretized.
        :param observed_integers: The values all rows hold, per integer column.
        :param random_number_generator: The source of the clustering's orders.
        :return: The subcircuits to learn of the unit's children.
        """
        rows, columns = subcircuit_to_learn.rows, subcircuit_to_learn.columns
        if len(columns) == 1:
            self.attach(
                unit=self.leaf_unit(
                    circuit=circuit,
                    values=data[rows, columns[0]],
                    column=int(columns[0]),
                    observed_integers=observed_integers,
                ),
                subcircuit_to_learn=subcircuit_to_learn,
            )
            return []
        groups = self.independent_groups(levels=levels, rows=rows, columns=columns)
        if len(groups) > 1:
            unit = self.attach(
                unit=ProductUnit(probabilistic_circuit=circuit),
                subcircuit_to_learn=subcircuit_to_learn,
            )
            return [
                SubcircuitToLearn(rows=rows, columns=group, parent=unit)
                for group in groups
            ]
        labels = self.clustering.cluster(
            levels=levels[np.ix_(rows, columns)],
            random_number_generator=random_number_generator,
        )
        if labels.max() == 0:
            unit = self.attach(
                unit=ProductUnit(probabilistic_circuit=circuit),
                subcircuit_to_learn=subcircuit_to_learn,
            )
            return [
                SubcircuitToLearn(rows=rows, columns=columns[[index]], parent=unit)
                for index in range(len(columns))
            ]
        unit = self.attach(
            unit=SumUnit(probabilistic_circuit=circuit),
            subcircuit_to_learn=subcircuit_to_learn,
        )
        return [
            SubcircuitToLearn(
                rows=rows[labels == label],
                columns=columns,
                parent=unit,
                logarithmic_weight=float(np.log(np.mean(labels == label))),
            )
            for label in range(int(labels.max()) + 1)
        ]

    @staticmethod
    def attach(*, unit: Unit, subcircuit_to_learn: SubcircuitToLearn) -> Unit:
        """
        :param unit: The unit learned.
        :param subcircuit_to_learn: Where the unit attaches.
        :return: The unit, added as a child of the parent of the subcircuit to learn.
        """
        if subcircuit_to_learn.parent is not None:
            subcircuit_to_learn.parent.add_subcircuit(
                unit, subcircuit_to_learn.logarithmic_weight
            )
        return unit

    def independent_groups(
        self,
        *,
        levels: npt.NDArray[np.int64],
        rows: npt.NDArray[np.int64],
        columns: npt.NDArray[np.int64],
    ) -> list[npt.NDArray[np.int64]]:
        """
        :param levels: All rows, discretized.
        :param rows: The indices of the rows.
        :param columns: The indices of the variables.
        :return: The connected components of the graph that joins every pair of
            variables the G-test of pairwise independence finds dependent.
        """
        subset = levels[np.ix_(rows, columns)]
        # the G statistic is twice the number of rows times the mutual information in nats
        statistic = (
            2 * len(rows) * self.mutual_information.estimate_from_levels(levels=subset)
        )
        observed_levels = np.array([len(np.unique(column)) for column in subset.T])
        freedom = np.outer(observed_levels - 1, observed_levels - 1)
        dependent = (freedom > 0) & (
            chi2.sf(statistic, np.maximum(freedom, 1)) < self.significance_level
        )
        np.fill_diagonal(dependent, False)
        number_of_components, labels = connected_components(
            csr_array(dependent), directed=False
        )
        return [columns[labels == label] for label in range(number_of_components)]

    def leaf_unit(
        self,
        *,
        circuit: ProbabilisticCircuit,
        values: npt.NDArray[np.float64],
        column: int,
        observed_integers: dict[int, npt.NDArray[np.float64]],
    ) -> Unit:
        """
        :param circuit: The circuit the unit is added to.
        :param values: The values of the variable.
        :param column: The index of the variable.
        :param observed_integers: The values all rows hold, per integer column.
        :return: The categorical leaf of the counts smoothed by :attr:`pseudocount`, or
            the maximum likelihood Gaussian leaf, of the values.
        :raises UnsupportedStructureVariableError: If the variable is neither symbolic,
            integer nor continuous.
        """
        variable: Variable = self.variables[column]
        if isinstance(variable, Symbolic):
            encoding = SymbolicEncoding(variable=variable)
            counts = (
                np.bincount(
                    encoding.indices_of_hashes(values).astype(int),
                    minlength=len(encoding.hashes),
                )
                + self.pseudocount
            )
            return leaf(
                SymbolicDistribution(
                    variable=variable,
                    probabilities=MissingDict(
                        float,
                        {
                            hash(element): float(probability)
                            for element, probability in zip(
                                encoding.elements, counts / counts.sum()
                            )
                        },
                    ),
                ),
                circuit,
            )
        if isinstance(variable, Integer):
            observed = observed_integers[column]
            counts = (
                np.bincount(np.searchsorted(observed, values), minlength=len(observed))
                + self.pseudocount
            )
            return leaf(
                IntegerDistribution(
                    variable=variable,
                    probabilities=MissingDict(
                        float,
                        {
                            int(value): float(probability)
                            for value, probability in zip(
                                observed, counts / counts.sum()
                            )
                        },
                    ),
                ),
                circuit,
            )
        if isinstance(variable, Continuous):
            return leaf(
                GaussianDistribution(
                    variable=variable,
                    location=float(values.mean()),
                    scale=max(float(values.std()), GaussianLayer.minimum_scale),
                ),
                circuit,
            )
        raise UnsupportedStructureVariableError(variable=variable)
