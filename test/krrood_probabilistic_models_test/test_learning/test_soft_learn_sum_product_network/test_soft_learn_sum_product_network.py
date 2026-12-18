"""
Tests of the structure learning of sum product networks by soft clustering, SoftLearn,
and the soft clusterings of rows it shares the weights of rows by.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

import numpy as np
import pytest
from krrood.random_events.variable import Continuous
from scipy.special import logsumexp
from scipy.stats import chi2_contingency
from sortedcontainers import SortedSet

from krrood.probabilistic_models.learning.structure.learn_sum_product_network.learn_sum_product_network import (
    NaiveBayesMixture,
    RowsAndVariablesToLearn,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
)
from krrood.probabilistic_models.learning.structure.soft_learn_sum_product_network.exceptions import (
    NoClustersError,
)
from krrood.probabilistic_models.learning.structure.soft_learn_sum_product_network.soft_learn_sum_product_network import (
    SoftLearnSumProductNetwork,
    SoftRowClustering,
    WeightedExpectationMaximization,
    WeightedKMeans,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    HostSampleValues,
    SampleClusterValues,
    SampleLevels,
    SampleValues,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence
from ..test_hidden_chow_liu_tree.dependent_bits import DependentBits


@pytest.fixture
def bits() -> DependentBits:
    """
    Six binary variables in three pairs that copy each other, drawn from a mixture.
    """
    return DependentBits()


@pytest.fixture
def independent_pairs() -> DependentBits:
    """
    Six binary variables in three pairs that copy each other, every pair independent of
    the others.
    """
    return DependentBits(component_probabilities=(0.5,))


@pytest.fixture
def two_groups() -> SampleLevels:
    """
    Rows of ten binary levels from two groups that disagree on most of them, the first
    half from the first group.
    """
    generator = np.random.default_rng(0)
    group = np.repeat([0, 1], 200)
    return (
        generator.random((400, 10)) < np.array([0.05, 0.95])[group][:, None]
    ).astype(np.int64)


@dataclass(kw_only=True)
class FixedShares(SoftRowClustering):
    """
    A soft clustering that gives every row the shares it is configured with.
    """

    shares: SampleClusterValues
    """
    The share of every row in every cluster.
    """

    def memberships(
        self,
        *,
        levels: SampleLevels,
        weights: HostSampleValues,
        random_number_generator: np.random.Generator,
    ) -> SampleClusterValues:
        return self.shares


# %% soft clustering of rows


@pytest.mark.parametrize(
    "clustering", [WeightedExpectationMaximization(), WeightedKMeans()]
)
def test_soft_clustering_shares_every_row_wholly(two_groups, clustering):
    """
    The shares of every row in the clusters sum to one.
    """
    shares = clustering.memberships(
        levels=two_groups,
        weights=np.ones(len(two_groups)),
        random_number_generator=np.random.default_rng(0),
    )

    assert shares.shape == (len(two_groups), clustering.number_of_clusters)
    np.testing.assert_allclose(shares.sum(axis=1), 1.0)


@pytest.mark.parametrize(
    "clustering", [WeightedExpectationMaximization(), WeightedKMeans()]
)
def test_soft_clustering_gives_most_of_every_row_to_the_cluster_of_its_group(
    two_groups, clustering
):
    """
    Rows of two distant groups have most of their weight in one cluster per group.
    """
    shares = clustering.memberships(
        levels=two_groups,
        weights=np.ones(len(two_groups)),
        random_number_generator=np.random.default_rng(0),
    )

    first_group_cluster = shares[:200].mean(axis=0).argmax()
    assert (shares[:200, first_group_cluster] > 0.5).all()
    assert (shares[200:, 1 - first_group_cluster] > 0.5).all()


def test_weighted_expectation_maximization_counts_a_row_of_weight_two_twice(
    two_groups,
):
    """
    A row of weight two pulls the clusters as two copies of it do.
    """
    clustering = WeightedExpectationMaximization()
    weights = np.ones(len(two_groups))
    weights[0] = 2.0
    shares = clustering.memberships(
        levels=two_groups,
        weights=weights,
        random_number_generator=np.random.default_rng(0),
    )
    duplicated_shares = clustering.memberships(
        levels=np.vstack([two_groups[:1], two_groups]),
        weights=np.ones(len(two_groups) + 1),
        random_number_generator=np.random.default_rng(0),
    )

    first_group_cluster = shares[:200].mean(axis=0).argmax()
    duplicated_first_group_cluster = duplicated_shares[1:201].mean(axis=0).argmax()
    np.testing.assert_allclose(
        shares[:, first_group_cluster],
        duplicated_shares[1:, duplicated_first_group_cluster],
        atol=1e-3,
    )


def test_k_means_shares_are_the_softmax_of_the_relative_distances():
    """
    The share of a row in a cluster is the paper's softmax of the sharpness times one
    less the row's distance to the centroid relative to its summed distances.
    """
    clustering = WeightedKMeans(sharpness=3.0)
    levels = np.array([[0, 0], [1, 1]])
    indicators = NaiveBayesMixture.from_levels(
        levels=levels, pseudocount=0.0
    ).indicators
    centroids = np.array([[1.0, 0.0, 1.0, 0.0], [0.5, 0.5, 0.0, 1.0]])

    shares = clustering.shares_of_rows(
        indicators=indicators, number_of_columns=2, centroids=centroids
    )

    distances = np.linalg.norm(indicators.toarray()[:, None, :] - centroids, axis=2)
    logits = clustering.sharpness * (
        1 - distances / distances.sum(axis=1, keepdims=True)
    )
    np.testing.assert_allclose(
        shares, np.exp(logits - logsumexp(logits, axis=1, keepdims=True))
    )


def test_k_means_starts_from_centroids_of_distinct_rows():
    """
    Rows that mostly repeat one row still get a centroid each for the repeated row and
    the other, so the other row is not shared equally.
    """
    levels = np.vstack([np.zeros((99, 4), dtype=np.int64), np.ones((1, 4), np.int64)])

    shares = WeightedKMeans().memberships(
        levels=levels,
        weights=np.ones(len(levels)),
        random_number_generator=np.random.default_rng(0),
    )

    assert shares[-1].max() > 0.9
    assert shares[-1].argmax() != shares[0].argmax()


def test_soft_clustering_without_clusters_is_refused():
    """
    A clustering without clusters could share no row.
    """
    with pytest.raises(NoClustersError):
        WeightedExpectationMaximization(number_of_clusters=0)


# %% independence test


def test_pearson_statistic_of_unit_weights_is_that_of_the_contingency_table(bits):
    """
    With rows of weight one, the statistic of a pair of variables is Pearson's chi-
    square statistic of their contingency table.
    """
    learner = SoftLearnSumProductNetwork(variables=bits.variables)
    levels = bits.rows().astype(np.int64)

    statistics = learner.pairwise_dependence_statistics(
        levels=levels, weights=np.ones(len(levels))
    )

    table = np.zeros((2, 2))
    np.add.at(table, (levels[:, 0], levels[:, 1]), 1.0)
    expected, *_ = chi2_contingency(table, correction=False)
    assert statistics[0, 1] == pytest.approx(expected, rel=1e-5)
    assert statistics[1, 0] == pytest.approx(expected, rel=1e-5)
    np.testing.assert_array_equal(np.diag(statistics), 0.0)


def test_pearson_statistic_counts_a_row_of_weight_two_twice(bits):
    """
    A row of weight two adds to the weighted contingency tables as two copies of it.
    """
    learner = SoftLearnSumProductNetwork(variables=bits.variables)
    levels = bits.rows().astype(np.int64)
    weights = np.ones(len(levels))
    weights[:10] = 2.0

    weighted = learner.pairwise_dependence_statistics(levels=levels, weights=weights)
    duplicated = learner.pairwise_dependence_statistics(
        levels=np.vstack([levels[:10], levels]), weights=np.ones(len(levels) + 10)
    )

    np.testing.assert_allclose(weighted, duplicated, rtol=1e-5)


def test_pearson_statistic_of_fractional_weights_is_that_of_the_weighted_table(bits):
    """
    Rows of large fractional weights that are nearly independent give the small
    statistic of the contingency table of their weights.
    """
    learner = SoftLearnSumProductNetwork(variables=bits.variables)
    levels = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    weights = np.array([250000.3, 250040.7, 250040.1, 250000.9])

    statistics = learner.pairwise_dependence_statistics(levels=levels, weights=weights)

    expected, *_ = chi2_contingency(weights.reshape(2, 2), correction=False)
    assert statistics[0, 1] == pytest.approx(expected, rel=1e-2)


def test_independent_groups_are_the_pairs_that_copy_each_other(independent_pairs):
    """
    The chi-square test finds every pair dependent within and independent of the others.
    """
    learner = SoftLearnSumProductNetwork(variables=independent_pairs.variables)
    levels = BinnedMutualInformation().discretize_rows(
        variables=independent_pairs.variables, data=independent_pairs.rows()
    )

    groups = learner.independent_groups(
        levels=levels,
        rows=np.arange(len(levels)),
        columns=np.arange(independent_pairs.number_of_variables),
    )

    assert {frozenset(group.tolist()) for group in groups} == (
        independent_pairs.copied_pairs
    )


# %% leaves


def test_gaussian_scale_is_the_unbiased_weighted_standard_deviation():
    """
    The scale of a Gaussian leaf is the square root of the weighted sum of squared
    deviations times the sum of the weights over its square less the summed squared
    weights.
    """
    learner = SoftLearnSumProductNetwork(variables=SortedSet([Continuous(name="x")]))
    values = np.array([1.0, 2.0, 4.0, 7.0])
    weights = np.array([0.5, 1.0, 0.25, 2.0])
    location = float(np.average(values, weights=weights))

    scale = learner.gaussian_scale(values=values, weights=weights, location=location)

    total = weights.sum()
    assert scale == pytest.approx(
        np.sqrt(
            total
            / (total**2 - (weights**2).sum())
            * (weights * (values - location) ** 2).sum()
        )
    )


def test_gaussian_scale_of_unit_weights_is_the_sample_standard_deviation():
    """
    With rows of weight one the scale is the standard deviation with Bessel's
    correction.
    """
    learner = SoftLearnSumProductNetwork(variables=SortedSet([Continuous(name="x")]))
    values = np.array([1.0, 2.0, 4.0, 7.0])

    scale = learner.gaussian_scale(
        values=values, weights=np.ones(len(values)), location=float(values.mean())
    )

    assert scale == pytest.approx(values.std(ddof=1))


def test_gaussian_scale_of_a_single_row_is_zero():
    """
    A single row has no spread to estimate.
    """
    learner = SoftLearnSumProductNetwork(variables=SortedSet([Continuous(name="x")]))

    scale = learner.gaussian_scale(
        values=np.array([3.0]), weights=np.array([0.4]), location=3.0
    )

    assert scale == 0.0


# %% sums


def test_sum_shares_the_weight_of_every_row_among_its_children():
    """
    Each child of a sum holds the rows with a share in its cluster, weighted by their
    weight times that share, and its edge is weighted by its part of the summed weight;
    rows without a share in a cluster are left out of its child.
    """
    rows = np.repeat(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]), 50, axis=0)
    bits = DependentBits(number_of_variables=3)
    shares = np.zeros((len(rows), 2))
    shares[:, 0] = np.linspace(0.0, 1.0, len(rows))
    shares[:, 1] = 1.0 - shares[:, 0]
    learner = SoftLearnSumProductNetwork(
        variables=bits.variables, clustering=FixedShares(shares=shares)
    )
    learner.circuit = ProbabilisticCircuit()
    learner.data = rows
    learner.levels = rows.astype(np.int64)
    learner.clustering_random_number_generator = np.random.default_rng(0)
    weights = np.linspace(0.5, 1.5, len(rows))

    children = learner.expand(
        subcircuit_to_learn=RowsAndVariablesToLearn(
            rows=np.arange(len(rows)), columns=np.arange(3), weights=weights
        )
    )

    routed = shares * weights[:, None]
    assert [child.logarithmic_weight for child in children] == pytest.approx(
        list(np.log(routed.sum(axis=0) / routed.sum()))
    )
    for cluster, child in enumerate(children):
        kept = np.flatnonzero(routed[:, cluster] > 0)
        np.testing.assert_array_equal(child.rows, kept)
        np.testing.assert_allclose(child.weights, routed[kept, cluster])


# %% learning sum product networks by soft clustering


@pytest.mark.parametrize(
    "clustering", [WeightedExpectationMaximization(), WeightedKMeans()]
)
def test_learned_network_is_a_normalized_decomposable_circuit(bits, clustering):
    """
    A network learned by soft clustering is decomposable and sums to one over every
    assignment.
    """
    circuit = SoftLearnSumProductNetwork(
        variables=bits.variables, clustering=clustering
    ).build_circuit(data=bits.rows())

    total = np.exp(logsumexp(circuit.log_likelihood(events=bits.every_assignment())))
    assert circuit.is_decomposable()
    assert total == pytest.approx(1.0)


def test_learned_network_mixes_rows_of_a_mixture(bits):
    """
    Variables that depend on each other through a mixture are split by a sum.
    """
    circuit = SoftLearnSumProductNetwork(variables=bits.variables).build_circuit(
        data=bits.rows()
    )

    assert any(isinstance(layer, SumLayer) for layer in circuit.layers)


def test_learned_network_of_continuous_rows_has_finite_likelihoods():
    """
    Rows of a mixture of Gaussians give a circuit under which every row is possible.
    """
    generator = np.random.default_rng(0)
    component = generator.integers(0, 2, 300)
    rows = generator.normal(loc=component[:, None] * 4.0, size=(300, 3))
    variables = SortedSet(Continuous(name=f"x{index}") for index in range(3))

    circuit = SoftLearnSumProductNetwork(variables=variables).build_circuit(data=rows)

    assert np.isfinite(circuit.log_likelihood(events=rows)).all()


def test_same_seed_gives_the_same_circuit(bits):
    """
    The initial clusterings are drawn from the seed.
    """
    rows = bits.rows()

    def logarithmic_likelihoods() -> SampleValues:
        return (
            SoftLearnSumProductNetwork(
                variables=bits.variables,
                seed_sequence=ComparableSeedSequence(entropy=(3,)),
            )
            .build_circuit(data=rows)
            .log_likelihood(events=rows)
        )

    np.testing.assert_array_equal(logarithmic_likelihoods(), logarithmic_likelihoods())
