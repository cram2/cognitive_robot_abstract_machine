"""
Tests of the structure learning of sum product networks and the clustering of rows it
splits sums by.
"""

from __future__ import annotations

# %% imports
import numpy as np
from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence
import pytest
from krrood.random_events.variable import Continuous, Integer
from scipy.special import logsumexp
from sortedcontainers import SortedSet

from krrood.probabilistic_models.learning.structure.discrete_leaf_fitting import (
    DiscreteLeafFitting,
)
from krrood.probabilistic_models.learning.structure.learn_sum_product_network.exceptions import (
    NoRestartsError,
)
from krrood.probabilistic_models.learning.structure.learn_sum_product_network.learn_sum_product_network import (
    HardIncrementalExpectationMaximization,
    LearnSumProductNetwork,
    NaiveBayesMixture,
)
from krrood.probabilistic_models.learning.structure.mutual_information import (
    BinnedMutualInformation,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.sum_layer import (
    SumLayer,
)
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


# %% clustering of rows


def test_clustering_separates_two_distant_groups_of_rows():
    """
    Rows of two groups that disagree on most variables fall into one cluster per group.
    """
    generator = np.random.default_rng(0)
    group = np.repeat([0, 1], 200)
    levels = (
        generator.random((400, 10)) < np.array([0.05, 0.95])[group][:, None]
    ).astype(np.int64)

    labels = HardIncrementalExpectationMaximization(cluster_penalty=0.8).cluster(
        levels=levels, random_number_generator=np.random.default_rng(0)
    )

    assert len(np.unique(labels)) == 2
    assert len(np.unique(labels[group == 0])) == 1
    assert len(np.unique(labels[group == 1])) == 1


def test_a_new_cluster_gives_a_row_the_likelihood_of_the_row_alone():
    """
    A row in a new cluster is as likely as in a cluster fitted to it alone, every level
    smoothed by the pseudocount.
    """
    levels = np.array([[0, 2], [1, 0], [0, 1]])
    pseudocount = 0.1

    mixture = NaiveBayesMixture.from_levels(levels=levels, pseudocount=pseudocount)

    expected = np.log((1 + pseudocount) / (1 + 2 * pseudocount)) + np.log(
        (1 + pseudocount) / (1 + 3 * pseudocount)
    )
    assert mixture.logarithmic_likelihood_in_new_cluster == pytest.approx(expected)


def test_levels_missing_from_the_rows_do_not_count():
    """
    The mixture counts the levels the rows hold, not the gaps below or between them.
    """
    levels = np.array([[0, 2], [1, 0], [0, 1]])
    pseudocount = 0.1

    mixture = NaiveBayesMixture.from_levels(levels=levels, pseudocount=pseudocount)
    gapped = NaiveBayesMixture.from_levels(
        levels=np.array([3, 5]) * levels + 4, pseudocount=pseudocount
    )

    assert gapped.logarithmic_likelihood_in_new_cluster == pytest.approx(
        mixture.logarithmic_likelihood_in_new_cluster
    )


def test_small_cluster_penalty_gives_every_distinct_row_a_cluster():
    """
    A penalty below what a row gains from a cluster of its own opens one per row.
    """
    levels = np.eye(6, dtype=np.int64)

    labels = HardIncrementalExpectationMaximization(cluster_penalty=0.0).cluster(
        levels=levels, random_number_generator=np.random.default_rng(0)
    )

    assert len(np.unique(labels)) == len(levels)


def test_clustering_of_binned_continuous_rows_finds_few_clusters():
    """
    Rows of continuous variables cut into many bins pay for every parameter of a new
    cluster, so a mixture of three Gaussians gives a few clusters, not one per row.
    """
    generator = np.random.default_rng(0)
    component = generator.integers(0, 3, 2000)
    rows = generator.normal(loc=component[:, None] * 3.0, size=(2000, 8))
    variables = SortedSet(Continuous(name=f"x{index}") for index in range(8))
    levels = BinnedMutualInformation().discretize_rows(variables=variables, data=rows)

    labels = HardIncrementalExpectationMaximization(cluster_penalty=0.2).cluster(
        levels=levels, random_number_generator=np.random.default_rng(0)
    )

    assert labels.max() + 1 < 20


def test_rows_beyond_those_clustered_join_their_most_probable_cluster():
    """
    Only a sample of the rows is clustered, and every other row joins the cluster of its
    group.
    """
    generator = np.random.default_rng(0)
    group = np.repeat([0, 1], 200)
    levels = (
        generator.random((400, 10)) < np.array([0.05, 0.95])[group][:, None]
    ).astype(np.int64)

    labels = HardIncrementalExpectationMaximization(
        cluster_penalty=0.8, most_rows_clustered=40
    ).cluster(levels=levels, random_number_generator=np.random.default_rng(0))

    assert len(np.unique(labels)) == 2
    assert len(np.unique(labels[group == 0])) == 1
    assert len(np.unique(labels[group == 1])) == 1


def test_large_cluster_penalty_keeps_every_row_in_one_cluster():
    """
    A penalty on every cluster larger than any gain in likelihood leaves one cluster.
    """
    levels = np.random.default_rng(0).integers(0, 2, size=(100, 4))

    labels = HardIncrementalExpectationMaximization(cluster_penalty=1e6).cluster(
        levels=levels, random_number_generator=np.random.default_rng(0)
    )

    np.testing.assert_array_equal(labels, 0)


def test_mixture_restricted_to_rows_counts_levels_as_the_whole_mixture():
    """
    The mixture the restarts cluster a sample in counts the levels of all rows, so its
    penalty and new clusters match the mixture over all rows.
    """
    levels = np.array([[0, 0], [1, 2], [0, 1], [1, 0]])
    mixture = NaiveBayesMixture.from_levels(levels=levels, pseudocount=0.1)

    sample = mixture.restricted_to_rows(rows=np.array([0, 2]))

    np.testing.assert_array_equal(sample.number_of_levels, mixture.number_of_levels)
    np.testing.assert_array_equal(sample.flat_levels, mixture.flat_levels[[0, 2]])
    assert sample.logarithmic_likelihood_in_new_cluster == pytest.approx(
        mixture.logarithmic_likelihood_in_new_cluster
    )


def test_tables_of_rows_shared_wholly_are_the_tables_of_their_clusters():
    """
    Weighting every row wholly into its cluster fits the tables the hard clustering of
    the rows fits.
    """
    levels = np.array([[0, 0], [1, 2], [0, 1], [1, 0], [1, 2]])
    labels = np.array([0, 1, 0, 1, 1])
    mixture = NaiveBayesMixture.from_levels(levels=levels, pseudocount=0.1)

    weighted = mixture.weighted_logarithmic_probability_tables(
        routed_weights=np.eye(2)[labels]
    )

    hard = mixture.logarithmic_probability_tables(
        rows=np.arange(len(levels)), labels=labels
    )
    np.testing.assert_allclose(weighted.levels, hard.levels)
    np.testing.assert_allclose(weighted.clusters, hard.clusters)


def test_clustering_without_restarts_is_refused():
    """
    A clustering that starts no clustering could choose none.
    """
    with pytest.raises(NoRestartsError):
        HardIncrementalExpectationMaximization(restarts=0)


# %% independence test


def test_independent_groups_are_the_pairs_that_copy_each_other(independent_pairs):
    """
    The G-test finds every pair dependent within and independent of the others.
    """
    learner = LearnSumProductNetwork(variables=independent_pairs.variables)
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


# %% learning sum product networks


def test_learned_sum_product_network_is_a_normalized_decomposable_circuit(bits):
    """
    A learned sum product network is decomposable and sums to one over every assignment.
    """
    circuit = LearnSumProductNetwork(variables=bits.variables).build_circuit(
        data=bits.rows()
    )

    total = np.exp(logsumexp(circuit.log_likelihood(events=bits.every_assignment())))
    assert circuit.is_decomposable()
    assert total == pytest.approx(1.0)


def test_learned_sum_product_network_mixes_rows_of_a_mixture(bits):
    """
    Variables that depend on each other through a mixture are split by a sum.
    """
    circuit = LearnSumProductNetwork(variables=bits.variables).build_circuit(
        data=bits.rows()
    )

    assert any(isinstance(layer, SumLayer) for layer in circuit.layers)


def test_learned_sum_product_network_factorizes_independent_variables_without_sums():
    """
    Independent variables give a product of leaves.
    """
    rows = np.random.default_rng(0).normal(size=(500, 3))
    variables = SortedSet(
        [Continuous(name="a"), Continuous(name="b"), Continuous(name="c")]
    )

    circuit = LearnSumProductNetwork(variables=variables).build_circuit(data=rows)

    assert not any(isinstance(layer, SumLayer) for layer in circuit.layers)
    assert np.isfinite(circuit.log_likelihood(events=rows)).all()


def test_leaf_gives_unseen_states_the_smoothed_probability():
    """
    A symbolic leaf adds the pseudocount to the count of every state.
    """
    bits = DependentBits(number_of_variables=2, number_of_rows=40)
    variable = bits.variables[0]
    rows = bits.rows_of_bits(bits=np.zeros((40, 1), dtype=int))
    learner = LearnSumProductNetwork(
        variables=SortedSet([variable]),
        discrete_leaf_fitting=DiscreteLeafFitting(pseudocount=0.1),
    )

    circuit = learner.build_circuit(data=rows)

    unseen = bits.rows_of_bits(bits=np.ones((1, 1), dtype=int))
    expected = learner.discrete_leaf_fitting.pseudocount / (
        len(rows) + 2 * learner.discrete_leaf_fitting.pseudocount
    )
    assert np.exp(circuit.log_likelihood(events=unseen)[0]) == pytest.approx(expected)


def test_one_cluster_without_independence_factorizes_fully(bits):
    """
    When the clustering keeps every row in one cluster, the variables are factorized
    fully, so the circuit is the product of the marginals of the rows.
    """
    rows = bits.rows()
    learner = LearnSumProductNetwork(
        variables=bits.variables,
        clustering=HardIncrementalExpectationMaximization(cluster_penalty=1e6),
    )

    circuit = learner.build_circuit(data=rows)

    frequency_of_ones = (rows == bits.rows_of_bits(bits=np.ones(1, dtype=int))).mean(
        axis=0
    )
    probability_of_ones = (
        frequency_of_ones * len(rows) + learner.discrete_leaf_fitting.pseudocount
    ) / (len(rows) + 2 * learner.discrete_leaf_fitting.pseudocount)
    assignments = bits.every_assignment()
    ones = assignments == bits.rows_of_bits(bits=np.ones(1, dtype=int))
    expected = np.where(
        ones, np.log(probability_of_ones), np.log1p(-probability_of_ones)
    ).sum(axis=1)
    np.testing.assert_allclose(
        circuit.log_likelihood(events=assignments), expected, rtol=1e-6
    )


def test_same_seed_gives_the_same_circuit(bits):
    """
    The order the clustering visits the rows in is drawn from the seed.
    """
    rows = bits.rows()

    def logarithmic_likelihoods() -> np.ndarray:
        return (
            LearnSumProductNetwork(
                variables=bits.variables,
                seed_sequence=ComparableSeedSequence(entropy=(3,)),
            )
            .build_circuit(data=rows)
            .log_likelihood(events=rows)
        )

    np.testing.assert_array_equal(logarithmic_likelihoods(), logarithmic_likelihoods())


def test_integer_leaf_gives_every_value_its_smoothed_frequency():
    """
    An integer leaf adds the pseudocount to the count of every value the rows hold.
    """
    rows = np.array([[0.0], [0.0], [0.0], [2.0]])
    learner = LearnSumProductNetwork(
        variables=SortedSet([Integer(name="count")]),
        discrete_leaf_fitting=DiscreteLeafFitting(pseudocount=0.1),
    )

    circuit = learner.build_circuit(data=rows)

    normalizer = len(rows) + 2 * learner.discrete_leaf_fitting.pseudocount
    np.testing.assert_allclose(
        np.exp(circuit.log_likelihood(events=np.array([[0.0], [2.0]]))),
        [
            (3 + learner.discrete_leaf_fitting.pseudocount) / normalizer,
            (1 + learner.discrete_leaf_fitting.pseudocount) / normalizer,
        ],
    )


def test_integer_value_seen_only_in_another_cluster_keeps_a_probability():
    """
    Below a sum, an integer leaf smooths every value of the training rows, so the
    circuit sums to one over them and none of their combinations is impossible.
    """
    random_number_generator = np.random.default_rng(0)
    small = random_number_generator.integers(0, 2, size=(100, 2))
    large = random_number_generator.integers(5, 7, size=(100, 2))
    rows = np.vstack([small, large]).astype(float)
    variables = SortedSet([Integer(name="first"), Integer(name="second")])

    circuit = LearnSumProductNetwork(variables=variables).build_circuit(data=rows)

    values = np.unique(rows)
    assignments = np.array([[a, b] for a in values for b in values])
    probabilities = np.exp(circuit.log_likelihood(events=assignments))
    assert any(isinstance(layer, SumLayer) for layer in circuit.layers)
    assert (probabilities > 0).all()
    assert probabilities.sum() == pytest.approx(1.0)


def test_unfitted_learners_are_shown_and_compared_by_their_configuration(bits):
    """
    The state of a fit is not part of a learner's representation or equality.
    """
    first = LearnSumProductNetwork(
        variables=bits.variables, seed_sequence=ComparableSeedSequence(entropy=(1,))
    )
    second = LearnSumProductNetwork(
        variables=bits.variables, seed_sequence=ComparableSeedSequence(entropy=(1,))
    )

    assert repr(first).startswith(LearnSumProductNetwork.__name__)
    assert first == second
    first.build_circuit(data=bits.rows())
    assert first == second
