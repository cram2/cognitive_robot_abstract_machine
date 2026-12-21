"""
Tests for the benchmark's datasets: reproducible draws, hidden nodes that confound, the
noisy-or mechanism, scaling, tiers and sortability.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)

from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence

from experiments.causal_structure_learning.exceptions import (
    DeterministicNodesNeedRandomContinuousGraphs,
    RegimesNeedRandomDiscreteGraphs,
    TooFewNodesWithParents,
)
from experiments.causal_structure_learning.datasets import (
    Dataset,
    DatasetGenerator,
    DatasetSpecification,
    Mechanism,
)
from experiments.causal_structure_learning.networks import BayesianNetworkName
from experiments.causal_structure_learning.structural_causal_models import (
    CategoricalMechanism,
    LinearMechanism,
    NoiseDistribution,
    NoisyOrMechanism,
    RegimeMechanism,
    StructuralCausalModel,
)

# %% drawing datasets


def specification_of(
    mechanism: Mechanism, hidden_count: int = 1
) -> DatasetSpecification:
    """
    :return: A dataset of 8 nodes and 200 rows of the mechanism.
    """
    return DatasetSpecification(
        mechanism=mechanism,
        node_count=8,
        hidden_count=hidden_count,
        sample_count=200,
        seed_sequence=ComparableSeedSequence(entropy=(3,)),
    )


@pytest.mark.parametrize("mechanism", list(Mechanism))
def test_a_specification_always_draws_the_same_rows(mechanism: Mechanism):
    first = DatasetGenerator().dataset(specification=specification_of(mechanism))
    second = DatasetGenerator().dataset(specification=specification_of(mechanism))

    pd.testing.assert_frame_equal(first.all_rows, second.all_rows)


@pytest.mark.parametrize("hidden_count", [1, 2])
def test_hidden_nodes_are_left_out_and_keep_two_observed_children(hidden_count: int):
    dataset = DatasetGenerator().dataset(
        specification=specification_of(Mechanism.NOISY_OR, hidden_count=hidden_count)
    )
    graph = dataset.model.graph

    assert (
        len(graph.hidden),
        set(graph.hidden) & set(dataset.rows.columns),
        all(
            len(
                {
                    child
                    for parent, child in graph.directed
                    if parent == name and child not in graph.hidden
                }
            )
            >= 2
            for name in graph.hidden
        ),
    ) == (hidden_count, set(), True)


def test_continuous_rows_have_unit_variance():
    dataset = DatasetGenerator().dataset(
        specification=specification_of(Mechanism.LINEAR_GAUSSIAN)
    )

    np.testing.assert_allclose(dataset.rows.std().to_numpy(), 1.0)


def test_tiers_follow_the_true_order():
    dataset = DatasetGenerator().dataset(
        specification=specification_of(Mechanism.CATEGORICAL)
    )
    position = {name: index for index, name in enumerate(dataset.model.order)}

    tiers = dataset.tiers().tiers

    assert all(
        max(position[name] for name in earlier) < min(position[name] for name in later)
        for earlier, later in zip(tiers, tiers[1:])
    )


# %% the noisy-or mechanism


def test_noisy_or_matches_its_closed_form_with_two_parents():
    strengths, leak = [0.6, 0.8], 0.05
    mechanism = NoisyOrMechanism(parents=["A", "B"], strengths=strengths, leak=leak)

    probabilities = mechanism.probabilities(
        parent_values=[np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1])]
    )

    np.testing.assert_allclose(
        probabilities[:, 1],
        [
            leak,
            1 - (1 - leak) * (1 - strengths[0]),
            1 - (1 - leak) * (1 - strengths[1]),
            1 - (1 - leak) * (1 - strengths[0]) * (1 - strengths[1]),
        ],
    )


# %% sortability


def chain_dataset(*, directed: list[tuple[str, str]]) -> Dataset:
    """
    :param directed: The edges of a graph over A, B and C.
    :return: A dataset over them whose columns' variances are 1, 4 and 9.
    """
    generator = np.random.default_rng(0)
    rows = pd.DataFrame(
        {
            name: scale * generator.standard_normal(1000)
            for name, scale in (("A", 1.0), ("B", 2.0), ("C", 3.0))
        }
    )
    rows = (rows - rows.mean()) / rows.std() * [1.0, 2.0, 3.0]
    graph = DirectedGraphWithHiddenNodes(directed=directed)
    return Dataset(
        specification=specification_of(Mechanism.LINEAR_GAUSSIAN),
        model=StructuralCausalModel(
            graph=graph,
            mechanisms={
                name: LinearMechanism(
                    parents=[parent for parent, child in directed if child == name],
                    weights=[],
                    noise=NoiseDistribution.GAUSSIAN,
                )
                for name in graph.names
            },
        ),
        all_rows=rows,
    )


def test_variance_sortability_is_one_along_growing_variance():
    dataset = chain_dataset(directed=[("A", "B"), ("B", "C")])

    assert dataset.variance_sortability() == 1.0


def test_variance_sortability_is_zero_against_growing_variance():
    dataset = chain_dataset(directed=[("C", "B"), ("B", "A")])

    assert dataset.variance_sortability() == 0.0


def test_two_nodes_tie_in_their_coefficient_of_determination():
    dataset = chain_dataset(directed=[("A", "B")])
    dataset.all_rows = dataset.all_rows[["A", "B"]]

    assert dataset.coefficient_of_determination_sortability() == 0.5


# %% several regimes


def regime_dataset() -> Dataset:
    """
    :return: A categorical dataset of 8 nodes drawn from three regimes.
    """
    return DatasetGenerator().dataset(
        specification=DatasetSpecification(
            mechanism=Mechanism.CATEGORICAL,
            node_count=8,
            hidden_count=0,
            sample_count=600,
            seed_sequence=ComparableSeedSequence(entropy=(3,)),
            regime_count=3,
        )
    )


def test_the_regime_is_a_column_whose_children_change_their_mechanism():
    dataset = regime_dataset()
    regime = DatasetSpecification.context_name
    children = [
        child for parent, child in dataset.model.graph.directed if parent == regime
    ]

    assert (
        sorted(dataset.rows[regime].unique().tolist()),
        1 <= len(children) <= 2,
        all(
            isinstance(dataset.model.mechanisms[child], RegimeMechanism)
            for child in children
        ),
    ) == ([0, 1, 2], True, True)


def test_pooled_rows_hide_the_regime():
    dataset = regime_dataset().hiding_context()

    assert DatasetSpecification.context_name not in dataset.rows.columns


def test_a_continuous_mechanism_has_no_regimes():
    with pytest.raises(RegimesNeedRandomDiscreteGraphs):
        DatasetGenerator().dataset(
            specification=DatasetSpecification(
                mechanism=Mechanism.LINEAR_GAUSSIAN,
                node_count=5,
                hidden_count=0,
                sample_count=100,
                seed_sequence=ComparableSeedSequence(entropy=(0,)),
                regime_count=2,
            )
        )


def test_a_network_has_no_regimes():
    with pytest.raises(RegimesNeedRandomDiscreteGraphs):
        DatasetGenerator().model(
            specification=DatasetSpecification(
                mechanism=Mechanism.CATEGORICAL,
                node_count=None,
                network=BayesianNetworkName.ASIA,
                hidden_count=0,
                sample_count=100,
                seed_sequence=ComparableSeedSequence(entropy=(0,)),
                regime_count=3,
            )
        )


def test_the_regime_is_not_among_the_nodes_no_edge_touches():
    assert (
        DatasetSpecification.context_name not in regime_dataset().model.graph.isolated
    )


def test_each_regime_follows_its_own_mechanism():
    """
    In the first regime the node is always off, in the second always on, whatever its
    other parent.
    """
    mechanism = RegimeMechanism(
        parents=["X", "R"],
        mechanisms=[
            CategoricalMechanism(parents=["X"], table=np.array([[1.0, 0.0]] * 2)),
            CategoricalMechanism(parents=["X"], table=np.array([[0.0, 1.0]] * 2)),
        ],
    )

    probabilities = mechanism.probabilities(
        parent_values=[np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1])]
    )

    assert probabilities.tolist() == [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]


# %% deterministic nodes


def deterministic_specification(
    *, mechanism: Mechanism, deterministic_count: int
) -> DatasetSpecification:
    """
    :return: A dataset of 8 nodes without hidden ones, some deterministic.
    """
    return DatasetSpecification(
        mechanism=mechanism,
        node_count=8,
        hidden_count=0,
        sample_count=200,
        seed_sequence=ComparableSeedSequence(entropy=(3,)),
        deterministic_count=deterministic_count,
    )


@pytest.mark.parametrize(
    "mechanism", [Mechanism.LINEAR_NON_GAUSSIAN, Mechanism.NONLINEAR_ADDITIVE]
)
def test_deterministic_nodes_keep_a_graph_with_enough_parents_and_lose_their_noise(
    mechanism: Mechanism,
):
    """
    The graph drawn without deterministic nodes has enough nodes with parents for two,
    so it is not drawn again.
    """
    generator = DatasetGenerator()
    noisy = generator.model(
        specification=deterministic_specification(
            mechanism=mechanism, deterministic_count=0
        )
    )
    specification = deterministic_specification(
        mechanism=mechanism, deterministic_count=2
    )
    deterministic = generator.model(specification=specification)
    changed = {
        name
        for name in noisy.mechanisms
        if deterministic.mechanisms[name] != noisy.mechanisms[name]
    }

    assert deterministic.graph == noisy.graph
    assert {name: deterministic.mechanisms[name] for name in changed} == {
        name: replace(noisy.mechanisms[name], noise=NoiseDistribution.ABSENT)
        for name in changed
    }
    assert len(changed) == specification.deterministic_count


def test_a_node_without_noise_is_the_sum_of_its_parents_terms():
    rows = DatasetGenerator().dataset(
        specification=deterministic_specification(
            mechanism=Mechanism.LINEAR_GAUSSIAN, deterministic_count=1
        )
    )
    name, mechanism = next(
        (name, mechanism)
        for name, mechanism in rows.model.mechanisms.items()
        if mechanism.noise is NoiseDistribution.ABSENT
    )

    expected = sum(
        weight * rows.all_rows[parent]
        for weight, parent in zip(mechanism.weights, mechanism.parents)
    )

    np.testing.assert_allclose(rows.all_rows[name], expected)


def test_a_discrete_mechanism_has_no_deterministic_nodes():
    with pytest.raises(DeterministicNodesNeedRandomContinuousGraphs):
        DatasetGenerator().model(
            specification=deterministic_specification(
                mechanism=Mechanism.NOISY_OR, deterministic_count=1
            )
        )


def test_a_node_without_noise_is_determined_by_the_others():
    dataset = DatasetGenerator().dataset(
        specification=deterministic_specification(
            mechanism=Mechanism.LINEAR_GAUSSIAN, deterministic_count=1
        )
    )
    determined = next(
        name
        for name, mechanism in dataset.model.mechanisms.items()
        if mechanism.noise is NoiseDistribution.ABSENT
    )

    coefficients = dataset.coefficients_of_determination()

    assert coefficients[dataset.model.graph.names.index(determined)] == pytest.approx(
        1.0
    )


def test_the_coefficients_of_determination_follow_the_precision_matrix():
    dataset = DatasetGenerator().dataset(
        specification=specification_of(Mechanism.LINEAR_GAUSSIAN, hidden_count=0)
    )
    precision = np.linalg.inv(
        np.corrcoef(dataset.all_rows[dataset.model.graph.names].to_numpy().T)
    )

    np.testing.assert_allclose(
        dataset.coefficients_of_determination(), 1.0 - 1.0 / np.diag(precision)
    )


def test_a_graph_with_too_few_nodes_with_parents_is_drawn_again():
    """
    The first graph of this seed has one node with parents, too few for two
    deterministic nodes.
    """
    specification = DatasetSpecification(
        mechanism=Mechanism.LINEAR_GAUSSIAN,
        node_count=6,
        hidden_count=0,
        sample_count=1000,
        seed_sequence=ComparableSeedSequence(entropy=(6,)),
        deterministic_count=2,
    )

    model = DatasetGenerator().model(specification=specification)

    assert (
        len(
            [
                name
                for name, mechanism in model.mechanisms.items()
                if mechanism.noise is NoiseDistribution.ABSENT
            ]
        )
        == specification.deterministic_count
    )


def test_no_graph_with_enough_nodes_with_parents_raises():
    with pytest.raises(TooFewNodesWithParents):
        DatasetGenerator(maximum_graph_attempts=1).model(
            specification=DatasetSpecification(
                mechanism=Mechanism.LINEAR_GAUSSIAN,
                node_count=6,
                hidden_count=0,
                sample_count=1000,
                seed_sequence=ComparableSeedSequence(entropy=(6,)),
                deterministic_count=2,
            )
        )


# %% the order of the columns


def test_the_column_order_shuffles_only_the_order_the_learner_gets():
    named = DatasetSpecification(
        mechanism=Mechanism.LINEAR_GAUSSIAN,
        node_count=8,
        hidden_count=0,
        sample_count=200,
        seed_sequence=ComparableSeedSequence(entropy=(3,)),
    )
    shuffled = replace(
        named, column_order_seed_sequence=ComparableSeedSequence(entropy=(2,))
    )
    generator = DatasetGenerator()
    nodes = [
        DirectedGraphWithHiddenNodes.node_named(name=name)
        for name in generator.model(specification=named).graph.observed_names
    ]

    assert (
        named.learning_order(nodes=nodes) == nodes,
        sorted(shuffled.learning_order(nodes=nodes)) == sorted(nodes),
        shuffled.learning_order(nodes=nodes) != nodes,
        shuffled.key != named.key,
    ) == (True, True, True, True)
    pd.testing.assert_frame_equal(
        generator.dataset(specification=shuffled).all_rows,
        generator.dataset(specification=named).all_rows,
    )


def test_one_column_order_seed_shuffles_each_dataset_differently():
    nodes = [
        DirectedGraphWithHiddenNodes.node_named(name=f"X{index}") for index in range(8)
    ]
    first, second = (
        DatasetSpecification(
            mechanism=Mechanism.LINEAR_GAUSSIAN,
            node_count=8,
            hidden_count=0,
            sample_count=200,
            seed_sequence=ComparableSeedSequence(entropy=(seed,)),
            column_order_seed_sequence=ComparableSeedSequence(entropy=(1,)),
        )
        for seed in (3, 4)
    )

    assert first.learning_order(nodes=nodes) != second.learning_order(nodes=nodes)
