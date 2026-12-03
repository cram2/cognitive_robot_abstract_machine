"""
Tests for the benchmark's datasets: reproducible draws, hidden nodes that confound, the
noisy-or mechanism, scaling, tiers and sortability.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)

from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence

from experiments.causal_structure_learning.datasets import (
    Dataset,
    DatasetGenerator,
    DatasetSpecification,
    Mechanism,
)
from experiments.causal_structure_learning.structural_causal_models import (
    LinearMechanism,
    NoiseDistribution,
    NoisyOrMechanism,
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
