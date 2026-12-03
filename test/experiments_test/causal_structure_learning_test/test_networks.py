"""
Tests for the bnlearn networks: reading a file in the Bayesian interchange format, and
drawing a dataset from a network with hidden nodes.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence

from experiments.causal_structure_learning.datasets import (
    DatasetGenerator,
    DatasetSpecification,
    Mechanism,
)
from experiments.causal_structure_learning.networks import (
    BayesianNetworkFile,
    BayesianNetworkName,
)

# %% a cached network file


@pytest.fixture
def cache_directory(tmp_path: Path) -> Path:
    """
    :return: A cache holding a four-node file under the name of the asia network.
    """
    shutil.copy(Path(__file__).parent / "networks" / "asia.bif", tmp_path / "asia.bif")
    return tmp_path


def test_a_network_file_is_read_into_its_graph_and_tables(cache_directory: Path):
    model = BayesianNetworkFile(
        name=BayesianNetworkName.ASIA, cache_directory=cache_directory
    ).model()

    assert (
        sorted(model.graph.directed),
        model.mechanisms["dysp"].parents,
        model.mechanisms["dysp"].table[1, 0].tolist(),
        model.mechanisms["smoke"].table.tolist(),
    ) == (
        [("bronc", "dysp"), ("lung", "dysp"), ("smoke", "bronc"), ("smoke", "lung")],
        ["lung", "bronc"],
        [0.6, 0.2, 0.2],
        [0.5, 0.5],
    )


def test_a_hidden_network_node_keeps_two_observed_children(cache_directory: Path):
    specification = DatasetSpecification(
        mechanism=Mechanism.CATEGORICAL,
        node_count=4,
        hidden_count=1,
        sample_count=100,
        seed_sequence=ComparableSeedSequence(entropy=(0,)),
        network=BayesianNetworkName.ASIA,
    )

    dataset = DatasetGenerator(network_cache_directory=cache_directory).dataset(
        specification=specification
    )

    assert (dataset.model.graph.hidden, list(dataset.rows.columns)) == (
        ["smoke"],
        ["bronc", "dysp", "lung"],
    )


# %% sampled truth


def test_a_sampled_truth_is_close_to_the_exact_one(cache_directory: Path):
    model = BayesianNetworkFile(
        name=BayesianNetworkName.ASIA, cache_directory=cache_directory
    ).model()
    generator = np.random.default_rng(0)

    exact = model.interventional_truth(cause="lung", effect="dysp", generator=generator)
    sampled = model.interventional_truth(
        cause="lung", effect="dysp", generator=generator, maximum_exact_states=1
    )

    assert (
        exact.standard_error,
        np.abs(sampled.table - exact.table).max() < 4 * sampled.standard_error,
    ) == (0.0, True)
