"""
Tests of the files that keep the circuits training runs learned for the runs that
measure their queries.
"""

from __future__ import annotations

# %% imports
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.circuit_learning.database import TrainedCircuitFiles
from experiments.circuit_learning.datasets import BenchmarkDataset, DatasetName
from experiments.circuit_learning.methods import BenchmarkMethods, LearningMethod
from experiments.circuit_learning.records import BenchmarkRun, RunKind
from experiments.circuit_learning.settings import ComputationSetting
from krrood.probabilistic_models.learning.structure.cutset_network.cutset_network import (
    CutsetNetworkLearning,
)
from krrood.probabilistic_models.learning.structure.hidden_chow_liu_tree.hidden_chow_liu_tree import (
    HiddenChowLiuTree,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)


@pytest.fixture
def training_run() -> BenchmarkRun:
    """
    The training of the hidden Chow-Liu tree on NLTCS in its first setting.
    """
    return BenchmarkRun(
        kind=RunKind.TRAINING,
        dataset=DatasetName.NLTCS,
        method=LearningMethod.HIDDEN_CHOW_LIU_TREE,
        setting=BenchmarkMethods()
        .find(name=LearningMethod.HIDDEN_CHOW_LIU_TREE)
        .settings()[0],
    )


@pytest.fixture
def circuit(dataset) -> LayeredProbabilisticCircuit:
    """
    An untrained hidden Chow-Liu tree circuit of the dataset.
    """
    return HiddenChowLiuTree(
        variables=dataset.variables, hidden_states=3
    ).build_circuit(data=dataset.encoded(frame=dataset.train))


@pytest.fixture
def shared_layer_circuit() -> LayeredProbabilisticCircuit:
    """
    The circuit of a cutset network of eight symbolic columns drawn from two clusters,
    whose layers share child layers.
    """
    generator = np.random.default_rng(0)
    cluster = generator.integers(0, 2, 400)
    frame = pd.DataFrame(
        {
            f"x{index}": np.where(
                generator.random(400) < 0.2 + 0.6 * cluster, "high", "low"
            )
            for index in range(8)
        }
    )
    dataset = BenchmarkDataset(
        name=DatasetName.NLTCS, train=frame, validation=frame, test=frame
    )
    return (
        CutsetNetworkLearning(minimum_rows_to_split=20)
        .learn(variables=dataset.variables, data=dataset.encoded(frame=dataset.train))
        .to_circuit()
    )


# %% files


def test_a_written_circuit_is_read_back_with_the_same_likelihoods(
    tmp_path: Path, training_run, circuit, dataset
):
    """
    The circuit read from the file of a training run gives every row the likelihood of
    the circuit written to it.
    """
    files = TrainedCircuitFiles(directory=tmp_path)
    rows = dataset.encoded(frame=dataset.test)

    files.write(training_run=training_run, circuit=circuit)
    read = files.read(training_run=training_run)

    np.testing.assert_allclose(
        read.log_likelihood(events=rows), circuit.log_likelihood(events=rows)
    )


def test_every_training_run_has_a_file_named_after_it(
    tmp_path: Path, training_run, circuit
):
    """
    The file of a training run is named after the run's key, in the directory.
    """
    files = TrainedCircuitFiles(directory=tmp_path / "circuits")

    files.write(training_run=training_run, circuit=circuit)

    assert files.path(training_run=training_run).parent == files.directory
    assert files.path(training_run=training_run).stem == training_run.key
    assert files.path(training_run=training_run).exists()


def test_a_query_run_reads_the_circuit_of_its_training_run(
    tmp_path: Path, training_run, circuit, dataset
):
    """
    A run that measures queries in another setting finds the circuit its training run
    wrote.
    """
    files = TrainedCircuitFiles(directory=tmp_path)
    files.write(training_run=training_run, circuit=circuit)
    query_run = BenchmarkRun(
        kind=RunKind.QUERIES,
        dataset=training_run.dataset,
        method=training_run.method,
        setting=ComputationSetting.host(),
    )
    rows = dataset.encoded(frame=dataset.test)

    read = files.read(training_run=query_run.training_run())

    np.testing.assert_allclose(
        read.log_likelihood(events=rows), circuit.log_likelihood(events=rows)
    )


def test_a_layer_of_several_parent_layers_is_read_back_once(
    tmp_path: Path, training_run, shared_layer_circuit
):
    """
    A layer that several layers point to is kept once, so the circuit read back has as
    many distinct layers as the one written.
    """
    files = TrainedCircuitFiles(directory=tmp_path)

    files.write(training_run=training_run, circuit=shared_layer_circuit)
    read = files.read(training_run=training_run)

    assert len(read.root.all_layers()) == len(shared_layer_circuit.root.all_layers())


def test_a_circuit_written_again_replaces_the_earlier_one(
    tmp_path: Path, training_run, circuit, shared_layer_circuit
):
    """
    A training run that is carried out again keeps only the circuit it learned last.
    """
    files = TrainedCircuitFiles(directory=tmp_path)

    files.write(training_run=training_run, circuit=circuit)
    files.write(training_run=training_run, circuit=shared_layer_circuit)

    assert len(files.read(training_run=training_run).root.all_layers()) == len(
        shared_layer_circuit.root.all_layers()
    )
