"""
Tests of the learning method of the circuit learning benchmark that trains hidden Chow-
Liu tree circuits on softened rows with entropy-regularized weights.
"""

from __future__ import annotations

# %% imports
import jax
import numpy as np
import pytest

from experiments.circuit_learning.methods import (
    BenchmarkMethods,
    HiddenChowLiuTreeByExpectationMaximization,
    LearningMethod,
    RegularizedHiddenChowLiuTree,
    TrainingContext,
)
from experiments.circuit_learning.datasets import BenchmarkDataset
from krrood.probabilistic_models.learning.parameters.tractable_regularization.entropy import (
    NodeEntropies,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_storage import (
    ArrayLibrary,
)

from .test_hidden_chow_liu_tree_by_expectation_maximization import (
    central_processor_setting,
    short_training,
)


# %% registration


def test_the_benchmark_lists_the_regularized_hidden_chow_liu_tree():
    """
    The benchmark finds the method by its name.
    """
    method = BenchmarkMethods().find(
        name=LearningMethod.REGULARIZED_HIDDEN_CHOW_LIU_TREE
    )

    assert isinstance(method, RegularizedHiddenChowLiuTree)


def test_every_phase_softens_the_rows_and_regularizes_the_entropy():
    """
    The phases are those of the hidden Chow-Liu tree, each with a softening and an
    entropy regularization.
    """
    regularized = RegularizedHiddenChowLiuTree().phases
    plain = HiddenChowLiuTreeByExpectationMaximization().phases

    assert [
        (phase.batch_size, phase.batches_per_update, phase.step_size)
        for phase in regularized
    ] == [
        (phase.batch_size, phase.batches_per_update, phase.step_size) for phase in plain
    ]
    method = RegularizedHiddenChowLiuTree()
    assert [
        (phase.data_softening, phase.entropy_regularization) for phase in regularized
    ] == [(method.data_softening, method.entropy_regularization)] * len(plain)


# %% learning


@pytest.mark.parametrize(
    "array_library", [ArrayLibrary.JAX, ArrayLibrary.TORCH], ids=lambda library: library
)
def test_the_regularized_tree_has_a_higher_entropy_than_the_plain_one(
    array_library: ArrayLibrary,
    dataset: BenchmarkDataset,
    short_training: TrainingContext,
):
    """
    Trained from the same tree for as long, the regularized circuit has a higher entropy
    than the circuit of plain expectation maximization.
    """
    setting = central_processor_setting(array_library=array_library)

    def root_entropy(method: HiddenChowLiuTreeByExpectationMaximization) -> float:
        """
        :return: The entropy of the root of the circuit the method learns.
        """
        learned = method.learn(dataset=dataset, setting=setting, context=short_training)
        root = learned.circuit.root
        return float(NodeEntropies.from_root(root=root).by_layer[root][0])

    with jax.enable_x64(True):
        plain = root_entropy(
            HiddenChowLiuTreeByExpectationMaximization(hidden_states=4)
        )
        regularized = root_entropy(RegularizedHiddenChowLiuTree(hidden_states=4))

    assert np.isfinite(regularized)
    assert regularized > plain
