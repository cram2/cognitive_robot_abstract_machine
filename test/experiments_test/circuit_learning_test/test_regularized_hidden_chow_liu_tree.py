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
)
from krrood.probabilistic_models.learning.parameters.tractable_regularization.entropy import (
    LatentVariableEntropies,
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
    assert all(
        phase.data_softening is not None and phase.entropy_regularization is not None
        for phase in regularized
    )


# %% learning


@pytest.mark.parametrize(
    "array_library", [ArrayLibrary.JAX, ArrayLibrary.TORCH], ids=lambda library: library
)
def test_the_regularized_tree_has_a_higher_entropy_than_the_plain_one(
    array_library: ArrayLibrary, dataset, short_training
):
    """
    Trained from the same tree for as long, the regularized circuit has a higher entropy
    than the circuit of plain expectation maximization.
    """
    setting = central_processor_setting(array_library=array_library)

    def root_entropy(method: HiddenChowLiuTreeByExpectationMaximization) -> float:
        learned = method.learn(dataset=dataset, setting=setting, context=short_training)
        root = learned.circuit.root
        return float(LatentVariableEntropies(root=root).node_entropies()[root][0])

    with jax.enable_x64(True):
        plain = root_entropy(
            HiddenChowLiuTreeByExpectationMaximization(hidden_states=4)
        )
        regularized = root_entropy(RegularizedHiddenChowLiuTree(hidden_states=4))

    assert np.isfinite(regularized)
    assert regularized > plain
