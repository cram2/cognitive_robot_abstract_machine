"""
Tests of the learning method of the circuit learning benchmark that learns sparse
circuits by pruning and growing a hidden Chow-Liu tree.
"""

from __future__ import annotations

# %% imports
import jax
import pytest
from krrood_compute_resources.devices import Device

from experiments.circuit_learning.methods import (
    BenchmarkMethods,
    HiddenChowLiuTreeByExpectationMaximization,
    LearningMethod,
    PruningAndGrowingFromHiddenChowLiuTree,
    TrainingContext,
)
from experiments.circuit_learning.settings import (
    ArrayLibrary,
    ComputationSetting,
    EdgeRepresentation,
    FloatingPointType,
)
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    Convergence,
)
from krrood.probabilistic_models.learning.structure.pruning_and_growing.pruning_and_growing import (
    PruningAndGrowing,
)


@pytest.fixture
def short_training() -> TrainingContext:
    """
    Two epochs of every phase.
    """
    return TrainingContext(
        convergence=Convergence(maximum_epochs=2, patience=2),
        memory_budget_bytes=2**30,
    )


# %% registration


def test_the_benchmark_lists_pruning_and_growing():
    """
    The benchmark finds the method by its name.
    """
    method = BenchmarkMethods().find(name=LearningMethod.PRUNING_AND_GROWING)

    assert isinstance(method, PruningAndGrowingFromHiddenChowLiuTree)


def test_pruning_and_growing_learns_in_the_settings_of_the_hidden_chow_liu_tree():
    """
    Pruning and growing relearns by the same tensorized expectation maximization as the
    hidden Chow-Liu tree it starts from, so it learns in the same settings.
    """
    assert (
        PruningAndGrowingFromHiddenChowLiuTree().settings()
        == HiddenChowLiuTreeByExpectationMaximization().settings()
    )


# %% learning


@pytest.mark.parametrize(
    "array_library", [ArrayLibrary.JAX, ArrayLibrary.TORCH], ids=lambda library: library
)
def test_every_relearning_is_part_of_the_history(
    array_library: ArrayLibrary, dataset, short_training
):
    """
    The history holds the training of the hidden Chow-Liu tree and the relearning of
    every iteration, each by every phase.
    """
    if array_library is ArrayLibrary.TORCH:
        pytest.importorskip("torch")
    iterations = 1
    method = PruningAndGrowingFromHiddenChowLiuTree(
        hidden_states=4,
        pruning_and_growing=PruningAndGrowing(most_iterations=iterations),
    )
    setting = ComputationSetting(
        array_library=array_library,
        device=Device.CENTRAL_PROCESSOR,
        floating_point_type=FloatingPointType.FLOAT64,
        edge_representation=EdgeRepresentation.BLOCK,
    )

    with jax.enable_x64(True):
        learned = method.learn(dataset=dataset, setting=setting, context=short_training)

    assert learned.history.epochs == (
        short_training.convergence.maximum_epochs
        * len(method.phases)
        * (1 + iterations)
    )
