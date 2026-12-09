"""
Tests of the learning method of the circuit learning benchmark that learns sparse
circuits by pruning and growing a hidden Chow-Liu tree.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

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
    ComputationSetting,
    EdgeRepresentation,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_storage import (
    ArrayLibrary,
    FloatingPointType,
)
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    Convergence,
)
from krrood.probabilistic_models.learning.structure.pruning_and_growing.pruning_and_growing import (
    CircuitRelearning,
    PruningAndGrowing,
    PruningAndGrowingRun,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)
from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence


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


# %% random numbers


def test_the_growing_noise_follows_the_seed_sequence_of_the_method():
    """
    The noise of the growing comes from the method's seed sequence, independent of the
    structure and the row order, so another seed sequence of the method draws other
    noise.
    """
    method = PruningAndGrowingFromHiddenChowLiuTree()
    reseeded = PruningAndGrowingFromHiddenChowLiuTree(
        seed_sequence=ComparableSeedSequence(entropy=(70,))
    )

    assert method.growing_seed_sequence not in (
        method.structure_seed_sequence,
        method.row_order_seed_sequence,
    )
    assert method.growing_seed_sequence != reseeded.growing_seed_sequence


@dataclass(kw_only=True)
class PruningAndGrowingThatRecordsItsSeedSequence(PruningAndGrowing):
    """
    Pruning and growing that records the seed sequence of every fit.
    """

    fitted_seed_sequences: list[ComparableSeedSequence] = field(default_factory=list)
    """
    The seed sequence of every fit so far, in order; shared by every copy.
    """

    def fit(
        self, *, circuit: LayeredProbabilisticCircuit, relearning: CircuitRelearning
    ) -> PruningAndGrowingRun:
        self.fitted_seed_sequences.append(self.seed_sequence)
        return super().fit(circuit=circuit, relearning=relearning)


def test_learning_grows_from_the_seed_sequence_of_the_method(dataset, short_training):
    """
    Learning fits pruning and growing with the method's growing seed sequence instead of
    the seed sequence the configured pruning and growing holds.
    """
    pruning_and_growing = PruningAndGrowingThatRecordsItsSeedSequence(
        most_iterations=1, seed_sequence=ComparableSeedSequence(entropy=(1,))
    )
    method = PruningAndGrowingFromHiddenChowLiuTree(
        hidden_states=4, pruning_and_growing=pruning_and_growing
    )

    with jax.enable_x64(True):
        method.learn(
            dataset=dataset,
            setting=ComputationSetting(
                array_library=ArrayLibrary.JAX,
                device=Device.CENTRAL_PROCESSOR,
                floating_point_type=FloatingPointType.FLOAT64,
                edge_representation=EdgeRepresentation.BLOCK,
            ),
            context=short_training,
        )

    assert pruning_and_growing.fitted_seed_sequences == [method.growing_seed_sequence]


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
