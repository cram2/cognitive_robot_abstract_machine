"""
Tests of the learning method of the circuit learning benchmark that trains RAT-SPNs by
gradient descent under probabilistic dropout.
"""

from __future__ import annotations

# %% imports
import jax
import numpy as np
import pytest

from experiments.circuit_learning.datasets import BenchmarkDataset
from experiments.circuit_learning.methods import (
    BenchmarkMethods,
    LearningMethod,
    RandomTensorizedSumProductNetworkByGradientDescent,
    RandomTensorizedSumProductNetworkByProbabilisticDropout,
    TrainingContext,
)
from krrood.probabilistic_models.learning.parameters.gradient_descent.probabilistic_dropout import (
    ProbabilisticDropout,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_storage import (
    ArrayLibrary,
)

from .test_hidden_chow_liu_tree_by_expectation_maximization import (
    central_processor_setting,
    short_training,
)

# %% registration


def test_the_benchmark_lists_the_dropout_method() -> None:
    """
    The benchmark finds the method by its name.
    """
    method = BenchmarkMethods().find(
        name=LearningMethod.RANDOM_TENSORIZED_SUM_PRODUCT_NETWORK_PROBABILISTIC_DROPOUT
    )

    assert isinstance(method, RandomTensorizedSumProductNetworkByProbabilisticDropout)


def test_plain_gradient_descent_drops_nothing() -> None:
    """
    The RAT-SPN of plain gradient descent trains without dropout.
    """
    assert RandomTensorizedSumProductNetworkByGradientDescent().dropout is None


@pytest.mark.parametrize(
    "array_library", [ArrayLibrary.JAX, ArrayLibrary.TORCH], ids=lambda library: library
)
def test_the_learner_drops_with_the_keep_probabilities_of_the_method(
    array_library: ArrayLibrary,
    dataset: BenchmarkDataset,
) -> None:
    """
    The learner of every array library drops inputs and children of sums with the keep
    probabilities of the method, from a seed independent of the structure and the row
    order.
    """
    method = RandomTensorizedSumProductNetworkByProbabilisticDropout(
        input_keep_probability=0.5, sum_keep_probability=0.25
    )
    setting = central_processor_setting(array_library=array_library)
    with jax.enable_x64(True):
        circuit = setting.placed(circuit=method.random_circuit(dataset=dataset))
        learner = method.learner(root=circuit.root, setting=setting)

    assert learner.dropout == ProbabilisticDropout(
        input_keep_probability=0.5,
        sum_keep_probability=0.25,
        seed_sequence=method.dropout_seed_sequence,
    )
    assert method.dropout_seed_sequence not in (
        method.structure_seed_sequence,
        method.row_order_seed_sequence,
    )


# %% learning


@pytest.mark.parametrize(
    "array_library", [ArrayLibrary.JAX, ArrayLibrary.TORCH], ids=lambda library: library
)
def test_learning_under_dropout_gives_a_circuit_of_finite_likelihood(
    array_library: ArrayLibrary,
    dataset: BenchmarkDataset,
    short_training: TrainingContext,
) -> None:
    """
    The circuit learned under dropout gives every training row a finite likelihood.
    """
    setting = central_processor_setting(array_library=array_library)
    with jax.enable_x64(True):
        learned = RandomTensorizedSumProductNetworkByProbabilisticDropout().learn(
            dataset=dataset, setting=setting, context=short_training
        )
        log_likelihoods = learned.circuit.log_likelihood(
            events=setting.asarray(rows=dataset.encoded(frame=dataset.train))
        )

    assert np.all(np.isfinite(np.asarray(log_likelihoods)))
