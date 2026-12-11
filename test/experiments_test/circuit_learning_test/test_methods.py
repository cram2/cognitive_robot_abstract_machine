"""
Tests of the learning methods of the circuit learning benchmark that train RAT-SPNs by
expectation maximization.
"""

from __future__ import annotations

# %% imports
import jax
import numpy as np
from krrood_compute_resources.devices import Device

from experiments.circuit_learning.methods import (
    RandomTensorizedSumProductNetworkByAnemone,
    RandomTensorizedSumProductNetworkByExpectationMaximization,
    RandomTensorizedSumProductNetworkByOnlineExpectationMaximization,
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

# %% settings


def test_expectation_maximization_learns_on_the_host_and_in_every_setting_of_the_grid():
    """
    Full-batch expectation maximization runs on the host and in every jax and torch
    setting; the online one only where it is tensorized.
    """
    grid = ComputationSetting.grid(
        array_libraries=(ArrayLibrary.JAX, ArrayLibrary.TORCH)
    )

    assert RandomTensorizedSumProductNetworkByExpectationMaximization().settings() == [
        ComputationSetting.host(),
        *grid,
    ]
    assert (
        RandomTensorizedSumProductNetworkByOnlineExpectationMaximization().settings()
        == grid
    )
    assert RandomTensorizedSumProductNetworkByAnemone().settings() == grid


def test_anemone_learns_with_steps_scaled_by_relative_flow_and_momentum(dataset):
    """
    The learner of Anemone updates after every batch with its step size, scaled for
    every node by its relative flow, on statistics averaged with its momentum.
    """
    method = RandomTensorizedSumProductNetworkByAnemone()
    setting = ComputationSetting(
        array_library=ArrayLibrary.JAX,
        device=Device.CENTRAL_PROCESSOR,
        floating_point_type=FloatingPointType.FLOAT64,
        edge_representation=EdgeRepresentation.BLOCK,
    )
    with jax.enable_x64(True):
        learner = method.learner(
            root=setting.placed(circuit=method.random_circuit(dataset=dataset)).root,
            setting=setting,
        )

    assert (
        learner.batches_per_update,
        learner.step_size,
        learner.step_size_scaling,
        learner.statistics_momentum,
    ) == (
        method.batches_per_update,
        method.step_size,
        method.step_size_scaling,
        method.statistics_momentum,
    )


# %% learning


def test_tensorized_expectation_maximization_learns_what_the_host_one_learns(dataset):
    """
    Two epochs of full-batch expectation maximization with jax in double precision give
    every row the log-likelihood that two iterations on the host give it.
    """
    method = RandomTensorizedSumProductNetworkByExpectationMaximization()
    context = TrainingContext(
        convergence=Convergence(maximum_epochs=2, patience=2),
        memory_budget_bytes=2**30,
    )
    jax_setting = ComputationSetting(
        array_library=ArrayLibrary.JAX,
        device=Device.CENTRAL_PROCESSOR,
        floating_point_type=FloatingPointType.FLOAT64,
        edge_representation=EdgeRepresentation.BLOCK,
    )
    rows = dataset.encoded(frame=dataset.train)
    with jax.enable_x64(True):
        tensorized = method.learn(
            dataset=dataset, setting=jax_setting, context=context
        ).circuit
        tensorized_log_likelihoods = np.asarray(
            tensorized.log_likelihood(events=jax_setting.asarray(rows=rows))
        )
    host = method.learn(
        dataset=dataset, setting=ComputationSetting.host(), context=context
    ).circuit

    np.testing.assert_allclose(
        tensorized_log_likelihoods, host.log_likelihood(events=rows), rtol=1e-8
    )
