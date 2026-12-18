"""
Tests of the learning method of the circuit learning benchmark that runs mixed sum
product networks of :cite:`molina2018mixed` with the threshold of the best validation
score.
"""

from __future__ import annotations

# %% imports
import numpy as np
import pytest

from experiments.circuit_learning.methods import (
    BenchmarkMethods,
    LearningMethod,
    MixedSumProductNetworkByValidation,
    TrainingContext,
)
from experiments.circuit_learning.settings import ComputationSetting
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    Convergence,
)


@pytest.fixture
def small_grid() -> MixedSumProductNetworkByValidation:
    """
    Two thresholds of the coefficient, with few rows needed to split variables.
    """
    return MixedSumProductNetworkByValidation(
        dependence_thresholds=(0.1, 0.5), minimum_rows=20
    )


# %% registration


def test_the_grid_has_one_learner_per_threshold(dataset, small_grid):
    """
    Every threshold is a candidate, each with the method's minimum of rows.
    """
    learners = small_grid.candidates(dataset=dataset)

    assert sorted(learner.dependence_test.threshold for learner in learners) == sorted(
        small_grid.dependence_thresholds
    )
    assert {learner.minimum_rows for learner in learners} == {small_grid.minimum_rows}


def test_the_benchmark_lists_mixed_sum_product_networks():
    """
    The benchmark finds the method by its name.
    """
    method = BenchmarkMethods().find(name=LearningMethod.MIXED_SUM_PRODUCT_NETWORK)

    assert isinstance(method, MixedSumProductNetworkByValidation)


# %% learning


def test_learning_keeps_the_circuit_of_the_best_validation_likelihood(
    dataset, small_grid
):
    """
    The learned circuit is the grid's circuit that gives the validation rows the highest
    mean log-likelihood.
    """
    setting = ComputationSetting.host()
    rows = dataset.encoded(frame=dataset.train)
    validation_rows = dataset.encoded(frame=dataset.validation)
    validation_logarithmic_likelihoods = [
        learner.build_circuit(data=rows).log_likelihood(events=validation_rows).mean()
        for learner in small_grid.candidates(dataset=dataset)
    ]

    learned = small_grid.learn(
        dataset=dataset,
        setting=setting,
        context=TrainingContext(
            convergence=Convergence(maximum_epochs=1, patience=1),
            memory_budget_bytes=2**30,
        ),
    )

    assert np.asarray(
        learned.circuit.log_likelihood(events=setting.asarray(rows=validation_rows))
    ).mean() == pytest.approx(max(validation_logarithmic_likelihoods))
