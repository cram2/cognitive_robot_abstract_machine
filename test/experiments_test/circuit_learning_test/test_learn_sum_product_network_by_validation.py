"""
Tests of the learning method of the circuit learning benchmark that runs LearnSPN with
the hyperparameters of the best validation log-likelihood.
"""

from __future__ import annotations

# %% imports
import numpy as np
import pytest

from experiments.circuit_learning.methods import (
    BenchmarkMethods,
    LearnSumProductNetworkByValidation,
    LearningMethod,
    TrainingContext,
)
from experiments.circuit_learning.settings import ComputationSetting
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    Convergence,
)


@pytest.fixture
def small_grid() -> LearnSumProductNetworkByValidation:
    """
    Two cluster penalties far apart and one significance level.
    """
    return LearnSumProductNetworkByValidation(
        cluster_penalties=(0.2, 50.0), significance_levels=(0.0015,)
    )


# %% registration


def test_the_grid_has_one_learner_per_penalty_and_significance_level(
    dataset, small_grid
):
    """
    Every combination of a penalty and a significance level is a candidate.
    """
    learners = small_grid.candidates(dataset=dataset)

    assert [
        (learner.clustering.cluster_penalty, learner.significance_level)
        for learner in learners
    ] == [
        (penalty, level)
        for penalty in small_grid.cluster_penalties
        for level in small_grid.significance_levels
    ]


def test_the_benchmark_lists_learn_sum_product_network():
    """
    The benchmark finds the method by its name.
    """
    method = BenchmarkMethods().find(name=LearningMethod.LEARN_SUM_PRODUCT_NETWORK)

    assert isinstance(method, LearnSumProductNetworkByValidation)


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
