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
    LearnSPNByValidation,
    LearningMethod,
    TrainingContext,
)
from experiments.circuit_learning.settings import ComputationSetting
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    Convergence,
)
from krrood.probabilistic_models.learning.structure.learn_spn.learn_spn import (
    HardIncrementalExpectationMaximization,
    LearnSPN,
)


@pytest.fixture
def small_grid() -> LearnSPNByValidation:
    """
    Two cluster penalties far apart and one significance level.
    """
    return LearnSPNByValidation(
        cluster_penalties=(0.2, 50.0), significance_levels=(0.0015,)
    )


# %% registration


def test_the_benchmark_lists_learn_spn():
    """
    The benchmark finds the method by its name.
    """
    method = BenchmarkMethods().find(name=LearningMethod.LEARN_SPN)

    assert isinstance(method, LearnSPNByValidation)


# %% learning


def test_learning_keeps_the_circuit_of_the_best_validation_log_likelihood(
    dataset, small_grid
):
    """
    The learned circuit is the grid's circuit that gives the validation rows the highest
    mean log-likelihood.
    """
    setting = ComputationSetting.host()
    rows = dataset.encoded(frame=dataset.train)
    validation_rows = dataset.encoded(frame=dataset.validation)
    validation_log_likelihoods = [
        LearnSPN(
            variables=dataset.variables,
            significance_level=significance_level,
            clustering=HardIncrementalExpectationMaximization(
                cluster_penalty=cluster_penalty
            ),
            seed=small_grid.seed,
        )
        .build_circuit(data=rows)
        .log_likelihood(events=validation_rows)
        .mean()
        for cluster_penalty in small_grid.cluster_penalties
        for significance_level in small_grid.significance_levels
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
    ).mean() == pytest.approx(max(validation_log_likelihoods))
