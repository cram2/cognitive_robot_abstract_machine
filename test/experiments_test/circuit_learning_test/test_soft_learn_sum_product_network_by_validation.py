"""
Tests of the learning method of the circuit learning benchmark that runs SoftLearn of
:cite:`ghandi2024soft` with the hyperparameters of the best validation score.
"""

from __future__ import annotations

# %% imports
import numpy as np
import pytest

from experiments.circuit_learning.methods import (
    BenchmarkMethods,
    LearningMethod,
    SoftLearnSumProductNetworkByValidation,
    TrainingContext,
)
from experiments.circuit_learning.settings import ComputationSetting
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    Convergence,
)
from krrood.probabilistic_models.learning.structure.soft_learn_sum_product_network.soft_learn_sum_product_network import (
    WeightedExpectationMaximization,
    WeightedKMeans,
)


@pytest.fixture
def small_grid() -> SoftLearnSumProductNetworkByValidation:
    """
    Both soft clusterings and two significance levels.
    """
    return SoftLearnSumProductNetworkByValidation(
        clusterings=(WeightedExpectationMaximization(), WeightedKMeans()),
        significance_levels=(0.01, 0.0001),
    )


# %% registration


def test_the_grid_has_one_learner_per_clustering_and_significance_level(
    dataset, small_grid
):
    """
    Every combination of a soft clustering and a significance level is a candidate, and
    every candidate's leaves are smoothed by the method's pseudocount.
    """
    learners = small_grid.candidates(dataset=dataset)

    assert sorted(
        (type(learner.clustering).__name__, learner.dependence_test.significance_level)
        for learner in learners
    ) == sorted(
        (type(clustering).__name__, level)
        for clustering in small_grid.clusterings
        for level in small_grid.significance_levels
    )
    assert {learner.discrete_leaf_fitting.pseudocount for learner in learners} == {
        small_grid.pseudocount
    }


def test_the_benchmark_lists_soft_learn():
    """
    The benchmark finds the method by its name.
    """
    method = BenchmarkMethods().find(name=LearningMethod.SOFT_LEARN_SUM_PRODUCT_NETWORK)

    assert isinstance(method, SoftLearnSumProductNetworkByValidation)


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
