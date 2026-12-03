"""
Tests for the benchmark's learner configurations and its paired tests.
"""

from __future__ import annotations

import numpy as np
import pytest

from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence

from experiments.causal_structure_learning.datasets import (
    DatasetSpecification,
    Mechanism,
)
from experiments.causal_structure_learning.learners import (
    BenchmarkLearner,
    KnowledgeCondition,
)
from experiments.causal_structure_learning.statistics import PairedTests

# %% where the assumptions hold


@pytest.mark.parametrize(
    "mechanism, hidden_count, holds",
    [
        (Mechanism.NOISY_OR, 0, True),
        (Mechanism.CATEGORICAL, 0, True),
        (Mechanism.NOISY_OR, 1, False),
        (Mechanism.LINEAR_GAUSSIAN, 0, False),
    ],
)
@pytest.mark.parametrize(
    "learner",
    [
        BenchmarkLearner.PETER_CLARK_G_SQUARED,
        BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_BAYESIAN_DIRICHLET,
    ],
)
def test_discrete_learners_assume_discrete_columns_and_no_hidden_cause(
    learner: BenchmarkLearner, mechanism: Mechanism, hidden_count: int, holds: bool
):
    specification = DatasetSpecification(
        mechanism=mechanism,
        node_count=6,
        hidden_count=hidden_count,
        sample_count=250,
        seed_sequence=ComparableSeedSequence(entropy=(0,)),
    )

    assert learner.assumptions_hold(specification=specification) is holds


@pytest.mark.parametrize(
    "mechanism, hidden_count, holds",
    [
        (Mechanism.NOISY_OR, 0, True),
        (Mechanism.NOISY_OR, 2, True),
        (Mechanism.LINEAR_GAUSSIAN, 1, False),
    ],
)
def test_fast_causal_inference_allows_hidden_causes(
    mechanism: Mechanism, hidden_count: int, holds: bool
):
    specification = DatasetSpecification(
        mechanism=mechanism,
        node_count=6,
        hidden_count=hidden_count,
        sample_count=250,
        seed_sequence=ComparableSeedSequence(entropy=(0,)),
    )

    assert (
        BenchmarkLearner.FAST_CAUSAL_INFERENCE_G_SQUARED.assumptions_hold(
            specification=specification
        )
        is holds
    )


def test_fast_causal_inference_runs_only_without_tiers():
    assert BenchmarkLearner.FAST_CAUSAL_INFERENCE_G_SQUARED.conditions() == [
        KnowledgeCondition.NONE
    ]


# %% paired tests


def test_wilcoxon_reproduces_scipys_worked_example():
    differences = np.array([6, 8, 14, 16, 23, 24, 28, 29, 41, -48, 49, 56, 60, -67, 75])

    result = PairedTests.wilcoxon(first=differences, second=np.zeros(15))

    assert (result.statistic, result.p_value) == pytest.approx((24.0, 0.041259765625))


def test_friedman_reproduces_scipys_worked_example():
    measurements = np.random.default_rng(seed=18).random((6, 10))

    result = PairedTests.friedman(measurements=measurements)

    assert (result.statistic, result.p_value) == pytest.approx(
        (11.428571428571416, 0.043514520866727614)
    )


def test_holm_multiplies_each_p_value_by_its_rank_and_keeps_the_order():
    assert PairedTests.holm_adjusted(p_values=[0.01, 0.04, 0.03]) == pytest.approx(
        [0.03, 0.06, 0.06]
    )
