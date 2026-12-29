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
    SweptSignificanceLevel,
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


# %% learners on numbers


def dataset_of(
    *, mechanism: Mechanism, sample_count: int = 250
) -> DatasetSpecification:
    """
    :return: A dataset of six nodes, none hidden, drawn by the mechanism.
    """
    return DatasetSpecification(
        mechanism=mechanism,
        node_count=6,
        hidden_count=0,
        sample_count=sample_count,
        seed_sequence=ComparableSeedSequence(entropy=(0,)),
    )


@pytest.mark.parametrize(
    "learner, mechanism, holds",
    [
        (BenchmarkLearner.PETER_CLARK_FISHER_Z, Mechanism.LINEAR_GAUSSIAN, True),
        (BenchmarkLearner.PETER_CLARK_FISHER_Z, Mechanism.NONLINEAR_ADDITIVE, False),
        (BenchmarkLearner.PETER_CLARK_FISHER_Z, Mechanism.NOISY_OR, False),
        (
            BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_INFORMATION_CRITERION,
            Mechanism.LINEAR_NON_GAUSSIAN,
            False,
        ),
        (BenchmarkLearner.PETER_CLARK_KERNEL, Mechanism.NONLINEAR_ADDITIVE, True),
        (
            BenchmarkLearner.PETER_CLARK_RANDOMIZED_KERNEL,
            Mechanism.LINEAR_NON_GAUSSIAN,
            True,
        ),
        (BenchmarkLearner.PETER_CLARK_KERNEL, Mechanism.CATEGORICAL, False),
        (
            BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_GENERALIZED_SCORE,
            Mechanism.NONLINEAR_ADDITIVE,
            True,
        ),
        (
            BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_GENERALIZED_SCORE,
            Mechanism.NOISY_OR,
            False,
        ),
    ],
)
def test_learners_on_numbers_assume_the_mechanisms_their_test_or_score_covers(
    learner: BenchmarkLearner, mechanism: Mechanism, holds: bool
):
    assert (
        learner.assumptions_hold(specification=dataset_of(mechanism=mechanism)) is holds
    )


@pytest.mark.parametrize(
    "mechanism, runs", [(Mechanism.NOISY_OR, False), (Mechanism.LINEAR_GAUSSIAN, True)]
)
@pytest.mark.parametrize(
    "learner",
    [
        BenchmarkLearner.PETER_CLARK_FISHER_Z,
        BenchmarkLearner.FAST_CAUSAL_INFERENCE_RANDOMIZED_KERNEL,
        BenchmarkLearner.BEST_ORDER_SCORE_SEARCH_INFORMATION_CRITERION,
    ],
)
def test_learners_on_numbers_run_only_on_continuous_columns(
    learner: BenchmarkLearner, mechanism: Mechanism, runs: bool
):
    assert learner.supports(specification=dataset_of(mechanism=mechanism)) is runs


@pytest.mark.parametrize("extra_rows, runs", [(0, True), (1, False)])
@pytest.mark.parametrize(
    "learner",
    [
        BenchmarkLearner.PETER_CLARK_KERNEL,
        BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_GENERALIZED_SCORE,
    ],
)
def test_a_learner_of_cubic_cost_runs_on_at_most_its_maximum_rows(
    learner: BenchmarkLearner, extra_rows: int, runs: bool
):
    specification = dataset_of(
        mechanism=Mechanism.NONLINEAR_ADDITIVE,
        sample_count=learner.maximum_rows + extra_rows,
    )

    assert learner.supports(specification=specification) is runs


def test_the_exact_search_assumes_only_linear_gaussian_columns():
    assert {
        mechanism
        for mechanism in Mechanism
        if BenchmarkLearner.EXACT_SEARCH_INFORMATION_CRITERION.assumptions_hold(
            specification=dataset_of(mechanism=mechanism, sample_count=1000)
        )
    } == {Mechanism.LINEAR_GAUSSIAN}


def test_changing_distribution_runs_and_holds_only_with_regimes():
    pooled, regimes = (
        DatasetSpecification(
            mechanism=Mechanism.NOISY_OR,
            node_count=6,
            hidden_count=0,
            sample_count=1000,
            seed_sequence=ComparableSeedSequence(entropy=(0,)),
            regime_count=regime_count,
        )
        for regime_count in (1, 3)
    )
    learner = BenchmarkLearner.CHANGING_DISTRIBUTION_G_SQUARED

    assert (
        learner.supports(specification=pooled),
        learner.assumptions_hold(specification=regimes),
        BenchmarkLearner.PETER_CLARK_G_SQUARED.assumptions_hold(specification=regimes),
    ) == (False, True, False)


def test_the_sparse_mechanism_shift_takes_the_regime_and_runs_only_with_regimes():
    pooled, regimes = (
        DatasetSpecification(
            mechanism=Mechanism.CATEGORICAL,
            node_count=6,
            hidden_count=0,
            sample_count=1000,
            seed_sequence=ComparableSeedSequence(entropy=(0,)),
            regime_count=regime_count,
        )
        for regime_count in (1, 3)
    )
    learner = BenchmarkLearner.SPARSE_MECHANISM_SHIFT_G_SQUARED

    assert (
        learner.takes_context,
        learner.supports(specification=pooled),
        learner.assumptions_hold(specification=regimes),
    ) == (True, False, True)


def test_direct_lingams_assumptions_hold_only_for_linear_non_gaussian_columns():
    specifications = [
        DatasetSpecification(
            mechanism=mechanism,
            node_count=6,
            hidden_count=0,
            sample_count=1000,
            seed_sequence=ComparableSeedSequence(entropy=(0,)),
        )
        for mechanism in Mechanism
    ]

    assert {
        specification.mechanism
        for specification in specifications
        if BenchmarkLearner.DIRECT_LINEAR_NON_GAUSSIAN.assumptions_hold(
            specification=specification
        )
    } == {Mechanism.LINEAR_NON_GAUSSIAN}


@pytest.mark.parametrize(
    "learner",
    [
        BenchmarkLearner.REPETITIVE_CAUSAL_DISCOVERY,
        BenchmarkLearner.REPETITIVE_CAUSAL_DISCOVERY_WITHOUT_NORMALITY_TEST,
    ],
)
def test_repetitive_causal_discoverys_assumptions_hold_with_hidden_causes_on_linear_non_gaussian_columns(
    learner: BenchmarkLearner,
):
    specifications = [
        DatasetSpecification(
            mechanism=mechanism,
            node_count=6,
            hidden_count=hidden_count,
            sample_count=1000,
            seed_sequence=ComparableSeedSequence(entropy=(0,)),
        )
        for mechanism in Mechanism
        for hidden_count in (0, 2)
    ]

    assert {
        (specification.mechanism, specification.hidden_count)
        for specification in specifications
        if learner.assumptions_hold(specification=specification)
    } == {(Mechanism.LINEAR_NON_GAUSSIAN, 0), (Mechanism.LINEAR_NON_GAUSSIAN, 2)}


def test_cam_uvs_assumptions_hold_with_hidden_causes_on_nonlinear_additive_columns():
    learner = BenchmarkLearner.CAUSAL_ADDITIVE_MODEL_WITH_UNOBSERVED_VARIABLES
    specifications = [
        DatasetSpecification(
            mechanism=mechanism,
            node_count=6,
            hidden_count=hidden_count,
            sample_count=1000,
            seed_sequence=ComparableSeedSequence(entropy=(0,)),
        )
        for mechanism in Mechanism
        for hidden_count in (0, 2)
    ]

    assert {
        (specification.mechanism, specification.hidden_count)
        for specification in specifications
        if learner.assumptions_hold(specification=specification)
    } == {(Mechanism.NONLINEAR_ADDITIVE, 0), (Mechanism.NONLINEAR_ADDITIVE, 2)}


@pytest.mark.parametrize(
    "learner, holds",
    [
        (BenchmarkLearner.DETERMINISM_AWARE_GREEDY_EQUIVALENCE_SEARCH, True),
        (BenchmarkLearner.GREEDY_EQUIVALENCE_SEARCH_INFORMATION_CRITERION, False),
        (BenchmarkLearner.PETER_CLARK_FISHER_Z, False),
    ],
)
def test_only_determinism_aware_search_assumes_deterministic_nodes_may_exist(
    learner: BenchmarkLearner, holds: bool
):
    specification = DatasetSpecification(
        mechanism=Mechanism.LINEAR_GAUSSIAN,
        node_count=6,
        hidden_count=0,
        sample_count=1000,
        seed_sequence=ComparableSeedSequence(entropy=(0,)),
        deterministic_count=1,
    )

    assert learner.assumptions_hold(specification=specification) is holds


@pytest.mark.parametrize(
    "learner, significance_level",
    [
        (BenchmarkLearner.PETER_CLARK_G_SQUARED_STRICT, SweptSignificanceLevel.STRICT),
        (
            BenchmarkLearner.PETER_CLARK_G_SQUARED_LENIENT,
            SweptSignificanceLevel.LENIENT,
        ),
        (BenchmarkLearner.PETER_CLARK_FISHER_Z_STRICT, SweptSignificanceLevel.STRICT),
        (BenchmarkLearner.PETER_CLARK_FISHER_Z_LENIENT, SweptSignificanceLevel.LENIENT),
    ],
)
def test_the_swept_peter_clark_configurations_test_at_their_own_level(
    learner: BenchmarkLearner, significance_level: SweptSignificanceLevel
):
    assert learner.learner().significance_level == significance_level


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
