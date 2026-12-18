"""
Tests for determinism-aware greedy equivalence search.
"""

from __future__ import annotations

import pytest
from krrood.random_events.variable import Continuous

from krrood.probabilistic_models.causal_structure.exceptions import UnsupportedScore
from krrood.probabilistic_models.causal_structure.learning import (
    BestOrderScoreSearchStructureLearner,
    DeterminismAwareGreedyEquivalenceSearchStructureLearner,
    GraphScore,
    GreedyRelaxationsOfTheSparsestPermutationStructureLearner,
    PermutationBasedStructureLearner,
)

from .structural_causal_models import linear_deterministic_collider
from .test_learning import graph_of

# %% what it learns


def test_the_variables_of_a_deterministic_relation_stay_adjacent():
    """
    C is the sum of A and B without noise, so each of the three is determined by the
    other two; the search keeps every edge among them, and finds C's child D.
    """
    graph = graph_of(
        linear_deterministic_collider(),
        DeterminismAwareGreedyEquivalenceSearchStructureLearner(),
        variable_type=Continuous,
    )

    assert {
        frozenset((edge.first.name, edge.second.name)) for edge in graph.edges()
    } == {
        frozenset("AB"),
        frozenset("AC"),
        frozenset("BC"),
        frozenset("CD"),
    }


# %% the scores the searches causal-learn runs take


@pytest.mark.parametrize(
    "score",
    [
        GraphScore.GENERALIZED_CROSS_VALIDATED_LIKELIHOOD,
        GraphScore.BAYESIAN_DIRICHLET_EQUIVALENT_UNIFORM,
        GraphScore.BAYESIAN_INFORMATION_CRITERION,
    ],
    ids=["generalized", "BDeu", "BIC"],
)
def test_it_takes_only_the_determinism_aware_score(score: GraphScore):
    with pytest.raises(UnsupportedScore):
        DeterminismAwareGreedyEquivalenceSearchStructureLearner(score=score)


@pytest.mark.parametrize(
    "learner_type",
    [
        GreedyRelaxationsOfTheSparsestPermutationStructureLearner,
        BestOrderScoreSearchStructureLearner,
    ],
    ids=["GRaSP", "BOSS"],
)
def test_the_order_searches_refuse_the_determinism_aware_score(
    learner_type: type[PermutationBasedStructureLearner],
):
    with pytest.raises(UnsupportedScore):
        learner_type(score=GraphScore.DETERMINISM_AWARE_BAYESIAN_INFORMATION_CRITERION)
