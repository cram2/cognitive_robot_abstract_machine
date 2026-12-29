"""
Tests for the generalized score and for learning by it, on a nonlinear collider
A → C ← B.
"""

from __future__ import annotations

import numpy as np
import pytest
from krrood.random_events.variable import Continuous

from krrood.probabilistic_models.causal_structure.exceptions import UnsupportedScore
from krrood.probabilistic_models.causal_structure.generalized_score import (
    GeneralizedScore,
)
from krrood.probabilistic_models.causal_structure.graph import GraphEdge
from krrood.probabilistic_models.causal_structure.learning import (
    BestOrderScoreSearchStructureLearner,
    GraphScore,
    GreedyEquivalenceSearchStructureLearner,
    GreedyRelaxationsOfTheSparsestPermutationStructureLearner,
    PermutationBasedStructureLearner,
)

from .structural_causal_models import nonlinear_collider
from .test_learning import graph_of

# %% the score of one column given its parents


@pytest.fixture
def columns() -> np.ndarray:
    """
    The collider's columns A, B and C, scaled as the learner scales them.
    """
    return GreedyEquivalenceSearchStructureLearner(
        score=GraphScore.GENERALIZED_CROSS_VALIDATED_LIKELIHOOD
    ).encode(columns=nonlinear_collider())


def test_a_cause_raises_the_score_and_an_unrelated_column_lowers_it(
    columns: np.ndarray,
):
    score = GeneralizedScore()

    assert (
        score.local_score(columns, 2, [0]) > score.local_score(columns, 2, []),
        score.local_score(columns, 0, [1]) < score.local_score(columns, 0, []),
    ) == (True, True)


def test_the_second_cause_of_a_collider_raises_the_score(columns: np.ndarray):
    score = GeneralizedScore()

    assert score.local_score(columns, 2, [0, 1]) > score.local_score(columns, 2, [0])


# %% learning by it


def test_greedy_equivalence_search_by_it_orients_the_collider():
    graph = graph_of(
        nonlinear_collider(),
        GreedyEquivalenceSearchStructureLearner(
            score=GraphScore.GENERALIZED_CROSS_VALIDATED_LIKELIHOOD
        ),
        variable_type=Continuous,
    )

    a, b, c = (graph.node(name=name) for name in "ABC")
    assert set(graph.edges()) == {
        GraphEdge.directed_edge(parent=a, child=c),
        GraphEdge.directed_edge(parent=b, child=c),
    }


@pytest.mark.parametrize(
    "learner_type",
    [
        GreedyRelaxationsOfTheSparsestPermutationStructureLearner,
        BestOrderScoreSearchStructureLearner,
    ],
    ids=["GRaSP", "BOSS"],
)
def test_the_order_searches_refuse_it(
    learner_type: type[PermutationBasedStructureLearner],
):
    with pytest.raises(UnsupportedScore):
        learner_type(score=GraphScore.GENERALIZED_CROSS_VALIDATED_LIKELIHOOD)
