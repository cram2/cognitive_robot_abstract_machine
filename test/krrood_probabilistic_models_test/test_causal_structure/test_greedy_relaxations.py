"""
Tests for greedy relaxations of the sparsest permutation, and for a graph a score-based
search found that breaks the required or forbidden edges.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DeterministicCopy,
    DomainCausalKnowledge,
    KnownEdge,
)
from krrood.probabilistic_models.causal_structure.exceptions import (
    EdgeConstraintViolationKind,
    LearnedGraphViolatesEdgeConstraints,
    TooFewVariablesToScore,
)
from krrood.probabilistic_models.causal_structure.graph import GraphEdge
from krrood.probabilistic_models.causal_structure.identification import (
    AdjustmentSelector,
    AdjustmentSet,
    IdentifiedEffect,
)
from krrood.probabilistic_models.causal_structure.learning import (
    BestOrderScoreSearchStructureLearner,
    GreedyEquivalenceSearchStructureLearner,
    GreedyRelaxationsOfTheSparsestPermutationStructureLearner,
    ScoreBasedStructureLearner,
)

from .structural_causal_models import chain_with_a_copy, collider, season_fork
from .test_learning import graph_of

# %% learning


def test_the_collider_is_recovered():
    graph = graph_of(
        collider(), GreedyRelaxationsOfTheSparsestPermutationStructureLearner()
    )

    a, b, c = (graph.node(name=name) for name in "ABC")
    assert set(graph.edges()) == {
        GraphEdge.directed_edge(parent=a, child=c),
        GraphEdge.directed_edge(parent=b, child=c),
    }


def test_the_fork_with_tiers_is_recovered():
    graph = graph_of(
        season_fork(),
        GreedyRelaxationsOfTheSparsestPermutationStructureLearner(),
        DomainCausalKnowledge(
            tiers=[["season"], ["ice_cream_sales", "drowning_incidents"]]
        ),
    )

    season = graph.node(name="season")
    assert set(graph.edges()) == {
        GraphEdge.directed_edge(
            parent=season, child=graph.node(name="ice_cream_sales")
        ),
        GraphEdge.directed_edge(
            parent=season, child=graph.node(name="drowning_incidents")
        ),
    }


def test_one_seed_learns_one_graph():
    rows = pd.DataFrame(
        np.random.default_rng(3).integers(0, 3, (400, 5)),
        columns=[f"V{index}" for index in range(5)],
    )
    learner = GreedyRelaxationsOfTheSparsestPermutationStructureLearner(seed=4)

    assert set(graph_of(rows, learner).edges()) == set(graph_of(rows, learner).edges())


def test_two_variables_are_too_few_to_score():
    with pytest.raises(TooFewVariablesToScore):
        graph_of(
            season_fork()[["season", "ice_cream_sales"]],
            GreedyRelaxationsOfTheSparsestPermutationStructureLearner(),
        )


def test_a_deterministic_copy_is_restored_as_a_child():
    graph = graph_of(
        chain_with_a_copy().assign(E=lambda rows: rows["A"] ^ 1 | rows["B"]),
        GreedyRelaxationsOfTheSparsestPermutationStructureLearner(),
        DomainCausalKnowledge(
            deterministic_copies=[DeterministicCopy(copy="D", source="B")]
        ),
    )

    assert (
        GraphEdge.directed_edge(parent=graph.node(name="B"), child=graph.node(name="D"))
        in graph.edges()
    )


def test_the_learned_fork_supplies_the_confounder():
    rows = season_fork()
    graph = graph_of(
        rows,
        GreedyRelaxationsOfTheSparsestPermutationStructureLearner(),
        DomainCausalKnowledge(
            tiers=[["season"], ["ice_cream_sales", "drowning_incidents"]]
        ),
    )

    identification = AdjustmentSelector(graph=graph).identify(
        cause=graph.node(name="ice_cream_sales"),
        effect=graph.node(name="drowning_incidents"),
        eligible={graph.node(name="season")},
        training_rows=rows,
    )

    assert identification == IdentifiedEffect(
        adjustment=AdjustmentSet(nodes=frozenset({graph.node(name="season")}))
    )


# %% a found graph that breaks the required or forbidden edges


@pytest.fixture(
    params=[
        GreedyEquivalenceSearchStructureLearner,
        GreedyRelaxationsOfTheSparsestPermutationStructureLearner,
        BestOrderScoreSearchStructureLearner,
    ]
)
def score_based_learner(request: pytest.FixtureRequest) -> ScoreBasedStructureLearner:
    """
    :return: Each learner that applies the required and forbidden edges after its
        search.
    """
    return request.param()


@pytest.mark.parametrize(
    "domain_knowledge, kind",
    [
        (
            DomainCausalKnowledge(tiers=[["C"], ["A", "B"]]),
            EdgeConstraintViolationKind.FORBIDDEN_DIRECTION,
        ),
        (
            DomainCausalKnowledge(required_edges=[KnownEdge(parent="A", child="B")]),
            EdgeConstraintViolationKind.REQUIRED_EDGE_MISSING,
        ),
        (
            DomainCausalKnowledge(
                forbidden_edges=[
                    KnownEdge(parent="A", child="C"),
                    KnownEdge(parent="C", child="A"),
                ]
            ),
            EdgeConstraintViolationKind.ADJACENCY_FORBIDDEN_BOTH_WAYS,
        ),
    ],
    ids=["compelled_edge_against_tiers", "required_edge_absent", "forbidden_both_ways"],
)
def test_a_found_collider_that_breaks_the_edge_constraints_raises(
    score_based_learner: ScoreBasedStructureLearner,
    domain_knowledge: DomainCausalKnowledge,
    kind: EdgeConstraintViolationKind,
):
    with pytest.raises(LearnedGraphViolatesEdgeConstraints) as raised:
        graph_of(collider(), score_based_learner, domain_knowledge)

    assert kind in {violation.kind for violation in raised.value.violations}
