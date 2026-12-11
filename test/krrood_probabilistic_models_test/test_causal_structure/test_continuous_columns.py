"""
Tests for learning from continuous columns: Fisher's z, the kernel tests and the
Bayesian information criterion.
"""

from __future__ import annotations

import random

import pytest
from causallearn.search.PermutationBased.GRaSP import grasp
from causallearn.search.ScoreBased.GES import ges
from krrood.random_events.variable import Continuous

from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
)
from krrood.probabilistic_models.causal_structure.exceptions import NonNumericColumns
from krrood.probabilistic_models.causal_structure.ancestral_graph import AncestralGraph
from krrood.probabilistic_models.causal_structure.graph import GraphEdge
from krrood.probabilistic_models.causal_structure.learning import (
    BestOrderScoreSearchStructureLearner,
    ConditionalIndependenceTest,
    FastCausalInferenceStructureLearner,
    GraphScore,
    GreedyEquivalenceSearchStructureLearner,
    GreedyRelaxationsOfTheSparsestPermutationStructureLearner,
    PeterClarkStructureLearner,
    ScoreBasedStructureLearner,
)

from .structural_causal_models import (
    linear_gaussian_collider,
    linear_gaussian_fork,
    nonlinear_collider,
)
from .test_fast_causal_inference import marks_of
from .test_learning import graph_of

# %% tests of independence on numbers


def directed_pairs(graph) -> set[tuple[str, str]]:
    """
    :return: Each directed edge of the graph as its parent's and child's names.
    """
    return {
        (edge.parent.name, edge.child.name)
        for edge in graph.edges()
        if edge.is_directed
    }


def test_fisher_z_recovers_the_linear_gaussian_collider():
    graph = graph_of(
        linear_gaussian_collider(),
        PeterClarkStructureLearner(
            independence_test=ConditionalIndependenceTest.FISHER_Z
        ),
        variable_type=Continuous,
    )

    assert directed_pairs(graph) == {("A", "C"), ("B", "C")}


def test_fisher_z_with_tiers_recovers_the_linear_gaussian_fork():
    graph = graph_of(
        linear_gaussian_fork(),
        PeterClarkStructureLearner(
            independence_test=ConditionalIndependenceTest.FISHER_Z
        ),
        DomainCausalKnowledge(tiers=[["S"], ["X", "Y"]]),
        variable_type=Continuous,
    )

    source = graph.node(name="S")
    assert set(graph.edges()) == {
        GraphEdge.directed_edge(parent=source, child=graph.node(name="X")),
        GraphEdge.directed_edge(parent=source, child=graph.node(name="Y")),
    }


@pytest.mark.parametrize(
    "independence_test",
    [ConditionalIndependenceTest.KERNEL, ConditionalIndependenceTest.RANDOMIZED_KERNEL],
)
def test_the_kernel_tests_recover_a_nonlinear_collider(
    independence_test: ConditionalIndependenceTest,
):
    graph = graph_of(
        nonlinear_collider(),
        PeterClarkStructureLearner(independence_test=independence_test),
        variable_type=Continuous,
    )

    assert directed_pairs(graph) == {("A", "C"), ("B", "C")}


def test_fisher_z_fast_causal_inference_finds_the_linear_gaussian_collider():
    graph = graph_of(
        linear_gaussian_collider(),
        FastCausalInferenceStructureLearner(
            independence_test=ConditionalIndependenceTest.FISHER_Z
        ),
        variable_type=Continuous,
    )
    first, second, collider = (graph.node(name=name) for name in "ABC")

    assert marks_of(graph) == marks_of(
        AncestralGraph.from_edges(
            nodes=[first, second, collider],
            edges=[
                GraphEdge.partially_directed_edge(circle_end=first, arrow_end=collider),
                GraphEdge.partially_directed_edge(
                    circle_end=second, arrow_end=collider
                ),
            ],
        )
    )


def test_a_column_without_numbers_is_refused():
    rows = linear_gaussian_collider().assign(C=lambda rows: rows["C"].astype(str))

    with pytest.raises(NonNumericColumns):
        graph_of(
            rows,
            PeterClarkStructureLearner(
                independence_test=ConditionalIndependenceTest.FISHER_Z
            ),
        )


# %% the Bayesian information criterion


def test_bic_greedy_equivalence_search_matches_causal_learns_with_schwarzs_penalty():
    rows = linear_gaussian_collider()
    learner = GreedyEquivalenceSearchStructureLearner(
        score=GraphScore.BAYESIAN_INFORMATION_CRITERION
    )
    graph = graph_of(rows, learner, variable_type=Continuous)
    expected = ges(
        learner.encode(columns=rows),
        GraphScore.BAYESIAN_INFORMATION_CRITERION,
        node_names=list(rows.columns),
        parameters={"lambda_value": 0.5},
    )["G"]

    assert graph.to_causal_learn_graph().graph.tolist() == expected.graph.tolist()


@pytest.mark.parametrize(
    "learner",
    [
        GreedyRelaxationsOfTheSparsestPermutationStructureLearner(
            score=GraphScore.BAYESIAN_INFORMATION_CRITERION
        ),
        BestOrderScoreSearchStructureLearner(
            score=GraphScore.BAYESIAN_INFORMATION_CRITERION
        ),
    ],
    ids=["GRaSP", "BOSS"],
)
def test_the_order_searches_recover_the_linear_gaussian_collider_by_bic(
    learner: ScoreBasedStructureLearner,
):
    graph = graph_of(linear_gaussian_collider(), learner, variable_type=Continuous)

    assert directed_pairs(graph) == {("A", "C"), ("B", "C")}


def test_bic_greedy_relaxations_match_causal_learns_with_the_learners_penalty():
    rows = linear_gaussian_collider()
    learner = GreedyRelaxationsOfTheSparsestPermutationStructureLearner(
        score=GraphScore.BAYESIAN_INFORMATION_CRITERION
    )
    graph = graph_of(rows, learner, variable_type=Continuous)
    random.seed(learner.seed)
    expected = grasp(
        learner.encode(columns=rows),
        score_func=GraphScore.BAYESIAN_INFORMATION_CRITERION,
        depth=learner.maximum_tuck_depth,
        parameters=learner.score_parameters,
        verbose=False,
        node_names=list(rows.columns),
    )

    assert graph.to_causal_learn_graph().graph.tolist() == expected.graph.tolist()
