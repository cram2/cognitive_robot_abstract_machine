"""
Tests for what the benchmark measures: graph scores, identification outcomes and the
interventional error of the estimated effects.
"""

from __future__ import annotations

import numpy as np
import pytest

from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
)
from krrood.probabilistic_models.causal_structure.graph import CausalGraph, GraphEdge
from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)
from krrood.probabilistic_models.causal_structure.identification import (
    AdjustmentSet,
    IdentifiedEffect,
    Identification,
    PartiallyIdentifiedEffect,
    UnidentifiedEffect,
    UnidentifiedReason,
)

from experiments.causal_structure_learning.learners import BenchmarkLearner
from experiments.causal_structure_learning.metrics import (
    EffectQuestion,
    GraphScores,
    IdentificationOutcome,
    IdentificationShares,
    InterventionalEstimator,
)
from experiments.causal_structure_learning.truth import GraphTruth

from .models import noisy_or_fork

# %% graph scores


def collider_truth() -> GraphTruth:
    """
    :return: The truth A → C ← B.
    """
    return GraphTruth(
        graph=DirectedGraphWithHiddenNodes(directed=[("A", "C"), ("B", "C")])
    )


def test_the_true_equivalence_class_scores_perfectly():
    truth = collider_truth()

    scores = GraphScores.between(
        learned=truth.equivalence_class(knowledge=DomainCausalKnowledge()),
        learner=BenchmarkLearner.PETER_CLARK_G_SQUARED,
        truth=truth,
        knowledge=DomainCausalKnowledge(),
    )

    assert scores == GraphScores(
        adjacency_precision=1.0,
        adjacency_recall=1.0,
        arrowhead_precision=1.0,
        arrowhead_recall=1.0,
        structural_hamming_distance=0,
    )


def test_one_reversed_edge_counts_once():
    truth = collider_truth()
    a, b, c = truth.observed_nodes

    scores = GraphScores.between(
        learned=CausalGraph.from_edges(
            nodes=truth.observed_nodes,
            edges=[
                GraphEdge.directed_edge(parent=a, child=c),
                GraphEdge.directed_edge(parent=c, child=b),
            ],
        ),
        learner=BenchmarkLearner.PETER_CLARK_G_SQUARED,
        truth=truth,
        knowledge=DomainCausalKnowledge(),
    )

    assert scores.structural_hamming_distance == 1


def test_a_graph_without_edges_has_no_adjacency_precision():
    truth = collider_truth()

    scores = GraphScores.between(
        learned=CausalGraph.from_edges(nodes=truth.observed_nodes, edges=[]),
        learner=BenchmarkLearner.PETER_CLARK_G_SQUARED,
        truth=truth,
        knowledge=DomainCausalKnowledge(),
    )

    assert (scores.adjacency_precision, scores.adjacency_recall) == (None, 0.0)


def test_a_learner_identifying_the_graph_is_scored_against_the_graph_itself():
    """
    The true chain is perfect for DirectLiNGAM, which identifies its directions, and two
    wrongly oriented edges for the Peter-Clark algorithm, whose equivalence class leaves
    them undirected.
    """
    truth = GraphTruth(
        graph=DirectedGraphWithHiddenNodes(directed=[("A", "B"), ("B", "C")])
    )

    distances = [
        GraphScores.between(
            learned=truth.observed_graph,
            learner=learner,
            truth=truth,
            knowledge=DomainCausalKnowledge(),
        ).structural_hamming_distance
        for learner in (
            BenchmarkLearner.DIRECT_LINEAR_NON_GAUSSIAN,
            BenchmarkLearner.PETER_CLARK_G_SQUARED,
        )
    ]

    assert distances == [0, 2]


def test_the_scores_leave_out_the_context():
    """
    A learner that does not see the context is scored on the same nodes as one that
    does; the reversed edge at the context counts for neither.
    """
    truth = GraphTruth(
        graph=DirectedGraphWithHiddenNodes(directed=[("R", "A"), ("A", "B")]),
        context_name="R",
    )
    a, b, context = truth.observed_nodes

    scores = GraphScores.between(
        learned=CausalGraph.from_edges(
            nodes=truth.observed_nodes,
            edges=[
                GraphEdge.directed_edge(parent=a, child=context),
                GraphEdge.directed_edge(parent=a, child=b),
            ],
        ),
        learner=BenchmarkLearner.PETER_CLARK_G_SQUARED,
        truth=truth,
        knowledge=DomainCausalKnowledge(),
    )

    assert scores == GraphScores(
        adjacency_precision=1.0,
        adjacency_recall=1.0,
        arrowhead_precision=1.0,
        arrowhead_recall=1.0,
        structural_hamming_distance=0,
    )


# %% identification outcomes


def fork_truth(hidden: list[str] | None = None) -> GraphTruth:
    """
    :return: The truth Z → X, Z → Y, X → Y, with the given nodes hidden.
    """
    return GraphTruth(graph=noisy_or_fork(hidden=hidden).graph)


def adjustment_of(truth: GraphTruth, *names: str) -> AdjustmentSet:
    """
    :return: The set of the named nodes.
    """
    return AdjustmentSet(
        nodes=frozenset(truth.graph.node_named(name=name) for name in names)
    )


@pytest.mark.parametrize(
    "identification_of, hidden, outcome",
    [
        (
            lambda truth: IdentifiedEffect(adjustment=adjustment_of(truth, "Z")),
            [],
            IdentificationOutcome.IDENTIFIED_VALID,
        ),
        (
            lambda truth: IdentifiedEffect(adjustment=adjustment_of(truth)),
            [],
            IdentificationOutcome.IDENTIFIED_INVALID,
        ),
        (
            lambda truth: PartiallyIdentifiedEffect(
                parent_sets=[adjustment_of(truth), adjustment_of(truth, "Z")],
                includes_member_without_causal_path=False,
            ),
            [],
            IdentificationOutcome.PARTIAL_COVERS_VALID,
        ),
        (
            lambda truth: PartiallyIdentifiedEffect(
                parent_sets=[adjustment_of(truth)],
                includes_member_without_causal_path=False,
            ),
            [],
            IdentificationOutcome.PARTIAL_ALL_INVALID,
        ),
        (
            lambda truth: UnidentifiedEffect(
                reason=UnidentifiedReason.NO_VALID_SET_AMONG_ELIGIBLE
            ),
            [],
            IdentificationOutcome.REFUSED_WHERE_VALID_SET_EXISTS,
        ),
        (
            lambda truth: UnidentifiedEffect(
                reason=UnidentifiedReason.NO_VALID_SET_AMONG_ELIGIBLE
            ),
            ["Z"],
            IdentificationOutcome.REFUSED_CORRECTLY,
        ),
    ],
)
def test_an_answer_is_classified_by_the_true_graph(
    identification_of, hidden: list[str], outcome: IdentificationOutcome
):
    truth = fork_truth(hidden)
    identification: Identification = identification_of(truth)

    assert (
        IdentificationOutcome.classify(
            identification=identification,
            truth=truth,
            cause=truth.graph.node_named(name="X"),
            effect=truth.graph.node_named(name="Y"),
            maximum_adjustment_size=3,
        )
        is outcome
    )


def test_shares_count_each_outcome():
    outcomes = [
        IdentificationOutcome.IDENTIFIED_VALID,
        IdentificationOutcome.IDENTIFIED_VALID,
        IdentificationOutcome.IDENTIFIED_INVALID,
        IdentificationOutcome.REFUSED_CORRECTLY,
    ]

    shares = IdentificationShares.from_outcomes(outcomes=outcomes)

    assert (
        shares.pair_count,
        shares.identified_valid,
        shares.identified_invalid,
        shares.refused_correctly,
        shares.partial_covers_valid,
    ) == (4, 0.5, 0.25, 0.25, 0.0)


# %% interventional error


def test_the_confounder_estimates_the_effect_better_than_no_adjustment():
    model = noisy_or_fork()
    rows = model.sample(count=4000, generator=np.random.default_rng(0)).astype(np.int64)
    truth = fork_truth()
    x, y = (truth.graph.node_named(name=name) for name in "XY")

    errors = InterventionalEstimator().errors(
        rows=rows,
        model=model,
        questions=[
            EffectQuestion(
                cause=x,
                effect=y,
                oracle_adjustment=adjustment_of(truth, "Z"),
                learned_adjustment=adjustment_of(truth),
            )
        ],
    )

    assert (
        errors.question_count,
        errors.learned_error == errors.unadjusted_error,
        errors.oracle_error < errors.unadjusted_error,
    ) == (1, True, True)
