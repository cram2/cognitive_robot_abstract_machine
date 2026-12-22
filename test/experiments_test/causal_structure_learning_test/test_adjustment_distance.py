"""
Tests for the adjustment identification distance on a chain V1 → V2 → V3, whose values
follow from the strategies by hand.
"""

from __future__ import annotations

import pytest

from krrood.probabilistic_models.causal_structure.graph import CausalGraph, GraphEdge
from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)

from experiments.causal_structure_learning.adjustment_distance import (
    AdjustmentIdentificationDistance,
    EffectClaimKind,
    IdentificationStrategy,
    PartiallyDirectedRelations,
)
from experiments.causal_structure_learning.metrics import AdjustmentDistances
from experiments.causal_structure_learning.truth import GraphTruth

# %% a chain and guesses of it


@pytest.fixture
def truth() -> GraphTruth:
    """
    The chain V1 → V2 → V3.
    """
    return GraphTruth(
        graph=DirectedGraphWithHiddenNodes(directed=[("V1", "V2"), ("V2", "V3")])
    )


def guess(
    truth: GraphTruth,
    *,
    directed: list[tuple[str, str]] = (),
    undirected: list[tuple[str, str]] = (),
) -> CausalGraph:
    """
    :return: A graph over the truth's nodes with the directed and undirected edges.
    """
    node = {node.name: node for node in truth.observed_nodes}
    return CausalGraph.from_edges(
        nodes=truth.observed_nodes,
        edges=[
            GraphEdge.directed_edge(parent=node[parent], child=node[child])
            for parent, child in directed
        ]
        + [
            GraphEdge.undirected_edge(first=node[first], second=node[second])
            for first, second in undirected
        ],
    )


# %% the distances


@pytest.mark.parametrize("strategy", list(IdentificationStrategy))
def test_the_true_graph_infers_every_effect_rightly(
    truth: GraphTruth, strategy: IdentificationStrategy
):
    learned = guess(truth, directed=[("V1", "V2"), ("V2", "V3")])

    assert (
        AdjustmentIdentificationDistance(truth=truth).distance(
            learned=learned, strategy=strategy
        )
        == 0.0
    )


@pytest.mark.parametrize("strategy", list(IdentificationStrategy))
def test_the_reversed_chain_infers_every_effect_wrongly(
    truth: GraphTruth, strategy: IdentificationStrategy
):
    learned = guess(truth, directed=[("V3", "V2"), ("V2", "V1")])

    assert (
        AdjustmentIdentificationDistance(truth=truth).distance(
            learned=learned, strategy=strategy
        )
        == 1.0
    )


@pytest.mark.parametrize("strategy", list(IdentificationStrategy))
def test_the_chains_equivalence_class_identifies_no_effect(
    truth: GraphTruth, strategy: IdentificationStrategy
):
    learned = guess(truth, undirected=[("V1", "V2"), ("V2", "V3")])

    assert (
        AdjustmentIdentificationDistance(truth=truth).distance(
            learned=learned, strategy=strategy
        )
        == 1.0
    )


@pytest.mark.parametrize("strategy", list(IdentificationStrategy))
def test_the_empty_graph_infers_half_of_the_chains_effects_wrongly(
    truth: GraphTruth, strategy: IdentificationStrategy
):
    """
    Adjusting for the parents adjusts for nothing, right along the chain and wrong
    against it; the other strategies claim no effect, wrong along the chain and right
    against it.
    """
    learned = guess(truth)

    assert (
        AdjustmentIdentificationDistance(truth=truth).distance(
            learned=learned, strategy=strategy
        )
        == 0.5
    )


def test_the_strategies_disagree_where_the_learned_graph_misses_a_confounding_edge():
    """
    The truth V1 → V2 → V3 with V1 → V3 learned without V1 → V3: adjusting for V3's
    parent V2 cannot block V1 → V3 for the effect of V3 on V1; the optimal set of V2
    on V3 leaves out the confounder V1; the ancestors are right for every pair.
    """
    truth = GraphTruth(
        graph=DirectedGraphWithHiddenNodes(
            directed=[("V1", "V2"), ("V1", "V3"), ("V2", "V3")]
        )
    )
    learned = guess(truth, directed=[("V1", "V2"), ("V2", "V3")])
    distance = AdjustmentIdentificationDistance(truth=truth)

    assert {
        strategy: distance.distance(learned=learned, strategy=strategy)
        for strategy in IdentificationStrategy
    } == {
        IdentificationStrategy.PARENT: 1 / 6,
        IdentificationStrategy.ANCESTOR: 0.0,
        IdentificationStrategy.OPTIMAL: 1 / 6,
    }


def test_only_a_pair_reached_first_along_an_undirected_edge_is_not_identifiable():
    """
    In A – E, A → C ← B, C → D, every possibly directed path from A to C starts with
    A → C, while A reaches E along the undirected edge.
    """
    learned = DirectedGraphWithHiddenNodes(
        directed=[("A", "C"), ("B", "C"), ("C", "D")], isolated=["E"]
    ).causal_graph()
    node = {node.name: node for node in learned.nodes()}
    learned.add_edge(edge=GraphEdge.undirected_edge(first=node["A"], second=node["E"]))
    relations = PartiallyDirectedRelations(graph=learned)

    assert (
        relations.claim(
            strategy=IdentificationStrategy.PARENT, cause=node["A"], effect=node["C"]
        ).kind,
        relations.claim(
            strategy=IdentificationStrategy.PARENT, cause=node["A"], effect=node["E"]
        ).kind,
    ) == (EffectClaimKind.ADJUSTMENT, EffectClaimKind.NOT_IDENTIFIABLE)


def test_a_truth_with_hidden_nodes_gives_no_distances():
    truth = GraphTruth(
        graph=DirectedGraphWithHiddenNodes(
            directed=[("L", "V1"), ("L", "V2"), ("V1", "V3")], hidden=["L"]
        )
    )

    assert (
        AdjustmentDistances.between(learned=guess(truth), truth=truth)
        == AdjustmentDistances.absent()
    )
