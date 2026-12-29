"""
Tests for narrowing an equivalence class to the member graphs of fewest mechanism
changes across contexts.
"""

from __future__ import annotations

import pytest
from krrood.random_events.variable import Integer

from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
    KnownEdge,
)
from krrood.probabilistic_models.causal_structure.exceptions import UnknownGraphNode
from krrood.probabilistic_models.causal_structure.graph import (
    CausalGraph,
    GraphEdge,
    GraphNode,
    MemberGraph,
    NodeLevel,
)
from krrood.probabilistic_models.causal_structure.learning import (
    SparseMechanismShiftStructureLearner,
)

from .structural_causal_models import regime_chain, season_fork
from .test_continuous_columns import directed_pairs
from .test_learning import graph_of


def nodes_named(*names: str) -> list[GraphNode]:
    """
    :return: An integer node at the example level for each name.
    """
    return [
        GraphNode(variable=Integer(name=name), level=NodeLevel.EXAMPLE_ATTRIBUTE)
        for name in names
    ]


def member_with(
    *, nodes: list[GraphNode], parent: GraphNode, child: GraphNode
) -> MemberGraph:
    """
    :return: The member graph over the nodes whose one edge leads from the parent to
        the child.
    """
    member = MemberGraph()
    member.add_nodes_from(nodes=nodes)
    member.add_edges_from(edges=[(parent, child)])
    return member


# %% what it learns


def test_a_cause_whose_mechanism_changes_is_oriented_towards_its_effect():
    graph = graph_of(
        regime_chain(), SparseMechanismShiftStructureLearner(context_name="R")
    )

    assert (directed_pairs(graph), graph.edges_at(node=graph.node(name="R"))) == (
        {("X", "Y")},
        [],
    )


def test_tiers_naming_the_context_are_left_out_of_the_pooled_search():
    graph = graph_of(
        regime_chain(),
        SparseMechanismShiftStructureLearner(context_name="R"),
        DomainCausalKnowledge(tiers=[["R"], ["X"], ["Y"]]),
    )

    assert directed_pairs(graph) == {("X", "Y")}


def test_required_and_forbidden_edges_naming_the_context_are_left_out_of_the_pooled_search():
    graph = graph_of(
        regime_chain(),
        SparseMechanismShiftStructureLearner(context_name="R"),
        DomainCausalKnowledge(
            required_edges=[KnownEdge(parent="R", child="X")],
            forbidden_edges=[KnownEdge(parent="Y", child="R")],
        ),
    )

    assert directed_pairs(graph) == {("X", "Y")}


# %% the mechanism shift score


def test_the_mechanism_shift_score_counts_the_changes_between_every_pair_of_regimes():
    """
    X's mechanism differs only in regime 2: with X → Y it changes between two of the
    three pairs of regimes, and with Y → X both Y's and X's change between those two.
    """
    rows = regime_chain(cause_probabilities=(0.3, 0.3, 0.9))
    learner = SparseMechanismShiftStructureLearner(context_name="R")
    nodes = nodes_named(*rows.columns)
    _, cause, effect = nodes
    members = [
        member_with(nodes=[cause, effect], parent=cause, child=effect),
        member_with(nodes=[cause, effect], parent=effect, child=cause),
    ]

    assert learner.mechanism_shift_scores(
        levels=learner.encode(columns=rows), nodes=nodes, members=members
    ) == [2, 4]


# %% which edges it orients


def test_an_edge_the_member_graphs_orient_differently_stays_undirected():
    cause, effect = nodes_named("X", "Y")
    pooled = CausalGraph.from_edges(
        nodes=[cause, effect],
        edges=[GraphEdge.undirected_edge(first=cause, second=effect)],
    )

    assert (
        SparseMechanismShiftStructureLearner.edges_agreed_by(
            members=[
                member_with(nodes=[cause, effect], parent=cause, child=effect),
                member_with(nodes=[cause, effect], parent=effect, child=cause),
            ],
            pooled=pooled,
        )
        == pooled.edges()
    )


def test_an_edge_every_member_graph_orients_alike_is_directed():
    cause, effect = nodes_named("X", "Y")
    pooled = CausalGraph.from_edges(
        nodes=[cause, effect],
        edges=[GraphEdge.undirected_edge(first=cause, second=effect)],
    )

    assert SparseMechanismShiftStructureLearner.edges_agreed_by(
        members=[member_with(nodes=[cause, effect], parent=cause, child=effect)],
        pooled=pooled,
    ) == [GraphEdge.directed_edge(parent=cause, child=effect)]


# %% refusals


def test_a_missing_context_column_raises():
    with pytest.raises(UnknownGraphNode):
        graph_of(season_fork(), SparseMechanismShiftStructureLearner(context_name="R"))
