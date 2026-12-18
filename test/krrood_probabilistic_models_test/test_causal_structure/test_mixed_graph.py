"""
Tests for acyclic directed mixed graphs: the latent projection of a graph with hidden
nodes, the directed acyclic graphs a mixed graph stands for, and the adjustment sets
chosen from it.
"""

from __future__ import annotations

import pytest

from krrood.probabilistic_models.causal_structure.exceptions import (
    CyclicDirectedEdges,
    EquivalenceClassTooLarge,
    NeitherDirectedNorBidirectedEdge,
)
from krrood.probabilistic_models.causal_structure.graph import (
    GraphEdge,
    HiddenCommonCause,
)
from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)
from krrood.probabilistic_models.causal_structure.identification import (
    AdjustmentSelector,
    AdjustmentSet,
    IdentifiedEffect,
    UnidentifiedEffect,
    UnidentifiedReason,
)
from krrood.probabilistic_models.causal_structure.mixed_graph import (
    AcyclicDirectedMixedGraph,
)

from .ancestral_graphs import (
    hidden_cause_and_effect_confounder,
    hidden_confounder_of_covariates,
)

# %% building a mixed graph


def mixed_graph_of(
    directed: list[tuple[str, str]], bidirected: list[tuple[str, str]]
) -> AcyclicDirectedMixedGraph:
    """
    :param directed: The directed edges, each as its parent and child.
    :param bidirected: The bidirected edges, each as its two ends.
    :return: The graph over every node the edges name.
    """
    node_of = {
        name: DirectedGraphWithHiddenNodes.node_named(name=name)
        for name in sorted({name for edge in directed + bidirected for name in edge})
    }
    return AcyclicDirectedMixedGraph.from_edges(
        nodes=node_of.values(),
        edges=[
            GraphEdge.directed_edge(parent=node_of[parent], child=node_of[child])
            for parent, child in directed
        ]
        + [
            GraphEdge.bidirected_edge(first=node_of[first], second=node_of[second])
            for first, second in bidirected
        ],
    )


def named_edges(graph: AcyclicDirectedMixedGraph) -> set[tuple[str, str, str]]:
    """
    :param graph: A mixed graph.
    :return: Its directed edges as ``(parent, "-->", child)`` and its bidirected edges
        as ``(first, "<->", second)``, the ends sorted.
    """
    return {
        (
            (edge.parent.name, "-->", edge.child.name)
            if edge.is_directed
            else (*sorted((edge.first.name, edge.second.name)), "<->")
        )
        for edge in graph.edges()
    }


# %% the latent projection


def test_a_hidden_common_cause_becomes_a_bidirected_edge():
    projection = hidden_cause_and_effect_confounder().latent_projection()

    assert named_edges(projection) == {("W", "-->", "X"), ("X", "Y", "<->")}


def test_a_path_through_a_hidden_node_becomes_a_directed_edge():
    projection = DirectedGraphWithHiddenNodes(
        directed=[("A", "M"), ("M", "B")], hidden=["M"]
    ).latent_projection()

    assert named_edges(projection) == {("A", "-->", "B")}


# %% the directed acyclic graphs a mixed graph stands for


def test_a_bidirected_edge_stands_for_a_hidden_common_cause_and_any_direct_edge():
    graph = mixed_graph_of(directed=[], bidirected=[("X", "Y")])
    x, y = graph.node(name="X"), graph.node(name="Y")
    [bidirected] = graph.edges()
    hidden = HiddenCommonCause(edge=bidirected)

    members = graph.member_graphs()

    assert {frozenset(member.edges()) for member in members} == {
        frozenset({(hidden, x), (hidden, y)}),
        frozenset({(hidden, x), (hidden, y), (x, y)}),
        frozenset({(hidden, x), (hidden, y), (y, x)}),
    }


def test_a_direct_edge_that_would_close_a_cycle_stands_for_no_member():
    graph = mixed_graph_of(directed=[("A", "B"), ("B", "C")], bidirected=[("A", "C")])

    assert sorted(
        member.has_edge(parent=graph.node(name="A"), child=graph.node(name="C"))
        for member in graph.member_graphs()
    ) == [False, True]


def test_directed_edges_forming_a_cycle_raise():
    graph = mixed_graph_of(directed=[("A", "B"), ("B", "A")], bidirected=[])

    with pytest.raises(CyclicDirectedEdges):
        graph.member_graphs()


def test_more_member_graphs_than_listed_raise():
    graph = mixed_graph_of(directed=[], bidirected=[("X", "Y")])
    graph.maximum_member_graphs = 2

    with pytest.raises(EquivalenceClassTooLarge):
        graph.member_graphs()


def test_an_undirected_edge_is_refused():
    first, second = (
        DirectedGraphWithHiddenNodes.node_named(name=name) for name in ("A", "B")
    )

    with pytest.raises(NeitherDirectedNorBidirectedEdge):
        AcyclicDirectedMixedGraph.from_edges(
            nodes=[first, second],
            edges=[GraphEdge.undirected_edge(first=first, second=second)],
        )


# %% adjustment sets


def test_a_recorded_confounder_identifies_the_effect_despite_a_hidden_one():
    """
    The partial ancestral graph of this truth has only circles and identifies nothing.
    """
    projection = hidden_confounder_of_covariates().latent_projection()

    identification = AdjustmentSelector(graph=projection).identify(
        cause=projection.node(name="X"),
        effect=projection.node(name="Y"),
        eligible=set(projection.nodes()),
    )

    assert identification == IdentifiedEffect(
        adjustment=AdjustmentSet(nodes=frozenset({projection.node(name="C")}))
    )


def test_a_cause_confounded_with_its_effect_is_refused():
    projection = hidden_cause_and_effect_confounder().latent_projection()

    identification = AdjustmentSelector(graph=projection).identify(
        cause=projection.node(name="X"),
        effect=projection.node(name="Y"),
        eligible=set(projection.nodes()),
    )

    assert identification == UnidentifiedEffect(
        reason=UnidentifiedReason.PARENT_SET_NOT_ELIGIBLE
    )


def test_too_many_member_graphs_leave_the_effect_unidentified():
    graph = mixed_graph_of(directed=[("X", "Y")], bidirected=[("A", "B")])
    graph.maximum_member_graphs = 2

    identification = AdjustmentSelector(graph=graph).identify(
        cause=graph.node(name="X"),
        effect=graph.node(name="Y"),
        eligible=set(graph.nodes()),
    )

    assert identification == UnidentifiedEffect(
        reason=UnidentifiedReason.TOO_MANY_MEMBER_GRAPHS
    )
