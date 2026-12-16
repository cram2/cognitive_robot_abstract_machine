"""
Ancestral graphs whose adjustment sets are known, built for the structure tests: the
partial ancestral graphs causal-learn derives from a directed acyclic graph with hidden
nodes, and maximal ancestral graphs declared by hand.
"""

from __future__ import annotations

import itertools

import numpy as np

from krrood.probabilistic_models.causal_structure.ancestral_graph import AncestralGraph
from krrood.probabilistic_models.causal_structure.graph import EdgeMark, GraphEdge
from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)

# %% random true graphs


def random_true_graph(
    *, generator: np.random.Generator, edge_probability: float = 0.3
) -> DirectedGraphWithHiddenNodes:
    """
    :param generator: The source of randomness.
    :param edge_probability: How likely each pair of nodes is joined.
    :return: A directed acyclic graph over 5 to 8 nodes, its edges following the order
        of the nodes' names, with up to 2 of them hidden.
    """
    names = [f"N{index}" for index in range(int(generator.integers(5, 9)))]
    directed = [
        (first, second)
        for first, second in itertools.combinations(names, 2)
        if generator.random() < edge_probability
    ]
    hidden = [
        str(name)
        for name in generator.choice(
            names, size=int(generator.integers(0, 3)), replace=False
        )
    ]
    return DirectedGraphWithHiddenNodes(
        directed=directed, hidden=hidden, isolated=names
    )


# %% the oracle cases


def measured_confounder() -> DirectedGraphWithHiddenNodes:
    """
    :return: V → X, C → X, C → Y, X → Y, whose confounder C is recorded.
    """
    return DirectedGraphWithHiddenNodes(
        directed=[("V", "X"), ("C", "X"), ("C", "Y"), ("X", "Y")]
    )


def hidden_cause_and_effect_confounder() -> DirectedGraphWithHiddenNodes:
    """
    :return: W → X, X → Y, L → X, L → Y, with L hidden.
    """
    return DirectedGraphWithHiddenNodes(
        directed=[("W", "X"), ("X", "Y"), ("L", "X"), ("L", "Y")], hidden=["L"]
    )


def hidden_confounder_of_covariates() -> DirectedGraphWithHiddenNodes:
    """
    :return: V → X, X → Y, C → X, C → Y, L → C, L → V, with L hidden.
    """
    return DirectedGraphWithHiddenNodes(
        directed=[
            ("V", "X"),
            ("X", "Y"),
            ("C", "X"),
            ("C", "Y"),
            ("L", "C"),
            ("L", "V"),
        ],
        hidden=["L"],
    )


def pure_hidden_confounding() -> DirectedGraphWithHiddenNodes:
    """
    :return: W → X, L → X, L → Y, with L hidden: X does not cause Y.
    """
    return DirectedGraphWithHiddenNodes(
        directed=[("W", "X"), ("L", "X"), ("L", "Y")], hidden=["L"]
    )


def instrument_with_hidden_confounder() -> DirectedGraphWithHiddenNodes:
    """
    :return: Z → X, X → Y, L → X, L → Y, with L hidden.
    """
    return DirectedGraphWithHiddenNodes(
        directed=[("Z", "X"), ("X", "Y"), ("L", "X"), ("L", "Y")], hidden=["L"]
    )


def hidden_confounder_of_a_child() -> DirectedGraphWithHiddenNodes:
    """
    :return: A → B, L → B, L → C, with L hidden.
    """
    return DirectedGraphWithHiddenNodes(
        directed=[("A", "B"), ("L", "B"), ("L", "C")], hidden=["L"]
    )


def two_parents() -> DirectedGraphWithHiddenNodes:
    """
    :return: A → X, B → X, X → Y, with no hidden node.
    """
    return DirectedGraphWithHiddenNodes(directed=[("A", "X"), ("B", "X"), ("X", "Y")])


def declared_confounder_of_covariates() -> AncestralGraph:
    """
    :return: The maximal ancestral graph V → X, C → X, C → Y, X → Y, V ↔ C.
    """
    v, x, c, y = (DirectedGraphWithHiddenNodes.node_named(name=name) for name in "VXCY")
    return AncestralGraph.from_edges(
        nodes=[v, x, c, y],
        edges=[
            GraphEdge.directed_edge(parent=v, child=x),
            GraphEdge.directed_edge(parent=c, child=x),
            GraphEdge.directed_edge(parent=c, child=y),
            GraphEdge.directed_edge(parent=x, child=y),
            GraphEdge.bidirected_edge(first=v, second=c),
        ],
    )


def bare_confounded() -> AncestralGraph:
    """
    :return: The maximal ancestral graph C → X, C → Y, X → Y, in which X → Y may still
        hide a confounder.
    """
    c, x, y = (DirectedGraphWithHiddenNodes.node_named(name=name) for name in "CXY")
    return AncestralGraph.from_edges(
        nodes=[c, x, y],
        edges=[
            GraphEdge.directed_edge(parent=c, child=x),
            GraphEdge.directed_edge(parent=c, child=y),
            GraphEdge.directed_edge(parent=x, child=y),
        ],
    )


def agrees_with(*, partial: AncestralGraph, maximal: AncestralGraph) -> bool:
    """
    :param partial: A partial ancestral graph.
    :param maximal: A maximal ancestral graph over the same nodes.
    :return: Whether the partial graph has the same adjacencies and shows the same mark
        wherever it shows no circle, as the graph standing for the maximal one must.
    """
    if len(partial.edges()) != len(maximal.edges()):
        return False
    for edge in partial.edges():
        other = maximal.edge_between(first=edge.first, second=edge.second)
        if other is None:
            return False
        for node in (edge.first, edge.second):
            mark = edge.mark_at(node=node)
            if mark is not EdgeMark.CIRCLE and mark is not other.mark_at(node=node):
                return False
    return True
