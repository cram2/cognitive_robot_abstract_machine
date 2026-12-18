"""
Tests for the truth a learned graph is compared with: the maximally oriented graph, the
graph of a learner's class, valid adjustment sets and exact interventional
distributions.
"""

from __future__ import annotations

import numpy as np

from krrood.probabilistic_models.causal_structure.ancestral_graph import AncestralGraph
from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
)
from krrood.probabilistic_models.causal_structure.graph import CausalGraph, GraphEdge
from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)
from krrood.probabilistic_models.causal_structure.identification import AdjustmentSet
from krrood.probabilistic_models.causal_structure.mixed_graph import (
    AcyclicDirectedMixedGraph,
)

from experiments.causal_structure_learning.truth import GraphTruth

from .models import noisy_or_fork

# %% the true graph in a learner's class


def chain_truth() -> GraphTruth:
    """
    :return: The truth A → B → C.
    """
    return GraphTruth(
        graph=DirectedGraphWithHiddenNodes(directed=[("A", "B"), ("B", "C")])
    )


def test_the_equivalence_class_of_a_chain_is_undirected():
    truth = chain_truth()
    a, b, c = truth.observed_nodes

    graph = truth.equivalence_class(knowledge=DomainCausalKnowledge())

    assert set(graph.edges()) == {
        GraphEdge.undirected_edge(first=a, second=b),
        GraphEdge.undirected_edge(first=b, second=c),
    }


def test_tiers_orient_the_chain_and_what_they_imply():
    truth = chain_truth()
    a, b, c = truth.observed_nodes

    graph = truth.equivalence_class(
        knowledge=DomainCausalKnowledge(tiers=[["A"], ["B", "C"]])
    )

    assert set(graph.edges()) == {
        GraphEdge.directed_edge(parent=a, child=b),
        GraphEdge.directed_edge(parent=b, child=c),
    }


def test_a_causal_graph_has_no_true_graph_with_hidden_nodes():
    truth = GraphTruth(graph=noisy_or_fork(hidden=["Z"]).graph)

    assert (
        truth.graph_in_class_of(
            learned=CausalGraph.from_edges(nodes=truth.observed_nodes, edges=[]),
            knowledge=DomainCausalKnowledge(),
        )
        is None
    )


def test_the_true_graph_over_the_observed_nodes_is_undefined_with_hidden_nodes():
    truth = GraphTruth(graph=noisy_or_fork(hidden=["Z"]).graph)

    assert truth.observed_graph is None


def test_an_ancestral_graph_is_compared_with_the_partial_ancestral_graph():
    graph = noisy_or_fork(hidden=["Z"]).graph
    truth = GraphTruth(graph=graph)

    target = truth.graph_in_class_of(
        learned=AncestralGraph.from_edges(nodes=truth.observed_nodes, edges=[]),
        knowledge=DomainCausalKnowledge(),
    )

    assert set(target.edges()) == set(graph.partial_ancestral_graph().edges())


def test_a_mixed_graph_is_compared_with_the_latent_projection():
    graph = noisy_or_fork(hidden=["Z"]).graph
    truth = GraphTruth(graph=graph)

    target = truth.graph_in_class_of(
        learned=AcyclicDirectedMixedGraph.from_edges(
            nodes=truth.observed_nodes, edges=[]
        ),
        knowledge=DomainCausalKnowledge(),
    )

    assert set(target.edges()) == set(graph.latent_projection().edges())


def context_truth() -> GraphTruth:
    """
    :return: The truth R → A → B with R the context.
    """
    return GraphTruth(
        graph=DirectedGraphWithHiddenNodes(directed=[("R", "A"), ("A", "B")]),
        context_name="R",
    )


def test_the_context_orients_its_edges_and_what_they_imply():
    truth = context_truth()

    graph = truth.equivalence_class(knowledge=DomainCausalKnowledge())

    assert sorted(
        (edge.is_directed, edge.parent.name, edge.child.name) for edge in graph.edges()
    ) == [(True, "A", "B"), (True, truth.context_name, "A")]


def test_the_context_is_in_no_asked_pair():
    truth = context_truth()
    a, b = (truth.graph.node_named(name=name) for name in "AB")

    assert truth.ancestral_pairs() == [(a, b)]


# %% adjustment in the truth


def test_the_confounder_is_the_smallest_valid_set_of_the_fork():
    truth = GraphTruth(graph=noisy_or_fork().graph)
    x, y, z = (truth.graph.node_named(name=name) for name in "XYZ")

    assert truth.smallest_valid_adjustment(
        cause=x, effect=y, maximum_adjustment_size=3
    ) == AdjustmentSet(nodes=frozenset({z}))


def test_a_hidden_confounder_leaves_no_valid_set():
    truth = GraphTruth(graph=noisy_or_fork(hidden=["Z"]).graph)
    x, y = (truth.graph.node_named(name=name) for name in "XY")

    assert (
        truth.smallest_valid_adjustment(cause=x, effect=y, maximum_adjustment_size=3)
        is None
    )


# %% exact interventional distributions


def test_the_interventional_distribution_of_the_fork_is_its_truncated_factorization():
    model = noisy_or_fork()
    confounder, effect = model.mechanisms["Z"], model.mechanisms["Y"]
    expected = sum(
        confounder.probabilities(parent_values=[])[0, level]
        * effect.probabilities(parent_values=[np.array([1]), np.array([level])])[0]
        for level in (0, 1)
    )

    np.testing.assert_allclose(
        model.interventional_distribution(cause="X", level=1, effect="Y"), expected
    )
