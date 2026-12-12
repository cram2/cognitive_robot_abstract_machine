"""
Tests for learning an ancestral graph with fast causal inference, which allows hidden
confounders.
"""

from __future__ import annotations

import pandas as pd
import pytest
from krrood.random_events.variable import Integer

from krrood.probabilistic_models.causal_structure.ancestral_graph import AncestralGraph
from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)
from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DeterministicCopy,
    DomainCausalKnowledge,
    KnownEdge,
)
from krrood.probabilistic_models.causal_structure.exceptions import (
    UnsupportedKnowledgeUnderLatentConfounding,
)
from krrood.probabilistic_models.causal_structure.graph import (
    EdgeMark,
    EdgeMarkedGraph,
    GraphEdge,
    GraphNode,
    NodeLevel,
)
from krrood.probabilistic_models.causal_structure.learning import (
    FastCausalInferenceStructureLearner,
    KnowledgeKind,
)

from krrood.probabilistic_models.causal_structure import learning

from . import ancestral_graphs, structural_causal_models
from .test_ancestral_graph import ancestral_graph_of

# %% learning from one table


def learned_graph(
    rows: pd.DataFrame, domain_knowledge: DomainCausalKnowledge | None = None
) -> AncestralGraph:
    """
    :param rows: One column per variable.
    :param domain_knowledge: What is known in advance.
    :return: The ancestral graph fast causal inference learns from them.
    """
    nodes = [
        GraphNode(variable=Integer(name=name), level=NodeLevel.EXAMPLE_ATTRIBUTE)
        for name in rows.columns
    ]
    return FastCausalInferenceStructureLearner().learn(
        rows=rows,
        nodes=nodes,
        domain_knowledge=domain_knowledge or DomainCausalKnowledge(),
    )


def marks_of(graph: EdgeMarkedGraph) -> set[frozenset[tuple[str, EdgeMark]]]:
    """
    :param graph: A graph.
    :return: Each edge as the names of its ends with the mark at each, whichever end
        it names first.
    """
    return {
        frozenset(
            {
                (edge.first.name, edge.mark_at_first),
                (edge.second.name, edge.mark_at_second),
            }
        )
        for edge in graph.edges()
    }


@pytest.mark.parametrize(
    "rows, truth",
    [
        (
            structural_causal_models.measured_confounder(),
            ancestral_graphs.measured_confounder(),
        ),
        (
            structural_causal_models.pure_hidden_confounding(),
            ancestral_graphs.pure_hidden_confounding(),
        ),
        (
            structural_causal_models.hidden_cause_and_effect_confounder(),
            ancestral_graphs.hidden_cause_and_effect_confounder(),
        ),
    ],
)
def test_the_learned_graph_is_the_partial_ancestral_graph_of_the_truth(
    rows: pd.DataFrame, truth: DirectedGraphWithHiddenNodes
):
    """
    The learned graph is the partial ancestral graph of the truth.
    """
    graph = learned_graph(rows)

    assert (type(graph), marks_of(graph)) == (
        AncestralGraph,
        marks_of(truth.partial_ancestral_graph()),
    )


def test_pure_hidden_confounding_is_learned_with_circles_at_both_causes():
    """
    Pure hidden confounding is learned with circles at both causes.
    """
    graph = learned_graph(structural_causal_models.pure_hidden_confounding())
    w, x, y = (graph.node(name=name) for name in "WXY")

    assert marks_of(graph) == marks_of(
        AncestralGraph.from_edges(
            nodes=[w, x, y],
            edges=[
                GraphEdge.partially_directed_edge(circle_end=w, arrow_end=x),
                GraphEdge.partially_directed_edge(circle_end=y, arrow_end=x),
            ],
        )
    )


def test_the_learner_learns_ancestral_graphs():
    """
    The learner learns ancestral graphs.
    """
    assert FastCausalInferenceStructureLearner.graph_class is AncestralGraph


def test_an_arrow_the_learned_directed_paths_contradict_is_learned_as_a_circle(
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Fast causal inference that returns A → B → C with A ↔ C is learned with a circle at
    A of the edge between A and C.
    """
    contradicting = ancestral_graph_of(
        ("A", EdgeMark.TAIL, EdgeMark.ARROW, "B"),
        ("B", EdgeMark.TAIL, EdgeMark.ARROW, "C"),
        ("A", EdgeMark.ARROW, EdgeMark.ARROW, "C"),
    )
    returned = contradicting.to_causal_learn_graph()
    monkeypatch.setattr(
        learning, "fast_causal_inference", lambda *args, **kwargs: (returned, [])
    )
    rows = pd.DataFrame({name: [0, 1] * 10 for name in "ABC"})

    assert marks_of(learned_graph(rows)) == marks_of(
        contradicting.weaken_contradicted_arrows()
    )


# %% domain causal knowledge


@pytest.mark.parametrize(
    "domain_knowledge, kind",
    [
        (DomainCausalKnowledge(tiers=[["W"], ["X"], ["Y"]]), KnowledgeKind.TIERS),
        (
            DomainCausalKnowledge(forbidden_edges=[KnownEdge(parent="Y", child="W")]),
            KnowledgeKind.FORBIDDEN_EDGES,
        ),
    ],
)
def test_knowledge_that_would_claim_a_cause_is_refused(
    domain_knowledge: DomainCausalKnowledge, kind: KnowledgeKind
):
    """
    Knowledge that would claim a cause is refused.
    """
    with pytest.raises(UnsupportedKnowledgeUnderLatentConfounding) as refusal:
        learned_graph(
            structural_causal_models.pure_hidden_confounding(), domain_knowledge
        )

    assert refusal.value.kind is kind


def test_a_required_edge_is_learned_directed():
    """
    A required edge is learned directed.
    """
    graph = learned_graph(
        structural_causal_models.measured_confounder(),
        DomainCausalKnowledge(required_edges=[KnownEdge(parent="V", child="X")]),
    )

    assert graph.edge_between(
        first=graph.node(name="V"), second=graph.node(name="X")
    ) == (
        GraphEdge.directed_edge(parent=graph.node(name="V"), child=graph.node(name="X"))
    )


def test_a_deterministic_copy_is_restored_as_a_directed_leaf():
    """
    A deterministic copy is restored as a directed leaf.
    """
    rows = structural_causal_models.pure_hidden_confounding()
    rows["X_copy"] = rows["X"]

    graph = learned_graph(
        rows,
        DomainCausalKnowledge(
            deterministic_copies=[DeterministicCopy(source="X", copy="X_copy")]
        ),
    )

    copy = graph.node(name="X_copy")
    assert graph.edges_at(node=copy) == [
        GraphEdge.directed_edge(parent=graph.node(name="X"), child=copy)
    ]
