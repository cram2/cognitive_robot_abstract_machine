"""
Tests for DirectLiNGAM, which identifies one directed graph from linear relations with
non-Gaussian noise.
"""

from __future__ import annotations

import pytest
from krrood.random_events.variable import Continuous

from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
    KnownEdge,
)
from krrood.probabilistic_models.causal_structure.exceptions import (
    FewValuedColumns,
    UnsupportedRequiredOrForbiddenEdges,
)
from krrood.probabilistic_models.causal_structure.graph import GraphEdge
from krrood.probabilistic_models.causal_structure.learning import (
    DirectLinearNonGaussianStructureLearner,
    KnowledgeKind,
)

from .structural_causal_models import linear_uniform_chain, regime_chain
from .test_learning import graph_of

# %% identification of the graph itself


def test_the_linear_uniform_chain_is_recovered_with_its_directions():
    graph = graph_of(
        linear_uniform_chain(),
        DirectLinearNonGaussianStructureLearner(),
        variable_type=Continuous,
    )

    a, b, c = (graph.node(name=name) for name in "ABC")
    assert set(graph.edges()) == {
        GraphEdge.directed_edge(parent=a, child=b),
        GraphEdge.directed_edge(parent=b, child=c),
    }


def test_tiers_putting_the_effect_first_reverse_the_chain():
    graph = graph_of(
        linear_uniform_chain(),
        DirectLinearNonGaussianStructureLearner(),
        DomainCausalKnowledge(tiers=[["C"], ["A", "B"]]),
        variable_type=Continuous,
    )

    a, b, c = (graph.node(name=name) for name in "ABC")
    assert set(graph.edges()) == {
        GraphEdge.directed_edge(parent=c, child=b),
        GraphEdge.directed_edge(parent=b, child=a),
    }


# %% refusals


def test_columns_of_few_values_raise():
    with pytest.raises(FewValuedColumns):
        graph_of(regime_chain(), DirectLinearNonGaussianStructureLearner())


@pytest.mark.parametrize(
    "domain_knowledge, kind",
    [
        (
            DomainCausalKnowledge(required_edges=[KnownEdge(parent="A", child="B")]),
            KnowledgeKind.REQUIRED_EDGES,
        ),
        (
            DomainCausalKnowledge(forbidden_edges=[KnownEdge(parent="A", child="B")]),
            KnowledgeKind.FORBIDDEN_EDGES,
        ),
    ],
)
def test_required_or_forbidden_edges_raise(
    domain_knowledge: DomainCausalKnowledge, kind: KnowledgeKind
):
    with pytest.raises(UnsupportedRequiredOrForbiddenEdges) as refusal:
        graph_of(
            linear_uniform_chain(),
            DirectLinearNonGaussianStructureLearner(),
            domain_knowledge,
            variable_type=Continuous,
        )

    assert refusal.value.kind is kind
