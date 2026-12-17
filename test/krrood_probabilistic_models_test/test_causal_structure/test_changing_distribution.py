"""
Tests for phases 1 and 2 of CD-NOD, which learn from rows of several regimes with the
regime as a context column.
"""

from __future__ import annotations

import pytest

from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
    KnownEdge,
)
from krrood.probabilistic_models.causal_structure.exceptions import (
    LearnedGraphViolatesEdgeConstraints,
    UnknownGraphNode,
)
from krrood.probabilistic_models.causal_structure.graph import GraphEdge
from krrood.probabilistic_models.causal_structure.learning import (
    ChangingDistributionStructureLearner,
    PeterClarkStructureLearner,
)

from .structural_causal_models import regime_chain
from .test_learning import graph_of

# %% the context orients what pooling cannot


def test_a_changing_mechanism_orients_the_chain_from_the_context():
    graph = graph_of(
        regime_chain(), ChangingDistributionStructureLearner(context_name="R")
    )

    regime, cause, effect = (graph.node(name=name) for name in "RXY")
    assert set(graph.edges()) == {
        GraphEdge.directed_edge(parent=regime, child=cause),
        GraphEdge.directed_edge(parent=cause, child=effect),
    }


def test_pooled_rows_without_the_context_leave_the_chain_unoriented():
    graph = graph_of(regime_chain()[["X", "Y"]], PeterClarkStructureLearner())

    cause, effect = (graph.node(name=name) for name in "XY")
    assert set(graph.edges()) == {GraphEdge.undirected_edge(first=cause, second=effect)}


def test_learning_prints_no_progress(capsys: pytest.CaptureFixture[str]):
    graph_of(regime_chain(), ChangingDistributionStructureLearner(context_name="R"))

    assert capsys.readouterr() == ("", "")


# %% refusals


def test_a_context_that_is_not_a_column_raises():
    with pytest.raises(UnknownGraphNode):
        graph_of(regime_chain(), ChangingDistributionStructureLearner(context_name="D"))


def test_forbidding_the_edge_from_the_context_raises():
    """
    CD-NOD points every edge at the context away from it, which a forbidden edge from
    the context contradicts.
    """
    with pytest.raises(LearnedGraphViolatesEdgeConstraints):
        graph_of(
            regime_chain(),
            ChangingDistributionStructureLearner(context_name="R"),
            DomainCausalKnowledge(forbidden_edges=[KnownEdge(parent="R", child="X")]),
        )
