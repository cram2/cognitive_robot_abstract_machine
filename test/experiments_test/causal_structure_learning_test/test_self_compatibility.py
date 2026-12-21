"""
Tests for the graphical incompatibility score, with learners that ignore their rows.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
import pandas as pd

from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
)
from krrood.probabilistic_models.causal_structure.graph import (
    CausalGraph,
    GraphEdge,
    GraphNode,
)
from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)
from krrood.probabilistic_models.causal_structure.learning import (
    CausalStructureLearner,
)

from experiments.causal_structure_learning.self_compatibility import SelfCompatibility

# %% learners that ignore their rows


@dataclass(kw_only=True)
class EmptyGraphLearner(CausalStructureLearner):
    """
    Learns a graph without edges, whatever the rows.
    """

    def learn(
        self,
        *,
        rows: pd.DataFrame,
        nodes: list[GraphNode],
        domain_knowledge: DomainCausalKnowledge,
    ) -> CausalGraph:
        return CausalGraph.from_edges(nodes=nodes, edges=[])


@dataclass(kw_only=True)
class CompleteUndirectedGraphLearner(CausalStructureLearner):
    """
    Learns an undirected edge between every two nodes, whatever the rows.
    """

    def learn(
        self,
        *,
        rows: pd.DataFrame,
        nodes: list[GraphNode],
        domain_knowledge: DomainCausalKnowledge,
    ) -> CausalGraph:
        return CausalGraph.from_edges(
            nodes=nodes,
            edges=[
                GraphEdge.undirected_edge(first=first, second=second)
                for first, second in itertools.combinations(nodes, 2)
            ],
        )


def chain() -> CausalGraph:
    """
    :return: The chain A → B → C → D, whose projection onto any two of its nodes joins
        them.
    """
    return DirectedGraphWithHiddenNodes(
        directed=[("A", "B"), ("B", "C"), ("C", "D")]
    ).causal_graph()


def incompatibility_of(learner: CausalStructureLearner) -> float | None:
    """
    :return: The learner's score against the chain on two-node subsets.
    """
    learned = chain()
    return SelfCompatibility(subset_count=5).incompatibility(
        learner=learner,
        learned=learned,
        rows=pd.DataFrame({name: np.zeros(3) for name in learned.node_names}),
        domain_knowledge=DomainCausalKnowledge(),
        generator=np.random.default_rng(0),
    )


# %% the score


def test_the_projection_joins_two_nodes_a_hidden_path_connects():
    projection = SelfCompatibility.projection(
        member=chain().member_graphs()[0], subset=["A", "D"]
    )

    assert projection.graph.tolist() == [[0, -1], [-1, 0]]


def test_a_learner_whose_subset_graphs_match_the_projections_is_compatible():
    assert incompatibility_of(CompleteUndirectedGraphLearner()) == 0.0


def test_a_learner_missing_the_projected_edge_on_every_subset_is_incompatible_by_one():
    assert incompatibility_of(EmptyGraphLearner()) == 1.0
