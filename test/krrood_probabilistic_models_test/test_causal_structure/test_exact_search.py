"""
Tests for the exact search for the graph of the best Bayesian information criterion.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from causallearn.search.ScoreBased.ExactSearch import bic_score_node
from krrood.random_events.variable import Continuous

from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
    KnownEdge,
)
from krrood.probabilistic_models.causal_structure.exceptions import (
    RequiredEdgesFormACycle,
    TooManyVariablesToSearchExactly,
)
from krrood.probabilistic_models.causal_structure.graph import CausalGraph
from krrood.probabilistic_models.causal_structure.learning import (
    ExactScoreSearchStructureLearner,
    ExactSearchMethod,
    GraphScore,
    GreedyEquivalenceSearchStructureLearner,
)

from .structural_causal_models import linear_gaussian_collider, linear_gaussian_network
from .test_learning import graph_of

# %% the best score


def criterion(rows: pd.DataFrame, graph: CausalGraph) -> float:
    """
    :return: causal-learn's Bayesian information criterion of a member of the graph on
        the rows scaled as the learners scale them; lower is better.
    """
    numbers = rows.to_numpy(dtype=np.float64)
    numbers = (numbers - numbers.mean(axis=0)) / numbers.std(axis=0)
    names = list(rows.columns)
    [member, *_] = graph.member_graphs()
    return sum(
        bic_score_node(
            numbers,
            names.index(node.name),
            [names.index(parent.name) for parent in member.predecessors(node=node)],
        )
        for node in member.nodes()
    )


@pytest.mark.parametrize("search_method", list(ExactSearchMethod))
def test_the_exact_graph_scores_no_worse_than_greedy_equivalence_search(
    search_method: ExactSearchMethod,
):
    rows = linear_gaussian_network()

    exact, greedy = (
        graph_of(rows, learner, variable_type=Continuous)
        for learner in (
            ExactScoreSearchStructureLearner(search_method=search_method),
            GreedyEquivalenceSearchStructureLearner(
                score=GraphScore.BAYESIAN_INFORMATION_CRITERION
            ),
        )
    )

    assert criterion(rows, exact) <= criterion(rows, greedy)


def test_the_collider_is_recovered():
    graph = graph_of(
        linear_gaussian_collider(),
        ExactScoreSearchStructureLearner(),
        variable_type=Continuous,
    )

    assert {(edge.parent.name, edge.child.name) for edge in graph.edges()} == {
        ("A", "C"),
        ("B", "C"),
    }


def test_large_means_do_not_change_the_graph():
    rows = linear_gaussian_network()

    assert graph_of(
        rows + 1000.0, ExactScoreSearchStructureLearner(), variable_type=Continuous
    ) == graph_of(rows, ExactScoreSearchStructureLearner(), variable_type=Continuous)


def test_the_collider_is_recovered_from_columns_out_of_name_order():
    rows = linear_gaussian_collider()
    graph = graph_of(
        rows[list(reversed(rows.columns))],
        ExactScoreSearchStructureLearner(),
        variable_type=Continuous,
    )

    assert {(edge.parent.name, edge.child.name) for edge in graph.edges()} == {
        ("A", "C"),
        ("B", "C"),
    }


# %% tiers and edge constraints restrict the search


def test_tiers_putting_the_collider_first_keep_every_edge_out_of_it():
    graph = graph_of(
        linear_gaussian_collider(),
        ExactScoreSearchStructureLearner(),
        DomainCausalKnowledge(tiers=[["C"], ["A", "B"]]),
        variable_type=Continuous,
    )

    assert (
        {
            (edge.parent.name, edge.child.name)
            for edge in graph.edges()
            if edge.is_directed
        },
        {
            frozenset((edge.first.name, edge.second.name))
            for edge in graph.edges()
            if not edge.is_directed
        },
    ) == ({("C", "A"), ("C", "B")}, {frozenset("AB")})


def test_required_edges_in_a_cycle_raise():
    with pytest.raises(RequiredEdgesFormACycle):
        graph_of(
            linear_gaussian_collider(),
            ExactScoreSearchStructureLearner(),
            DomainCausalKnowledge(
                required_edges=[
                    KnownEdge(parent="A", child="C"),
                    KnownEdge(parent="C", child="A"),
                ]
            ),
            variable_type=Continuous,
        )


def test_more_variables_than_allowed_raise():
    with pytest.raises(TooManyVariablesToSearchExactly):
        graph_of(
            linear_gaussian_network(),
            ExactScoreSearchStructureLearner(maximum_variable_count=4),
            variable_type=Continuous,
        )
