"""
Tests for best order score search and the backward phase of greedy equivalence search it
ends with.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest
from causallearn.graph.GeneralGraph import GeneralGraph
from causallearn.score.LocalScoreFunctionClass import LocalScoreClass
from causallearn.utils.GESUtils import score_g

from krrood.probabilistic_models.causal_structure.exceptions import (
    TooFewVariablesToScore,
)
from krrood.probabilistic_models.causal_structure.graph import CausalGraph, GraphEdge
from krrood.probabilistic_models.causal_structure.hidden_variable_graph import (
    DirectedGraphWithHiddenNodes,
)
from krrood.probabilistic_models.causal_structure.learning import (
    BackwardEquivalenceSearch,
    BestOrderScoreSearchStructureLearner,
    GraphScore,
)

from .structural_causal_models import collider, season_fork
from .test_learning import graph_of

# %% the backward phase


def complete_graph_over(names: list[str]) -> GeneralGraph:
    """
    :return: The graph joining every pair of the names by an undirected edge, as
        causal-learn holds it.
    """
    nodes = [DirectedGraphWithHiddenNodes.node_named(name=name) for name in names]
    return CausalGraph.from_edges(
        nodes=nodes,
        edges=[
            GraphEdge.undirected_edge(first=first, second=second)
            for first, second in itertools.combinations(nodes, 2)
        ],
    ).to_causal_learn_graph()


def cost_of(graph: GeneralGraph, levels: np.ndarray) -> float:
    """
    :return: The graph's BDeu score as causal-learn's search minimizes it.
    """
    score = GraphScore.BAYESIAN_DIRICHLET_EQUIVALENT_UNIFORM
    return score_g(
        levels,
        graph,
        LocalScoreClass(
            data=levels, local_score_fun=score.local_score_function, parameters=None
        ),
        None,
    )


def test_the_backward_phase_only_removes_edges_and_never_worsens_the_score():
    rows = collider()
    levels = rows.to_numpy()
    complete = complete_graph_over(list(rows.columns))

    improved = BackwardEquivalenceSearch(
        levels=levels, score=GraphScore.BAYESIAN_DIRICHLET_EQUIVALENT_UNIFORM
    ).improve(equivalence_class=complete)

    names = list(rows.columns)
    removed_only = np.all((improved.graph != 0) <= (complete.graph != 0))
    adjacencies = {
        frozenset((names[first], names[second]))
        for first, second in np.argwhere(np.triu(improved.graph != 0, k=1))
    }
    assert (
        bool(removed_only),
        cost_of(improved, levels) <= cost_of(complete, levels),
        adjacencies,
    ) == (True, True, {frozenset("AC"), frozenset("BC")})


# %% learning


def test_the_collider_is_recovered():
    graph = graph_of(collider(), BestOrderScoreSearchStructureLearner())

    a, b, c = (graph.node(name=name) for name in "ABC")
    assert set(graph.edges()) == {
        GraphEdge.directed_edge(parent=a, child=c),
        GraphEdge.directed_edge(parent=b, child=c),
    }


def test_one_seed_learns_one_graph():
    rows = pd.DataFrame(
        np.random.default_rng(3).integers(0, 3, (400, 5)),
        columns=[f"V{index}" for index in range(5)],
    )
    learner = BestOrderScoreSearchStructureLearner(seed=4)

    assert set(graph_of(rows, learner).edges()) == set(graph_of(rows, learner).edges())


def test_two_variables_are_too_few_to_score():
    with pytest.raises(TooFewVariablesToScore):
        graph_of(
            season_fork()[["season", "ice_cream_sales"]],
            BestOrderScoreSearchStructureLearner(),
        )
