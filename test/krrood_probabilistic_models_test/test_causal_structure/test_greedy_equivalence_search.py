"""
Tests for greedy equivalence search's forward and backward phases, which learn the graph
causal-learn's search learns.
"""

from __future__ import annotations

import pandas as pd
import pytest
from causallearn.search.ScoreBased.GES import ges
from krrood.random_events.variable import Continuous, Integer
from typing_extensions import Callable

from krrood.probabilistic_models.causal_structure.learning import (
    GraphScore,
    GreedyEquivalenceSearchStructureLearner,
)

from .structural_causal_models import linear_gaussian_network, measured_confounder
from .test_learning import graph_of

# %% against causal-learn's search


@pytest.mark.parametrize(
    "rows_of, score, variable_type",
    [
        (
            linear_gaussian_network,
            GraphScore.BAYESIAN_INFORMATION_CRITERION,
            Continuous,
        ),
        (
            measured_confounder,
            GraphScore.BAYESIAN_DIRICHLET_EQUIVALENT_UNIFORM,
            Integer,
        ),
    ],
    ids=["BIC", "BDeu"],
)
def test_the_search_learns_the_graph_causal_learns_search_learns(
    rows_of: Callable[[], pd.DataFrame],
    score: GraphScore,
    variable_type: type[Continuous | Integer],
):
    rows = rows_of()
    learner = GreedyEquivalenceSearchStructureLearner(score=score)
    graph = graph_of(rows, learner, variable_type=variable_type)
    expected = ges(
        learner.encode(columns=rows),
        score,
        node_names=list(rows.columns),
        parameters=learner.score_parameters,
    )["G"]

    assert graph.to_causal_learn_graph().graph.tolist() == expected.graph.tolist()
