"""
Tests for learning a mixed graph by causal additive models with unobserved variables.
"""

from __future__ import annotations

import numpy as np
import pytest
from krrood.random_events.variable import Continuous

from krrood.probabilistic_models.causal_structure.domain_causal_knowledge import (
    DomainCausalKnowledge,
    KnownEdge,
)
from krrood.probabilistic_models.causal_structure.exceptions import (
    UnsupportedEdgeConstraints,
)
from krrood.probabilistic_models.causal_structure.learning import (
    AdditiveRegression,
    CausalAdditiveModelWithUnobservedVariablesStructureLearner,
    KnowledgeKind,
)

from . import ancestral_graphs, structural_causal_models
from .test_learning import graph_of
from .test_mixed_graph import named_edges

# %% what it learns


def test_the_causes_of_a_nonlinear_collider_are_found():
    learned = graph_of(
        structural_causal_models.nonlinear_collider(),
        CausalAdditiveModelWithUnobservedVariablesStructureLearner(),
        variable_type=Continuous,
    )

    assert named_edges(learned) == {("A", "-->", "C"), ("B", "-->", "C")}


def test_a_hidden_common_cause_of_nonlinear_children_is_learned_as_its_latent_projection():
    learned = graph_of(
        structural_causal_models.nonlinear_hidden_confounder_of_a_child(),
        CausalAdditiveModelWithUnobservedVariablesStructureLearner(),
        variable_type=Continuous,
    )

    assert named_edges(learned) == named_edges(
        ancestral_graphs.hidden_confounder_of_a_child().latent_projection()
    )


# %% the additive regression


def test_a_column_explained_by_nothing_is_its_own_residual():
    columns = np.random.default_rng(0).standard_normal((100, 2))

    residual = AdditiveRegression().residual(
        columns=columns, explained=0, explanatory=set()
    )

    assert np.array_equal(residual, columns[:, 0])


def test_a_sum_of_smooth_functions_leaves_only_the_noise():
    random_state = np.random.default_rng(0)
    causes = random_state.uniform(-2, 2, (1000, 2))
    noise = 0.1 * random_state.standard_normal(1000)
    columns = np.column_stack(
        [causes, np.sin(2 * causes[:, 0]) + causes[:, 1] ** 2 + noise]
    )

    residual = AdditiveRegression().residual(
        columns=columns, explained=2, explanatory={0, 1}
    )

    assert np.std(residual) == pytest.approx(np.std(noise), rel=0.1)


# %% refusals


@pytest.mark.parametrize(
    "domain_knowledge, kind",
    [
        (DomainCausalKnowledge(tiers=[["A"], ["B", "C"]]), KnowledgeKind.TIERS),
        (
            DomainCausalKnowledge(required_edges=[KnownEdge(parent="A", child="B")]),
            KnowledgeKind.REQUIRED_EDGES,
        ),
        (
            DomainCausalKnowledge(forbidden_edges=[KnownEdge(parent="B", child="A")]),
            KnowledgeKind.FORBIDDEN_EDGES,
        ),
    ],
)
def test_tiers_and_required_or_forbidden_edges_are_refused(
    domain_knowledge: DomainCausalKnowledge, kind: KnowledgeKind
):
    with pytest.raises(UnsupportedEdgeConstraints) as refusal:
        graph_of(
            structural_causal_models.nonlinear_hidden_confounder_of_a_child(),
            CausalAdditiveModelWithUnobservedVariablesStructureLearner(),
            domain_knowledge,
            variable_type=Continuous,
        )

    assert refusal.value.kind is kind
