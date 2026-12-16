from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
import pytest
from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.exceptions import InterfaceInstantiationError
from typing_extensions import Self

from krrood.probabilistic_models.causal_structure.discretization import Discretizer

from krrood.probabilistic_models.causal_structure.exceptions import (
    InvalidAdjustmentSet,
)
from krrood.probabilistic_models.causal_structure.graph import (
    CausalGraph,
    GraphNode,
)
from krrood.probabilistic_models.causal_structure.identification import (
    AdjustmentCheck,
    AdjustmentSet,
    AdjustmentSelector,
    DeclaredAdjustmentPolicy,
    IdentifiedEffect,
    InvalidAdjustmentReason,
    InvalidDeclaredAdjustmentRefusal,
    InvalidDeclaredAdjustmentRepair,
    PartiallyIdentifiedEffect,
    UnidentifiedEffect,
    UnidentifiedReason,
)

from .graphs import (
    cause_with_a_child,
    confounded,
    directed_cycle,
    effect_with_a_child,
    m_bias,
    mediated,
    proxied_confounder,
    two_step_back_door,
    undirected_cause_and_effect,
    undirected_chain,
    undirected_parent,
    without_member_graphs,
)

# %% the adjustment criterion in one graph


def nodes_of(graph: CausalGraph, names: set[str]) -> frozenset[GraphNode]:
    """
    :param graph: A graph.
    :param names: The names of some of its nodes.
    :return: Those nodes.
    """
    return frozenset(graph.node(name=name) for name in names)


def adjustment_of(graph: CausalGraph, names: set[str]) -> AdjustmentSet:
    """
    :param graph: A graph.
    :param names: The names of some of its nodes.
    :return: The set adjusting for those nodes.
    """
    return AdjustmentSet(nodes=nodes_of(graph, names))


def identify(
    graph: CausalGraph,
    eligible: set[str],
    rows: pd.DataFrame | None = None,
    cause: str = "X",
    effect: str = "Y",
):
    """
    :param graph: A graph.
    :param eligible: The names of the nodes that may be adjusted for.
    :param rows: Training rows to rank the valid sets by.
    :param cause: The name of the cause.
    :param effect: The name of the effect.
    :return: What the graph says about the effect of the cause on the effect.
    """
    return AdjustmentSelector(graph=graph).identify(
        cause=graph.node(name=cause),
        effect=graph.node(name=effect),
        eligible=set(nodes_of(graph, eligible)),
        training_rows=rows,
    )


def failure_of(
    graph: CausalGraph, adjustment: set[str]
) -> InvalidAdjustmentReason | None:
    """
    :param graph: A graph without undirected edges.
    :param adjustment: The adjustment set to check for the effect of X on Y.
    :return: Why the set fails the adjustment criterion, or ``None`` if it passes.
    """
    [member] = graph.member_graphs()
    return AdjustmentCheck(
        member_graph=member, cause=graph.node(name="X"), effect=graph.node(name="Y")
    ).failure_reason(adjustment=adjustment_of(graph, adjustment))


@pytest.mark.parametrize(
    "graph, adjustment, reason",
    [
        (confounded(), {"Z"}, None),
        (confounded(), set(), InvalidAdjustmentReason.LEAVES_NON_CAUSAL_PATH_OPEN),
        (mediated(), set(), None),
        (mediated(), {"M"}, InvalidAdjustmentReason.CONTAINS_FORBIDDEN_NODE),
        (cause_with_a_child(), {"C"}, None),
        (effect_with_a_child(), {"D"}, InvalidAdjustmentReason.CONTAINS_FORBIDDEN_NODE),
        (m_bias(), set(), None),
        (m_bias(), {"M"}, InvalidAdjustmentReason.LEAVES_NON_CAUSAL_PATH_OPEN),
        (m_bias(), {"M", "A"}, None),
        (
            proxied_confounder(),
            {"E"},
            InvalidAdjustmentReason.LEAVES_NON_CAUSAL_PATH_OPEN,
        ),
        (proxied_confounder(), {"N"}, None),
        (proxied_confounder(), {"N", "E"}, None),
        (confounded(), {"X", "Z"}, InvalidAdjustmentReason.CONTAINS_CAUSE_OR_EFFECT),
    ],
    ids=[
        "confounder_is_valid",
        "confounded_without_adjustment_is_open",
        "mediated_needs_no_adjustment",
        "mediator_is_forbidden",
        "child_of_cause_off_the_causal_path_is_valid",
        "child_of_effect_is_forbidden",
        "m_bias_needs_no_adjustment",
        "m_bias_collider_opens_a_path",
        "m_bias_collider_with_its_parent_is_valid",
        "proxy_alone_is_not_valid",
        "confounder_behind_a_proxy_is_valid",
        "confounder_with_its_proxy_is_valid",
        "cause_is_not_an_adjustment",
    ],
)
def test_adjustment_criterion(
    graph: CausalGraph, adjustment: set[str], reason: InvalidAdjustmentReason | None
):
    assert failure_of(graph, adjustment) is reason


# %% choosing an adjustment set


def test_confounder_is_the_adjustment_set():
    graph = confounded()

    assert identify(graph, {"Z"}) == IdentifiedEffect(
        adjustment=adjustment_of(graph, {"Z"})
    )


def test_proxied_confounder_is_chosen_over_its_proxy():
    graph = proxied_confounder()

    assert identify(graph, {"N", "E"}) == IdentifiedEffect(
        adjustment=adjustment_of(graph, {"N"})
    )


@pytest.fixture
def two_step_back_door_rows() -> pd.DataFrame:
    """
    :return: Rows of :func:`two_step_back_door` in which A splits the rows into twelve
        cells of five rows each with the cause, B into four of fifteen.
    """
    return pd.DataFrame(
        {
            "X": [position % 2 for position in range(60)],
            "A": [(position // 2) % 6 for position in range(60)],
            "B": [(position // 4) % 2 for position in range(60)],
            "Y": [0] * 60,
        }
    )


def test_support_ranking_prefers_populated_cells(two_step_back_door_rows: pd.DataFrame):
    """
    A and B each block the one back-door path; B leaves more rows in each cell.
    """
    graph = two_step_back_door()

    assert identify(graph, {"A", "B"}, two_step_back_door_rows) == IdentifiedEffect(
        adjustment=adjustment_of(graph, {"B"})
    )


@dataclass(kw_only=True)
class FitCountingDiscretizer(Discretizer):
    """
    A discretizer that counts how often it is fitted.
    """

    fit_count: int = 0
    """
    How often :meth:`fit` was called.
    """

    @called_positionally
    def fit(self, rows: pd.DataFrame, labels: None = None) -> Self:
        self.fit_count += 1
        return super().fit(rows, labels)


def test_ranking_the_valid_sets_discretizes_the_training_rows_once(
    two_step_back_door_rows: pd.DataFrame,
):
    """
    The three valid sets {A}, {B} and {A, B} are ranked from one discretization.
    """
    graph = two_step_back_door()
    discretizer = FitCountingDiscretizer()

    AdjustmentSelector(graph=graph, discretizer=discretizer).identify(
        cause=graph.node(name="X"),
        effect=graph.node(name="Y"),
        eligible=set(nodes_of(graph, {"A", "B"})),
        training_rows=two_step_back_door_rows,
    )

    assert discretizer.fit_count == 1


# %% an equivalence class that does not settle the effect


def test_undirected_edge_gives_partial_identification():
    graph = undirected_parent()

    assert identify(graph, {"A"}) == PartiallyIdentifiedEffect(
        parent_sets=[AdjustmentSet(), adjustment_of(graph, {"A"})],
        includes_member_without_causal_path=False,
    )


def test_effect_may_be_parent_of_cause():
    assert identify(undirected_cause_and_effect(), set()) == PartiallyIdentifiedEffect(
        parent_sets=[AdjustmentSet()],
        includes_member_without_causal_path=True,
    )


def test_graph_without_member_graphs_leaves_the_effect_unidentified():
    identification = identify(
        without_member_graphs(), {"C", "D"}, cause="A", effect="B"
    )

    assert identification == UnidentifiedEffect(
        reason=UnidentifiedReason.NO_MEMBER_GRAPH
    )


def test_graph_whose_directed_edges_form_a_cycle_leaves_the_effect_unidentified():
    identification = identify(directed_cycle(), {"C"}, cause="A", effect="B")

    assert identification == UnidentifiedEffect(
        reason=UnidentifiedReason.NO_MEMBER_GRAPH
    )


def test_too_many_member_graphs_leave_the_effect_unidentified():
    graph = undirected_chain(3)
    graph.maximum_member_graphs = len(graph.nodes()) - 1

    identification = identify(graph, {"N1", "N2"}, cause="N0", effect="N3")

    assert identification == UnidentifiedEffect(
        reason=UnidentifiedReason.TOO_MANY_MEMBER_GRAPHS
    )


# %% what an identification offers to adjust for


def test_identified_effect_offers_its_one_set():
    graph = confounded()
    adjustment = adjustment_of(graph, {"Z"})
    identification = IdentifiedEffect(adjustment=adjustment)

    assert (
        identification.candidate_adjustments,
        identification.is_identified,
        identification.includes_no_effect,
    ) == ([adjustment], True, False)


def test_partially_identified_effect_offers_every_parent_set():
    identification = identify(undirected_cause_and_effect(), set())

    assert (
        identification.candidate_adjustments,
        identification.is_identified,
        identification.includes_no_effect,
    ) == (
        identification.parent_sets,
        False,
        identification.includes_member_without_causal_path,
    )


def test_unidentified_effect_offers_nothing():
    identification = UnidentifiedEffect(reason=UnidentifiedReason.NO_MEMBER_GRAPH)

    assert (
        identification.candidate_adjustments,
        identification.is_identified,
        identification.includes_no_effect,
    ) == ([], False, False)


# %% checking a declared adjustment set


def test_declared_mediator_is_refused():
    graph = mediated()

    with pytest.raises(InvalidAdjustmentSet) as refusal:
        AdjustmentSelector(graph=graph).check_declared(
            cause=graph.node(name="X"),
            effect=graph.node(name="Y"),
            declared=adjustment_of(graph, {"M"}),
        )

    assert refusal.value.reason is InvalidAdjustmentReason.CONTAINS_FORBIDDEN_NODE


def test_declared_confounder_is_accepted():
    graph = confounded()

    identification = AdjustmentSelector(graph=graph).check_declared(
        cause=graph.node(name="X"),
        effect=graph.node(name="Y"),
        declared=adjustment_of(graph, {"Z"}),
    )

    assert identification == IdentifiedEffect(adjustment=adjustment_of(graph, {"Z"}))


# %% what to do with a declared adjustment set


@pytest.mark.parametrize(
    "graph, declared, eligible, kept",
    [
        (confounded(), {"Z"}, {"Z"}, {"Z"}),
        (m_bias(), {"M", "A"}, {"M", "A", "B"}, {"M", "A"}),
        (proxied_confounder(), {"E"}, {"N", "E"}, {"N", "E"}),
        (mediated(), {"M"}, {"M"}, set()),
    ],
    ids=[
        "valid_declared_set_is_kept",
        "valid_declared_set_is_kept_over_a_smaller_one",
        "proxy_is_kept_and_its_confounder_added",
        "forbidden_declared_node_is_dropped",
    ],
)
def test_a_repair_keeps_a_declared_set_as_far_as_the_graph_allows(
    graph: CausalGraph, declared: set[str], eligible: set[str], kept: set[str]
):
    identification = InvalidDeclaredAdjustmentRepair().identify(
        selector=AdjustmentSelector(graph=graph),
        cause=graph.node(name="X"),
        effect=graph.node(name="Y"),
        declared=adjustment_of(graph, declared),
        eligible=set(nodes_of(graph, eligible)),
    )

    assert identification == IdentifiedEffect(adjustment=adjustment_of(graph, kept))


def test_a_repair_ranks_its_valid_sets_from_one_discretization(
    two_step_back_door_rows: pd.DataFrame,
):
    """
    The empty declared set leaves the back-door path open; the repair ranks {A}, {B} and
    {A, B} from one discretization.
    """
    graph = two_step_back_door()
    discretizer = FitCountingDiscretizer()

    InvalidDeclaredAdjustmentRepair().identify(
        selector=AdjustmentSelector(graph=graph, discretizer=discretizer),
        cause=graph.node(name="X"),
        effect=graph.node(name="Y"),
        declared=AdjustmentSet(),
        eligible=set(nodes_of(graph, {"A", "B"})),
        training_rows=two_step_back_door_rows,
    )

    assert discretizer.fit_count == 1


def test_the_declared_adjustment_policy_is_an_interface():
    with pytest.raises(InterfaceInstantiationError):
        DeclaredAdjustmentPolicy()


def test_a_refusal_raises_for_an_invalid_declared_set():
    graph = mediated()

    with pytest.raises(InvalidAdjustmentSet):
        InvalidDeclaredAdjustmentRefusal().identify(
            selector=AdjustmentSelector(graph=graph),
            cause=graph.node(name="X"),
            effect=graph.node(name="Y"),
            declared=adjustment_of(graph, {"M"}),
            eligible=set(nodes_of(graph, {"M"})),
        )


# %% ordering adjustment sets


def test_smaller_adjustment_sets_come_first_then_by_their_names():
    graph = confounded()
    by_size_then_name = [
        AdjustmentSet(),
        adjustment_of(graph, {"Y"}),
        adjustment_of(graph, {"X", "Z"}),
    ]
    assert sorted(reversed(by_size_then_name)) == by_size_then_name
