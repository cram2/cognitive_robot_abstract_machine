"""
The causal graphs of a plan: the one whose vertices are the runs of its nodes, with the
edges :mod:`cramph.causal_edges` reads from the statechart and the conflicts between
motion tasks, and the one its actions declare between their variables.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

from typing_extensions import Iterable, Self

from coraplex.robot_plans.actions.base import Action, GoalWithBaseHeld
from cramph.causal_edges import (
    CausalEdgeFinder,
    WorldChanges,
    ContainmentEdges,
    ConditionEdges,
    CausalEdge,
    ObservationEdges,
    WorldAccessOfNodes,
    WorldStateEdges,
)
from cramph.node import StatechartNode
from cramph.node_runs import StatechartRuns
from cramph.state_history import NodeRun
from cramph.statechart import Statechart
from giskardpy.motion_statechart.conflict_edges import ConflictEdges
from krrood.parametrization.causal_relation import CausalEndpoint, OutcomeEndpoint
from krrood.probabilistic_models.causal_structure.graph import EdgeMark
from krrood.probabilistic_models.graph import DirectedAcyclicGraph

# %% conflicts between the tasks of different actions


@dataclass(kw_only=True)
class PlanConflictEdges(ConflictEdges):
    """
    :class:`~giskardpy.motion_statechart.conflict_edges.ConflictEdges` in a plan, where
    a goal ends below the action that holds it.
    """

    def belongs_to_a_goal(self, *, node: StatechartNode) -> bool:
        """
        Differs from :meth:`ConflictEdges.belongs_to_a_goal` in that an action is never
        part of a goal, even one that takes a goal pose, and a goal with the base held
        is, so the hold on the base belongs to the goal beside it.
        """
        if isinstance(node, GoalWithBaseHeld):
            return True
        return not isinstance(node, Action) and super().belongs_to_a_goal(node=node)


# %% the causal graph of a plan


@dataclass(kw_only=True)
class RunCausalGraph:
    """
    The causal graph whose vertices are the runs of a statechart's nodes, with the edges
    that say how the outcome of one run can decide that of another.
    """

    runs: StatechartRuns
    """
    The runs the vertices stand for.
    """

    world_access_of_nodes: WorldAccessOfNodes
    """
    What each node that ran does to the world.
    """

    edges: list[CausalEdge]
    """
    Every edge found.
    """

    @classmethod
    def from_statechart(
        cls,
        *,
        statechart: Statechart,
        sources: Iterable[CausalEdgeFinder] | None = None,
    ) -> RunCausalGraph:
        """
        :param statechart: A statechart that ran, at least in part.
        :param sources: The sources of edges, every kind of edge if None.
        :return: Its causal graph.
        """
        runs = StatechartRuns(statechart=statechart)
        access = WorldAccessOfNodes(runs=runs)
        sources = (
            [
                ContainmentEdges(),
                ConditionEdges(),
                ObservationEdges(),
                WorldStateEdges(),
                PlanConflictEdges(),
            ]
            if sources is None
            else sources
        )
        edges = [
            edge
            for source in sources
            for edge in source.find_edges(runs=runs, access=access)
        ]
        return cls(runs=runs, world_access_of_nodes=access, edges=edges)

    @cached_property
    def world_changes(self) -> WorldChanges:
        """
        :return: The changes the ended runs made to the world.
        """
        return WorldChanges.from_runs(runs=self.runs, access=self.world_access_of_nodes)

    def edges_into_run(self, *, run: NodeRun) -> list[CausalEdge]:
        """
        :param run: A run.
        :return: The edges whose effect is `run`.
        """
        return [edge for edge in self.edges if edge.effect == run]


# %% a path to the run where a failure started


@dataclass(frozen=True, kw_only=True)
class RootCause:
    """
    A run that caused a failure, and the edges from it to the run where the failure
    started.
    """

    causing_run: NodeRun
    """
    The run that caused the failure.
    """

    edges_to_origin: tuple[CausalEdge, ...]
    """
    The edges from :attr:`causing_run` to the run where the failure started, in order.
    """


# %% the causal graph the actions of a plan declare


@dataclass(frozen=True, kw_only=True)
class DeclaredVariable:
    """
    A variable an action of a plan declares in its causal relations, standing for that
    one action, so that the same variable of two actions is two variables.
    """

    action: Action
    """
    The action the variable belongs to, see :meth:`DeclaredCausalGraph.variable_of`.
    """

    endpoint: CausalEndpoint
    """
    The variable, as read from :attr:`action`.
    """


@dataclass(eq=False, kw_only=True)
class DeclaredCausalGraph(DirectedAcyclicGraph[DeclaredVariable]):
    """
    The directed causal relations the actions of a statechart declare, each an edge from
    its cause to its effect, between the variables of those actions.
    """

    @classmethod
    def from_statechart(cls, *, statechart: Statechart) -> Self:
        """
        :param statechart: A statechart holding a plan.
        :return: The relations every action of the plan declares, in the order the
            statechart holds the actions and each action declares them.
        """
        graph = cls()
        for action in statechart.nodes:
            if not isinstance(action, Action):
                continue
            graph.add_edges_from(
                edges=(
                    (
                        cls.variable_of(action=action, endpoint=relation.first),
                        cls.variable_of(action=action, endpoint=relation.second),
                    )
                    for relation in type(action).causal_relations
                    if (relation.mark_at_first, relation.mark_at_second)
                    == (EdgeMark.TAIL, EdgeMark.ARROW)
                )
            )
        return graph

    @staticmethod
    def variable_of(*, action: Action, endpoint: CausalEndpoint) -> DeclaredVariable:
        """
        :param action: An action declaring ``endpoint``.
        :param endpoint: A variable in a causal relation of ``action``.
        :return: The variable of ``action``; an outcome belongs to the nearest action
            holding ``action`` that declares it as well, such as a grasp holding the
            step closing its fingers, and to ``action`` itself if none does.
        """
        if not isinstance(endpoint, OutcomeEndpoint):
            return DeclaredVariable(action=action, endpoint=endpoint)
        owner = next(
            (
                holder
                for holder in action.path
                if isinstance(holder, Action)
                and any(
                    relation.second == endpoint
                    for relation in type(holder).causal_relations
                )
            ),
            action,
        )
        return DeclaredVariable(action=owner, endpoint=endpoint)

    def causes_of(self, *, effect: DeclaredVariable) -> list[DeclaredVariable]:
        """
        :param effect: A declared variable.
        :return: The variables acting on ``effect``, directly or through others, in the
            order they were declared; empty if no action declares ``effect``.
        """
        if effect not in self.indices:
            return []
        ancestors = self.ancestors(node=effect)
        return [variable for variable in self.nodes() if variable in ancestors]
