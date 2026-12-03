"""
The diagnoses of a plan failure: each says how the run where the failure started failed,
and which other runs caused it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

from typing_extensions import TYPE_CHECKING, Any, Self

from coraplex.plans.failure_diagnosis.causal_graph import RootCause
from coraplex.plans.failure_diagnosis.counterfactual import StallCounterfactual
from coraplex.plans.failures import PlanFailure
from coraplex.robot_plans.actions.base import Action
from cramph.composites import StatementNode
from cramph.data_types import LifeCycleValue
from cramph.node import StatechartNode
from cramph.state_history import NodeRun
from cramph.world_access import WorldAccess
from coraplex.datastructures.enums import GraspOutcome
from coraplex.robot_plans.actions.core.pick_up import GraspingAction
from giskardpy.motion_statechart.exceptions import ObjectNotHeldError
from giskardpy.motion_statechart.monitors.grasp_monitors import HoldingObject
from krrood.parametrization.causal_relation import (
    CausalEndpoint,
    FieldChainEndpoint,
    OutcomeEndpoint,
)
from krrood.patterns.classproperty import classproperty
from krrood.patterns.identifier_and_name import HasName
from krrood_spatial_math.spatial_types import Pose3Dimensional
from semantic_digital_twin.world_description.degree_of_freedom import DegreeOfFreedom

if TYPE_CHECKING:
    from coraplex.plans.failure_diagnosis.diagnosis import FailureDiagnoser

# %% what a diagnosis could say about the cause


class Verdict(StrEnum):
    """
    What a diagnosis could say about the cause.
    """

    ONE_CAUSING_NODE = "one other node caused it"
    SEVERAL_CANDIDATES = "one of several other nodes caused it"
    NO_OTHER_NODE = "no other node explains it"


# %% a diagnosis


@dataclass(kw_only=True)
class FailureDiagnosis(PlanFailure, ABC):
    """
    Why a run of a plan failed, in terms of other runs.

    Each subclass is one way the run where the failure started can fail.
    """

    reported_run: NodeRun
    """
    The run the failure was reported for.
    """

    origin_run: NodeRun
    """
    The run where the failure started.
    """

    root_causes: list[RootCause]
    """
    The runs that caused the failure, the most likely first.
    """

    @classmethod
    @abstractmethod
    def diagnose_if_failed_this_way(
        cls, *, reported_run: NodeRun, origin_run: NodeRun, diagnoser: FailureDiagnoser
    ) -> Self | None:
        """
        :param reported_run: A run a failure is reported for.
        :param origin_run: The run where that failure started.
        :param diagnoser: The diagnoser of the statechart the runs belong to.
        :return: The diagnosis of the failure if `origin_run` failed this way, else
            None.
        """

    @classproperty
    @abstractmethod
    def failure_description(cls) -> str:
        """
        :return: How the origin failed, as the verb phrase following it.
        """

    @property
    def verdict(self) -> Verdict:
        """
        :return: What this diagnosis could say about the cause.
        """
        causing_nodes = {root.causing_run.node for root in self.root_causes}
        if not causing_nodes:
            return Verdict.NO_OTHER_NODE
        if len(causing_nodes) == 1:
            return Verdict.ONE_CAUSING_NODE
        return Verdict.SEVERAL_CANDIDATES

    def degrees_of_freedom_left_by_earlier_nodes(
        self, *, access: WorldAccess
    ) -> frozenset[DegreeOfFreedom]:
        """
        :param access: What the node of :attr:`origin_run` does to the world.
        :return: What :attr:`origin_run` read whose state its statechart was given from
            before it.
        """
        return access.read_degrees_of_freedom

    @staticmethod
    def describe_run(*, run: NodeRun) -> str:
        """
        :param run: A run.
        :return: `run`, with the action holding its node if that is another node.
        """
        action = Action.enclosing_action_of(node=run.node)
        if action is None or action is run.node:
            return str(run)
        return f"{run} in {action.name}"

    def report_lines(self) -> list[str]:
        """
        :return: The reported run, the origin run and how it failed, one per line.
        """
        return [
            f"reported {self.describe_run(run=self.reported_run)}",
            f"origin   {self.describe_run(run=self.origin_run)} "
            f"{self.failure_description}",
        ]

    def error_message(self) -> str:
        """
        :return: The reported run, the origin run and how it failed, the verdict and
            each cause with the edges from it to the origin run, one per line.
        """
        lines = [*self.report_lines(), f"verdict  {self.verdict.value}"]
        for rank, root in enumerate(self.root_causes, start=1):
            lines.append(f"cause {rank}  {self.describe_run(run=root.causing_run)}")
            lines.extend(
                f"           {edge.cause.node.name} {edge.describe_relation()} "
                f"{edge.effect.node.name}"
                for edge in root.edges_to_origin
            )
        return "\n".join(lines)

    def suggest_correction(self) -> str:
        if not self.root_causes:
            return ""
        return "Repair the node of the first cause before trying the failed one again."


# %% a declared cause and its value


class MissingCauseValue(StrEnum):
    """
    What it means that a declared cause has no value in a run.
    """

    QUALITY_NOT_DESCRIBED = "unknown for this object"
    """
    The description of the object has no value for the quality.
    """

    PARAMETER_NOT_SET = "not set, so the robot's default applies"
    """
    The action left the parameter unset.
    """


@dataclass(kw_only=True, frozen=True)
class DeclaredCause:
    """
    A variable an action declares as a cause of one of its outcomes, with its value in a
    run.
    """

    endpoint: FieldChainEndpoint
    """
    The declared cause.
    """

    bearer_name: str
    """
    The name of the object whose variable the cause is.
    """

    value: Any
    """
    Its value for the action that ran; None if it has none.
    """

    missing_value: MissingCauseValue
    """
    What it means if :attr:`value` is None.
    """

    effects: tuple[CausalEndpoint, ...]
    """
    The variables and outcomes it acts on directly.
    """

    @classmethod
    def all_of(cls, *, outcome: StrEnum, actions: list[Action]) -> list[Self]:
        """
        :param outcome: An outcome some of ``actions`` declare causes of.
        :param actions: Actions that ran.
        :return: Every variable each of ``actions`` declares as a direct or an indirect
            cause of ``outcome``, with its value for that action, in the order the action
            declares them.
        """
        effect = OutcomeEndpoint(outcome=outcome)
        causes = []
        for action in actions:
            graph = type(action).causal_graph
            if effect not in graph.indices:
                continue
            ancestors = graph.ancestors(effect)
            causes.extend(
                cls.read_from(
                    endpoint=cause,
                    action=action,
                    effects=tuple(graph.successors(cause)),
                )
                for cause in graph.nodes()
                if cause in ancestors and isinstance(cause, FieldChainEndpoint)
            )
        return causes

    @classmethod
    def read_from(
        cls,
        *,
        endpoint: FieldChainEndpoint,
        action: Action,
        effects: tuple[CausalEndpoint, ...],
    ) -> Self:
        """
        :param endpoint: A cause ``action`` declares.
        :param action: An action that ran.
        :param effects: The variables and outcomes the cause acts on directly.
        :return: The cause with its value for ``action``; without a value, a parameter
            of a plan node is left unset and a quality of another object is unknown.
        """
        bearer = endpoint.bearer(instance=action)
        return cls(
            endpoint=endpoint,
            bearer_name=cls.name_of(bearer=bearer),
            value=endpoint.value_of(instance=action),
            missing_value=(
                MissingCauseValue.PARAMETER_NOT_SET
                if isinstance(bearer, StatechartNode)
                else MissingCauseValue.QUALITY_NOT_DESCRIBED
            ),
            effects=effects,
        )

    @staticmethod
    def name_of(*, bearer: Any) -> str:
        """
        :param bearer: An object a cause belongs to.
        :return: Its name, or the name of its class if it has none.
        """
        if isinstance(bearer, (HasName, StatechartNode)):
            return str(bearer.name)
        return type(bearer).__name__

    @staticmethod
    def describe_value(*, value: Any) -> str:
        """
        :param value: The value of a cause.
        :return: ``value`` in words: a number to three significant digits, a pose as
            its position in the frame it is given in.
        """
        if isinstance(value, float):
            return f"{value:.3g}"
        if isinstance(value, Pose3Dimensional):
            x, y, z = (coordinate * 100 for coordinate in value.position.to_np()[:3])
            return (
                f"({x:.1f}, {y:.1f}, {z:.1f}) cm from the origin of "
                f"{value.reference_frame.name}"
            )
        return str(value)

    def __str__(self) -> str:
        """
        :return: The cause, the object bearing it and its value, in words, or what it
            means that it has none.
        """
        value = (
            self.missing_value
            if self.value is None
            else self.describe_value(value=self.value)
        )
        return (
            f"{self.endpoint.variable_name.replace('_', ' ')} of {self.bearer_name}: "
            f"{value}"
        )


# %% the ways the origin of a failure can fail


@dataclass(kw_only=True)
class TaskStalled(FailureDiagnosis):
    """
    The origin is a motion task that stopped approaching its goal.
    """

    counterfactual: StallCounterfactual | None = None
    """
    What trying the task again, free to move what an earlier node left or with its
    joints moved away from the position limits blocking it, showed; None if it was not
    tried again.
    """

    @classmethod
    def diagnose_if_failed_this_way(
        cls, *, reported_run: NodeRun, origin_run: NodeRun, diagnoser: FailureDiagnoser
    ) -> Self | None:
        if origin_run.node not in diagnoser.stalled_nodes:
            return None
        root_causes, counterfactual = diagnoser.find_causes_of_stall(stalled=origin_run)
        return cls(
            reported_run=reported_run,
            origin_run=origin_run,
            root_causes=root_causes,
            counterfactual=counterfactual,
        )

    @classproperty
    def failure_description(cls) -> str:
        return "stopped approaching its goal"

    def degrees_of_freedom_left_by_earlier_nodes(
        self, *, access: WorldAccess
    ) -> frozenset[DegreeOfFreedom]:
        """
        Differs from
        :meth:`FailureDiagnosis.degrees_of_freedom_left_by_earlier_nodes` in leaving
        out what the task moves or holds itself.
        """
        return access.read_degrees_of_freedom - access.moved_or_held_degrees_of_freedom

    def report_lines(self) -> list[str]:
        lines = super().report_lines()
        if self.counterfactual is not None:
            lines.append(f"trial    {self.counterfactual.value}")
        return lines


@dataclass(kw_only=True)
class TaskCollided(FailureDiagnosis):
    """
    The origin moved bodies closer to each other than collision avoidance allows.
    """

    @classmethod
    def diagnose_if_failed_this_way(
        cls, *, reported_run: NodeRun, origin_run: NodeRun, diagnoser: FailureDiagnoser
    ) -> Self | None:
        if origin_run.node not in diagnoser.colliding_nodes:
            return None
        return cls(
            reported_run=reported_run,
            origin_run=origin_run,
            root_causes=diagnoser.find_causes_of_collision(colliding=origin_run),
        )

    @classproperty
    def failure_description(cls) -> str:
        return "brought bodies closer than collision avoidance allows"


@dataclass(kw_only=True)
class StatementRanOutOfCandidates(FailureDiagnosis):
    """
    The origin is an underspecified statement none of whose candidates succeeded.
    """

    @classmethod
    def diagnose_if_failed_this_way(
        cls, *, reported_run: NodeRun, origin_run: NodeRun, diagnoser: FailureDiagnoser
    ) -> Self | None:
        if not isinstance(origin_run.node, StatementNode):
            return None
        return cls(
            reported_run=reported_run,
            origin_run=origin_run,
            root_causes=diagnoser.find_causes_shared_by_candidates(
                statement=origin_run
            ),
        )

    @classproperty
    def failure_description(cls) -> str:
        return "ran out of candidates to try"


@dataclass(kw_only=True)
class NodeFailedByACondition(FailureDiagnosis):
    """
    The origin was failed or interrupted by a condition reading another node.
    """

    @classmethod
    def diagnose_if_failed_this_way(
        cls, *, reported_run: NodeRun, origin_run: NodeRun, diagnoser: FailureDiagnoser
    ) -> Self | None:
        if not diagnoser.edges_from_conditions_that_ended(run=origin_run):
            return None
        return cls(
            reported_run=reported_run,
            origin_run=origin_run,
            root_causes=diagnoser.find_causes_of_failing_condition(run=origin_run),
        )

    @classproperty
    def failure_description(cls) -> str:
        return "was failed by a condition reading another node"


@dataclass(kw_only=True)
class NodeFailedOnItsOwn(FailureDiagnosis):
    """
    The origin failed on what it observed itself; this way of failing applies to every
    origin.
    """

    @classmethod
    def diagnose_if_failed_this_way(
        cls, *, reported_run: NodeRun, origin_run: NodeRun, diagnoser: FailureDiagnoser
    ) -> Self:
        return cls(
            reported_run=reported_run,
            origin_run=origin_run,
            root_causes=diagnoser.find_causes_of_observation(run=origin_run),
        )

    @classproperty
    def failure_description(cls) -> str:
        return "failed on what it observed itself"


@dataclass(kw_only=True)
class GraspDidNotHoldObject(FailureDiagnosis):
    """
    The origin watched a grasp whose fingers closed nearly as far as they do with
    nothing between them: they did not hold the object, whether they missed it or it
    slipped out.
    """

    not_held: ObjectNotHeldError
    """
    What the motion reported: the monitor of the grasp and where the fingertips stood.
    """

    grasp: GraspingAction | None
    """
    The grasp whose closing step the origin watched; None if no grasp holds it.
    """

    running_action_run: NodeRun | None
    """
    The run of the innermost action that was running when the origin saw it; None if
    none was.
    """

    was_held: bool
    """
    Whether the fingers held the object at some point before the origin saw them not
    hold it, as the grasp's :class:`HoldingObject` monitor succeeding records.
    """

    declared_causes: list[DeclaredCause]
    """
    The causes of the object being held that the actions of the causing runs declare,
    with their values in this run.
    """

    @classmethod
    def diagnose_if_failed_this_way(
        cls, *, reported_run: NodeRun, origin_run: NodeRun, diagnoser: FailureDiagnoser
    ) -> Self | None:
        not_held = next(
            (
                report
                for report in diagnoser.objects_not_held
                if report.still_grasping is origin_run.node
            ),
            None,
        )
        if not_held is None:
            return None
        root_causes = diagnoser.find_causes_of_observation(run=origin_run)
        actions = list(
            dict.fromkeys(
                node
                for root in root_causes
                for node in [
                    *reversed(root.causing_run.node.path),
                    root.causing_run.node,
                    *root.causing_run.node.descendants,
                ]
                if isinstance(node, Action)
            )
        )
        return cls(
            reported_run=reported_run,
            origin_run=origin_run,
            root_causes=root_causes,
            not_held=not_held,
            grasp=next(
                (
                    node
                    for node in not_held.still_grasping.closing_step.path
                    if isinstance(node, GraspingAction)
                ),
                None,
            ),
            running_action_run=diagnoser.innermost_action_run_at(
                tick=origin_run.last_tick
            ),
            was_held=any(
                isinstance(run.node, HoldingObject)
                and run.node.still_grasping is not_held.still_grasping
                and run.final_state is LifeCycleValue.SUCCEEDED
                and run.last_tick <= origin_run.last_tick
                for run in diagnoser.runs.all_runs
            ),
            declared_causes=DeclaredCause.all_of(
                outcome=GraspOutcome.OBJECT_HELD, actions=actions
            ),
        )

    @classproperty
    def failure_description(cls) -> str:
        return "saw the fingers not hold the object they closed on"

    @property
    def never_held(self) -> bool:
        """
        :return: Whether the fingers never held the object, rather than letting it slip
            out after holding it.
        """
        return not self.was_held

    def error_message(self) -> str:
        """
        Differs from :meth:`FailureDiagnosis.error_message` in saying in plain sentences
        what happened to the object, where the fingertips stood, which step set up the
        grasp, and each declared cause of the object being held with its value, the
        causes acting through another one listed under it.
        """
        monitor = self.not_held.still_grasping
        held_object = (
            "object"
            if self.grasp is None
            else str(self.grasp.grasp_candidate.graspable.name)
        )
        lines = [f"What happened   {self.what_happened(held_object=held_object)}"]
        lines.append(
            f"Fingers         They closed to "
            f"{self.not_held.fingertip_separation * 100:.1f} cm on the "
            f"{monitor.object_width * 100:.1f} cm wide {held_object}; with nothing "
            f"between them they close to {monitor.empty_separation * 100:.1f} cm."
        )
        lines.extend(
            f"Where it began  {self.describe_causing_run(run=root.causing_run)} set up "
            f"the grasp that {monitor.name} watched."
            for root in self.root_causes
        )
        lines.append(
            f"What decides whether the {held_object} is held, with this run's values:"
        )
        lines.extend(
            self.cause_lines(
                effect=OutcomeEndpoint(outcome=GraspOutcome.OBJECT_HELD), depth=1
            )
        )
        lines.append(self.suggest_correction())
        return "\n".join(lines)

    def describe_causing_run(self, *, run: NodeRun) -> str:
        """
        :param run: A run that caused the failure.
        :return: The run as the closing step of :attr:`grasp` if it is one, else as
            :meth:`FailureDiagnosis.describe_run` describes it.
        """
        if (
            self.grasp is None
            or run.node is not self.not_held.still_grasping.closing_step
        ):
            return self.describe_run(run=run)
        return (
            f"The closing step of {self.grasp.name} (ticks {run.start_tick}-"
            f"{run.last_tick})"
        )

    def what_happened(self, *, held_object: str) -> str:
        """
        :param held_object: The name of the object the fingers closed on.
        :return: Whether the fingers never held the object or it slipped out, and during
            which action, as one sentence.
        """
        during = (
            ""
            if self.running_action_run is None
            else f", during {self.running_action_run.node.name}"
        )
        if self.never_held:
            return f"The fingers closed without ever holding the {held_object}{during}."
        return (
            f"The {held_object} slipped out of the fingers{during}, after the grasp "
            f"had held it."
        )

    def cause_lines(self, *, effect: CausalEndpoint, depth: int) -> list[str]:
        """
        :param effect: A declared outcome or cause.
        :param depth: How far to indent the causes of ``effect``.
        :return: One line per declared cause of ``effect``, each followed by the lines
            of its own causes, indented one level further.
        """
        lines = []
        for cause in self.declared_causes:
            if effect not in cause.effects:
                continue
            lines.append(f"{'    ' * depth}- {cause}")
            lines.extend(self.cause_lines(effect=cause.endpoint, depth=depth + 1))
        return lines

    def suggest_correction(self) -> str:
        """
        Differs from :meth:`FailureDiagnosis.suggest_correction` in pointing at the
        declared causes rather than at a node to repair.
        """
        if self.never_held:
            return (
                "The fingers never held it, so check first where they closed: the "
                "grasp pose above."
            )
        return (
            "One run cannot tell which of these to change: compare runs that differ in "
            "one of them."
        )
