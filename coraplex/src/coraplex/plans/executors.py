"""
The executors that run a plan's statechart, and the outcome a run ends with.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import timedelta

from rclpy.node import Node
from typing_extensions import TYPE_CHECKING, Self

from coraplex.exceptions import (
    DebuggingWithoutRosNode,
    MotionDidNotFinish,
    PlanContextOfAnotherFrameworkError,
    PlanNotCompiled,
)
from coraplex.plans.context_extensions import RobotAccess, StatementGrounding
from coraplex.plans.failures import (
    CandidateLimitReached,
    EmptyUnderspecified,
    MotionExceededSimulationTimeLimit,
    MotionMadeNoProgress,
    MotionViolatedCollisionAvoidance,
    MotionWasInfeasible,
    ObjectNotHeld,
    PlanFailure,
)
from coraplex.plans.plan_transformation import PlanRewriting, PlanTransformation
from coraplex.plans.underspecified import UnderspecifiedChildChooser
from coraplex.robot_plans.actions.base import Action
from coraplex.robot_plans.plan_transformations import (
    CloseFingersToObjectWidth,
    DetectWithRoboKudo,
    LetContactCarryTheBodies,
    WatchThatTheGraspHoldsItsObject,
    WriteTheOdometryInsteadOfCommandingAPose,
)
from coraplex.robot_plans.robot_specific_plan_transformations import (
    DriveWithTheDifferentialDrive,
    KeepStretchFromTurningWhileMovingItsTool,
    KeepStretchInFrontOfTheContainerItCloses,
    KeepTheTorsoUprightWhileUsingATool,
    MoveStretchToolCenterPointInAStraightLine,
)
from coraplex.pr2_grippers import DrivePR2GrippersThroughTheirActionServers
from coraplex.robotiq_grippers import DriveRobotiqGrippersThroughTheirActionServers
from cramph.composites import ChildChooserAccess, StatementNode
from cramph.context import ContextExtension
from cramph.data_types import Framework, LifeCycleValue
from cramph.exceptions import EmptyStatechartError
from cramph.executor import (
    Executor,
    ExecutorExtension,
    Pacer,
    RealTimePacer,
    StatechartExecutor,
    SteppedSimulationPacer,
)
from cramph.node import StatechartNode, TerminalNode
from cramph.run_start_positions import RunStartPositionRecording
from cramph.ros.statechart_runs import StatechartRunInitiatorOnTopics
from cramph.statechart import Statechart
from cramph.statechart_run import InitiatingStatechartExecutor, StatechartRunInitiator
from cramph.threaded_nodes import ThreadedNode
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.exceptions import (
    CollisionViolatedError,
    NoProgressError,
    ObjectNotHeldError,
)
from giskardpy.motion_statechart.tasks.collision_avoidance import (
    ExternalCollisionAvoidance,
    SelfCollisionAvoidance,
)
from giskardpy.motion_statechart.graph_node import ConvergingTask, EndMotion
from giskardpy.motion_statechart.monitors.progress_monitors import StillProgressing
from giskardpy.motion_statechart.ros_context import RosNodeAccess
from giskardpy.qp.exceptions import InfeasibleException
from giskardpy.qp.qp_controller_config import QPControllerConfig
from krrood.symbolic_math.symbolic_math import logic_or
from semantic_digital_twin.robots.robot_part_mixins import HasTwoFingers

if TYPE_CHECKING:
    from semantic_digital_twin.adapters.multi_sim import MujocoSim

logger = logging.getLogger(__name__)


# %% executing a plan


@dataclass(kw_only=True)
class PlanOutcome:
    """
    How the run of a plan ended.
    """

    failure: PlanFailure | None = None
    """
    Why the plan failed; ``None`` if it succeeded.
    """

    @property
    def succeeded(self) -> bool:
        """
        Whether the plan succeeded.
        """
        return self.failure is None

    def raise_if_failed(self) -> None:
        """
        :raises PlanFailure: :attr:`failure`, if the plan failed.
        """
        if self.failure is not None:
            raise self.failure

    @classmethod
    def failed_by(cls, *, failure: PlanFailure, cause: BaseException) -> Self:
        """
        :param failure: Why the plan failed.
        :param cause: The error the failure was made from, kept as its cause.
        :return: The outcome of a plan that failed.
        """
        failure.__cause__ = cause
        return cls(failure=failure)


@dataclass(kw_only=True)
class PlanExecutor(Executor, ABC):
    """
    Executes a plan: the top-level nodes of a statechart built in :attr:`context`.

    The extensions of :attr:`context` describe the robot and how the plan is grounded,
    such as the :class:`~coraplex.plans.context_extensions.RobotAccess` of the robot
    performing it. A :class:`~coraplex.plans.context_extensions.StatementGrounding` and a
    :class:`~coraplex.plans.plan_transformation.PlanRewriting` with default values are
    added unless one is there; the executor replaces the latter with one offering every
    node to :attr:`robot_adaptations` and :attr:`plan_adaptations` first. A context
    serves one executor. :meth:`compile` adds what a plan runs with: the collision
    avoidance of the robot of :attr:`context` if asked for, one
    :class:`~giskardpy.motion_statechart.graph_node.EndMotion` once every plan node
    succeeded or one of them ended without succeeding, and the stall detection.
    Underspecified actions are grounded while it runs, see
    :class:`~coraplex.plans.underspecified.UnderspecifiedChildChooser`.
    """

    supplied_context_extensions: list[ContextExtension] = field(init=False)
    """
    The extensions :attr:`context` held when it was given to this executor, before the
    executor added its own.
    """

    ros_node: Node | None = field(default=None, kw_only=True)
    """
    The ROS node the plan communicates through, if any.
    """

    collision_avoidance: bool = field(default=False, kw_only=True)
    """
    Whether the robot avoids colliding with its surroundings and with itself.
    """

    debug: bool = field(default=False, kw_only=True)
    """
    Whether every copy of the world a candidate is tried in is published to RViz, which
    needs :attr:`ros_node`.
    """

    child_chooser: UnderspecifiedChildChooser = field(init=False)
    """
    Grounds the underspecified actions of the plan while it runs.
    """

    plan_nodes: list[StatechartNode] = field(default_factory=list, init=False)
    """
    The top-level nodes of the plan compiled last.
    """

    robot_adaptations: list[PlanTransformation] = field(
        default_factory=lambda: [
            DriveWithTheDifferentialDrive(),
            MoveStretchToolCenterPointInAStraightLine(),
            KeepStretchFromTurningWhileMovingItsTool(),
            KeepTheTorsoUprightWhileUsingATool(),
        ],
        kw_only=True,
    )
    """
    The plan transformations adapting every plan to the robot performing each of its
    nodes, however the executor runs it, offered every node before
    :attr:`plan_adaptations`.
    """

    plan_adaptations: list[PlanTransformation] = field(
        default_factory=list, kw_only=True
    )
    """
    The plan transformations adapting every plan to how this executor runs it, offered
    every node before the transformations of the plan's own
    :class:`~coraplex.plans.plan_transformation.PlanRewriting`.
    """

    def __post_init__(self) -> None:
        """
        Extends :meth:`~cramph.executor.Executor.__post_init__` by giving the context
        :attr:`child_chooser`, and by putting :attr:`adaptations` before the
        transformations of the context's own
        :class:`~coraplex.plans.plan_transformation.PlanRewriting`.

        :raises DebuggingWithoutRosNode: If :attr:`debug` is set without
            a :attr:`ros_node`.
        """
        if self.debug and self.ros_node is None:
            raise DebuggingWithoutRosNode()
        self.supplied_context_extensions = list(self.context.extensions.values())
        self.child_chooser = UnderspecifiedChildChooser(
            executor=self, trial_executor_type=KinematicallySimulatedPlanExecutor
        )
        # Raises for a context another executor runs on before anything of it changed.
        self.context.add_extension(
            extension=ChildChooserAccess(choosers=[self.child_chooser])
        )
        self.configure_context()
        rewriting = self.context.get_extension(extension_type=PlanRewriting)
        if rewriting is not None:
            self.context.extensions[type(rewriting)] = (
                rewriting.copy_with_preceding_transformations(
                    transformations=self.adaptations
                )
            )
        super().__post_init__()

    def configure_context(self) -> None:
        """
        Prepare :attr:`context` for this executor, once the context accepted it and
        before the extensions are collected.
        """

    def default_context_extensions(self) -> list[ContextExtension]:
        return [
            StatementGrounding(),
            PlanRewriting(transformations=self.adaptations),
        ]

    @property
    def adaptations(self) -> list[PlanTransformation]:
        """
        :return: The transformations this executor rewrites every plan with before the
            plan's own: :attr:`robot_adaptations`, then :attr:`plan_adaptations`.
        """
        return [*self.robot_adaptations, *self.plan_adaptations]

    def default_executor_extensions(self) -> list[ExecutorExtension]:
        return []

    def prepare(self, *, statechart: Statechart) -> None:
        """
        Add what the plan in `statechart` runs with, and rewrite it with the plan
        transformations, without compiling it.

        :param statechart: The statechart holding the plan, built in :attr:`context`.
        :raises StatechartOfDifferentContextError: If `statechart` was not built in
            :attr:`context`.
        :raises EmptyStatechartError: If `statechart` holds no node.
        """
        self.take_statechart(statechart=statechart)
        plan_nodes = list(statechart.top_level_nodes)
        if not plan_nodes:
            raise EmptyStatechartError()
        rewriting = self.context.require_extension(extension_type=PlanRewriting)
        for plan_node in plan_nodes:
            rewriting.rewrite(root=plan_node)
        # a transformation may have put a plan node below a node holding it, or added
        # nodes next to the plan
        self.plan_nodes = list(
            dict.fromkeys(
                plan_node.path[-1] if plan_node.path else plan_node
                for plan_node in plan_nodes
            )
        )
        if self.collision_avoidance:
            robot = self.context.require_extension(extension_type=RobotAccess).robot
            statechart.add_node(node=ExternalCollisionAvoidance(robot=robot))
            statechart.add_node(node=SelfCollisionAvoidance(robot=robot))
        self._add_end_of_plan(statechart=statechart)
        self._add_stall_detection(statechart=statechart)

    def _add_end_of_plan(self, *, statechart: Statechart) -> None:
        """
        End the statechart once every plan node succeeded, or one of them ended without
        succeeding, so the plan no longer can.

        :param statechart: The statechart the plan was added to.
        """
        end_of_plan = EndMotion.when_all_true(nodes=self.plan_nodes)
        end_of_plan.start_condition = logic_or(
            end_of_plan.start_condition,
            *[plan_node.is_failed_or_interrupted for plan_node in self.plan_nodes],
        )
        statechart.add_node(node=end_of_plan)

    def _add_stall_detection(self, *, statechart: Statechart) -> None:
        """
        Cancel the statechart once a plan node stops approaching its goal.

        Only the motions a plan node holds when it is compiled are watched; an action a
        statement node chooses later is watched by its own stall monitor. A plan node
        holding no motion yet is not watched at all, since it would read as stalled from
        its first tick.

        :param statechart: The statechart the plan was added to, which expanded it.
        """
        for plan_node in self.plan_nodes:
            if not any(
                isinstance(node, ConvergingTask)
                for node in [plan_node, *plan_node.descendants]
            ):
                continue
            still_progressing = StillProgressing(monitored_node=plan_node)
            statechart.add_node(node=still_progressing)
            statechart.add_node(node=still_progressing.cancel_motion())

    def compile(self, *, statechart: Statechart) -> None:
        """
        Prepare the plan in `statechart`, see :meth:`prepare`, and compile it, so that
        :meth:`execute` can run it.

        :param statechart: The statechart holding the plan, built in :attr:`context`.
        """
        self.prepare(statechart=statechart)
        super().compile(statechart=statechart)

    def execute(self) -> None:
        """
        Run the compiled plan until every plan node succeeded.

        :raises PlanNotCompiled: If no plan was compiled.
        :raises PlanFailure: The failure :meth:`attempt` reports, if the plan did not
            succeed.
        """
        self.attempt().raise_if_failed()

    def attempt(self) -> PlanOutcome:
        """
        Run the compiled plan until it ended, and report how.

        :return: The outcome, holding why the plan failed if it did:
            :class:`MotionMadeNoProgress` when the plan stopped approaching its goal,
            :class:`MotionViolatedCollisionAvoidance` when it brought bodies closer to
            each other than collision avoidance allows, :class:`MotionWasInfeasible`
            when the controller found no motion satisfying every constraint at once,
            :class:`MotionExceededSimulationTimeLimit` when a simulated plan ran longer
            than :attr:`SimulatedPlanExecutor.simulation_time_limit`,
            :class:`CandidateLimitReached` or :class:`EmptyUnderspecified` when an
            underspecified action ran out of actions to try, and
            :class:`MotionDidNotFinish` otherwise.
        :raises PlanNotCompiled: If no plan was compiled.
        """
        if self.statechart is None:
            raise PlanNotCompiled()
        try:
            self._run()
        except NoProgressError as stalled:
            return PlanOutcome.failed_by(
                failure=MotionMadeNoProgress(no_progress=stalled), cause=stalled
            )
        except CollisionViolatedError as violation:
            return PlanOutcome.failed_by(
                failure=MotionViolatedCollisionAvoidance.from_violation_in_world(
                    violation=violation, world=self.context.world
                ),
                cause=violation,
            )
        except ObjectNotHeldError as not_held:
            return PlanOutcome.failed_by(
                failure=ObjectNotHeld(not_held=not_held), cause=not_held
            )
        except InfeasibleException as infeasibility:
            return PlanOutcome.failed_by(
                failure=MotionWasInfeasible(infeasibility=infeasibility),
                cause=infeasibility,
            )
        except PlanFailure as failure:
            return PlanOutcome(failure=failure)
        return PlanOutcome(failure=self._failure_of_plan())

    @abstractmethod
    def _run(self) -> None:
        """
        Run the compiled plan until it ended, leaving every node in the life cycle state
        it ended in.
        """

    def _plan_failed(self) -> bool:
        """
        :return: Whether a plan node ended without succeeding, so the plan no longer
            can succeed.
        """
        return any(
            plan_node.life_cycle_state.is_terminal
            and plan_node.life_cycle_state != LifeCycleValue.SUCCEEDED
            for plan_node in self.plan_nodes
        )

    def _failure_of_plan(self) -> PlanFailure | None:
        """
        :return: Why the plan failed: the :meth:`_candidate_shortage` that made it fail
            if there is one, a :class:`MotionDidNotFinish` naming the nodes that did not
            succeed otherwise; ``None`` if the plan did not fail.
        """
        if not self._plan_failed():
            return None
        candidate_shortage = self._candidate_shortage()
        if candidate_shortage is not None:
            return candidate_shortage
        motion_did_not_finish = MotionDidNotFinish(
            unfinished_motions=[
                node
                for node in self.statechart.nodes
                if not isinstance(node, TerminalNode)
                and node.life_cycle_state
                not in [LifeCycleValue.SUCCEEDED, LifeCycleValue.NOT_STARTED]
            ]
        )
        logger.error(motion_did_not_finish.error_message())
        return motion_did_not_finish

    def _candidate_shortage(self) -> EmptyUnderspecified | None:
        """
        :return: A :class:`CandidateLimitReached` if a statement node tried as many
            actions as it may, an :class:`EmptyUnderspecified` if one ran out of actions
            to try, ``None`` if none did.
        """
        for node in self.statechart.get_nodes_by_type(node_type=StatementNode):
            if not node.ran_out_of_children:
                continue
            if node.reached_candidate_limit:
                return CandidateLimitReached(
                    node=node, candidate_limit=node.candidate_limit
                )
            return EmptyUnderspecified(node=node)
        return None


@dataclass(kw_only=True)
class SimulatedPlanExecutor(PlanExecutor, StatechartExecutor, ABC):
    """
    Ticks the plan's statechart in a simulated world, driving the robot's motions with
    the :class:`~giskardpy.motion_control.MotionControl` among its :attr:`extensions`,
    which is added with the controller of :meth:`create_qp_controller_config` unless one
    is given.
    """

    simulation_time_per_action: timedelta = field(
        default=timedelta(seconds=40), kw_only=True
    )
    """
    The simulated time every action of the plan adds to
    :attr:`simulation_time_limit`."""

    simulation_time_limit: timedelta = field(init=False)
    """
    The simulated time after which the plan is given up on, however it is
    progressing:

    :attr:`simulation_time_per_action` for every action in the
    statechart, and at least once. Counted again whenever nodes join the
    statechart.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        self.simulation_time_limit = self.simulation_time_per_action

    def default_executor_extensions(self) -> list[ExecutorExtension]:
        """
        :return: The ROS node access, the motion control driving the simulated robot,
            and the recording of where each run found what it moves.
        """
        return [
            RosNodeAccess(ros_node=self.ros_node),
            MotionControl(qp_controller_config=self.create_qp_controller_config()),
            RunStartPositionRecording(),
        ]

    @abstractmethod
    def create_qp_controller_config(self) -> QPControllerConfig:
        """
        :return: A new configuration of the controller driving the robot's motions,
            suited to how the world is simulated.
        """

    def compile(self, *, statechart: Statechart) -> None:
        """
        Differs from :meth:`PlanExecutor.compile` in also counting
        :attr:`simulation_time_limit`.
        """
        super().compile(statechart=statechart)
        self._count_simulation_time_limit()

    def after_recompile(self) -> None:
        """
        Differs from
        :meth:`~cramph.executor.StatechartExecutor.after_recompile` in also
        counting :attr:`simulation_time_limit` again, since nodes joined."""
        super().after_recompile()
        self._count_simulation_time_limit()

    def _count_simulation_time_limit(self) -> None:
        """
        Set :attr:`simulation_time_limit` from the actions the statechart holds now.
        """
        actions = len(self.statechart.get_nodes_by_type(node_type=Action))
        self.simulation_time_limit = self.simulation_time_per_action * max(1, actions)

    def _run(self) -> None:
        """
        Tick the statechart until it or the plan ended, waiting for :attr:`pacer` after
        every tick and, once it ended, until the world caught up with the last command.
        While a node works in a thread, simulated time passes no faster than real time.

        The statechart's own stall monitor decides when a plan is hopeless;
        :attr:`simulation_time_limit` only cuts off a plan that keeps creeping for
        longer than the actions it holds are given.

        :raises NoProgressError: When the plan stops approaching its goal.
        :raises MotionExceededSimulationTimeLimit: When the plan runs for longer than
            :attr:`simulation_time_limit`.
        """
        try:
            while not self._is_over():
                if timedelta(seconds=self.time) >= self.simulation_time_limit:
                    raise MotionExceededSimulationTimeLimit(
                        time_limit=self.simulation_time_limit
                    )
                self.tick()
                self._wait_for_a_running_thread()
                self.pacer.sleep()
            # The controller stops commanding, so a velocity-servoed base stops too.
            MotionControl.set_velocity_acceleration_jerk_to_zero(
                world=self.context.world
            )
            self.context.world.notify_state_change()
            self.pacer.wait_for_standstill()
        finally:
            MotionControl.set_velocity_acceleration_jerk_to_zero(
                world=self.context.world
            )
            self.finish_run()

    def _wait_for_a_running_thread(self) -> None:
        """
        Wait until one of the running nodes that work in a thread of their own finished,
        but for no longer than a tick stands for.
        """
        unfinished_node = next(
            (
                node
                for node in self.statechart.get_nodes_by_type(node_type=ThreadedNode)
                if node.life_cycle_state == LifeCycleValue.RUNNING
                and not node.has_finished
            ),
            None,
        )
        if unfinished_node is None:
            return
        unfinished_node.wait_until_finished(
            timeout=timedelta(seconds=self.context.require_tick_duration())
        )

    def _is_over(self) -> bool:
        """
        :return: Whether the statechart ended, every plan node succeeded or the plan
            failed.
        """
        return (
            self.statechart.is_ended()
            or self._plan_failed()
            or all(
                plan_node.life_cycle_state == LifeCycleValue.SUCCEEDED
                for plan_node in self.plan_nodes
            )
        )


@dataclass(kw_only=True)
class KinematicallySimulatedPlanExecutor(SimulatedPlanExecutor):
    """
    Ticks the plan's statechart in a world whose state follows every command exactly,
    with no physics in between.
    """

    plan_adaptations: list[PlanTransformation] = field(
        default_factory=lambda: [
            WriteTheOdometryInsteadOfCommandingAPose(),
            KeepStretchInFrontOfTheContainerItCloses(),
        ],
        kw_only=True,
    )

    def create_qp_controller_config(self) -> QPControllerConfig:
        return QPControllerConfig.create_with_fast_simulation_defaults()


@dataclass(kw_only=True)
class PhysicallySimulatedPlanExecutor(SimulatedPlanExecutor):
    """
    Ticks the plan's statechart against a physically simulated world, whose servos take
    every command as their set point while the physics advances one control period
    between two ticks.

    An object is held by friction alone, so a grasp that misses drops it.
    """

    simulation: MujocoSim = field(kw_only=True)
    """
    The physically simulated world the plan is performed in; it has to be started with
    :meth:`~semantic_digital_twin.adapters.multi_sim.MujocoSim.start_stepped_simulation`
    already.
    """

    pacer: SteppedSimulationPacer = field(init=False)
    """
    Steps :attr:`simulation` one control period after every tick.
    """

    plan_adaptations: list[PlanTransformation] = field(
        default_factory=lambda: [
            LetContactCarryTheBodies(),
            WatchThatTheGraspHoldsItsObject(),
        ],
        kw_only=True,
    )
    """
    The plan transformations adapting every plan to being performed in physics.

    Unless one is given, a :class:`~coraplex.robot_plans.plan_transformations.CloseFingersToObjectWidth`
    is put first that squeezes by the
    :attr:`~semantic_digital_twin.robots.robot_part_mixins.HasTwoFingers.squeeze` of the
    robot's two-finger grippers.
    """

    def __post_init__(self) -> None:
        self.pacer = SteppedSimulationPacer(simulation=self.simulation)
        if not any(
            isinstance(adaptation, CloseFingersToObjectWidth)
            for adaptation in self.plan_adaptations
        ):
            self.plan_adaptations = [
                CloseFingersToObjectWidth(squeeze=self._squeeze_of_the_grippers()),
                *self.plan_adaptations,
            ]
        super().__post_init__()

    def _squeeze_of_the_grippers(self) -> float:
        """
        :return: The squeeze the two-finger grippers of the robot in :attr:`context`
            name, or the default one where it has none.
        """
        robot = self.context.require_extension(extension_type=RobotAccess).robot
        [squeeze] = {
            arm.end_effector.squeeze
            for arm in robot.all_arms
            if isinstance(arm.end_effector, HasTwoFingers)
        } or {HasTwoFingers.squeeze}
        return squeeze

    def create_qp_controller_config(self) -> QPControllerConfig:
        return QPControllerConfig.create_with_physical_simulation_defaults()


@dataclass(kw_only=True)
class RealRobotPlanExecutor(PlanExecutor, InitiatingStatechartExecutor):
    """
    Runs the plan's statechart with one peer of every other framework it needs, such as
    Giskard ticking the motion nodes, while it ticks the nodes of coraplex, grounding
    every underspecified action against the world as it is when the action is reached.

    Its context names coraplex as its framework.
    """

    tick_duration: timedelta = field(default=timedelta(seconds=0.05), kw_only=True)
    """
    How long one tick of the nodes of coraplex lasts, for a context that does not say.
    """

    pacer: Pacer = field(default_factory=RealTimePacer, kw_only=True)
    """
    Paces the ticks of the nodes of coraplex.
    """

    initiator: StatechartRunInitiator | None = field(default=None, kw_only=True)
    """
    Offers every plan to the peers and runs it with them; built on the topics of
    :attr:`ros_node` unless given, and ``None`` if there is neither, see
    :attr:`~cramph.statechart_run.InitiatingStatechartExecutor.initiator`.
    """

    plan_adaptations: list[PlanTransformation] = field(
        default_factory=lambda: [
            DrivePR2GrippersThroughTheirActionServers(),
            DriveRobotiqGrippersThroughTheirActionServers(),
            CloseFingersToObjectWidth(),
            DetectWithRoboKudo(),
            WatchThatTheGraspHoldsItsObject(),
        ],
        kw_only=True,
    )
    """
    The plan transformations adapting every plan to the real robot's
    drivers: grippers driven through their action servers, objects perceived by
    RoboKudo, and grasps watched for whether they hold their object."""

    def __post_init__(self) -> None:
        """
        Extends :meth:`PlanExecutor.__post_init__` by naming coraplex as the framework
        of the context, and :attr:`tick_duration` as its tick duration if it names none.

        :raises PlanContextOfAnotherFrameworkError: If the context names another
            framework.
        """
        if self.context.framework not in (None, Framework.CORAPLEX):
            raise PlanContextOfAnotherFrameworkError(framework=self.context.framework)
        super().__post_init__()

    def configure_context(self) -> None:
        """
        Extends :meth:`PlanExecutor.configure_context` by naming coraplex as the
        framework of the context, :attr:`tick_duration` as its tick duration if it names
        none, and by building :attr:`initiator` if there is none and a :attr:`ros_node`.
        """
        self.context.framework = Framework.CORAPLEX
        if self.context.tick_duration is None:
            self.context.set_tick_duration(
                tick_duration=self.tick_duration.total_seconds()
            )
        if self.initiator is None and self.ros_node is not None:
            self.initiator = StatechartRunInitiatorOnTopics.from_node(
                node=self.ros_node, world=self.context.world
            )

    def default_executor_extensions(self) -> list[ExecutorExtension]:
        """
        :return: The ROS node access, through which the nodes of coraplex reach the
            drivers and perception of the robot, and the synchronizer of
            :attr:`initiator`, if there is one, which keeps the plan in step with its
            peers' copies.
        """
        return [
            RosNodeAccess(ros_node=self.ros_node),
            *InitiatingStatechartExecutor.default_executor_extensions(self),
        ]

    def _run(self) -> None:
        """
        Run the statechart with its peers, see
        :meth:`~cramph.statechart_run.InitiatingStatechartExecutor.run_with_peers`.

        :raises MissingRunInitiatorError: If there is no :attr:`initiator`.
        """
        self.run_with_peers()
