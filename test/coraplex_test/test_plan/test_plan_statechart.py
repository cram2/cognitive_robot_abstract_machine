"""
Tests for running a plan as one statechart, see
:class:`~coraplex.plans.executors.PlanExecutor`.
"""

import pytest
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import timedelta

from typing_extensions import Any, Iterator

from cramph.exceptions import MissingRunInitiatorError
from coraplex.exceptions import (
    MotionDidNotFinish,
    PlanContextOfAnotherFrameworkError,
)
from coraplex.locations.base import Location
from coraplex.plans.executors import RealRobotPlanExecutor
from coraplex.plans.failures import EmptyUnderspecified
from coraplex.robot_plans.actions.composite.facing import FaceAndLookAtAction
from coraplex.robot_plans.actions.core.navigation import (
    FaceAtAction,
    LookAtAction,
    NavigateAction,
)
from coraplex.robot_plans.actions.core.pick_up import PickUpAction
from coraplex.robot_plans.actions.core.placing import PlaceAction
from coraplex.robot_plans.actions.core.robot_body import (
    MoveTorsoAction,
    SetGripperAction,
)
from cramph.composites import (
    StatementNode,
    ChildChooser,
    ChildChooserAccess,
    CompositeNodeChoosingItsChild,
    PausedUntilTrue,
    Sequence,
)
from cramph.context import ContextExtension, StatechartContext
from cramph.data_types import Framework, LifeCycleValue, ObservationStateValue
from cramph.exceptions import DuplicateContextExtensionError
from cramph.executor import StatechartExecutor
from cramph.nodes_for_testing import (
    ConstTrueNode,
    NodeFailingOnObservingFalse,
    NodeObservingAFixedValue,
)
from cramph.statechart import Statechart
from cramph.statechart_run import (
    FrameworkRunOptions,
    StatechartRunInitiator,
    TickingParticipant,
)
from cramph.world_modification_nodes import MoveBranch
from giskardpy.motion_control import MotionControl
from giskardpy.motion_statechart.graph_node import EndMotion
from krrood.adapters.json_serializer import from_json, to_json
from krrood.entity_query_language.factories import a, variable
from krrood_synchronization.messages import Sender
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)
from semantic_digital_twin.collision_checking.collision_rules import (
    AllowCollisionForEndEffector,
)
from semantic_digital_twin.datastructures.definitions import GripperState, TorsoState
from semantic_digital_twin.robots.robot_parts import AbstractRobot, EndEffector
from semantic_digital_twin.semantic_annotations.semantic_annotations import Milk
from krrood_spatial_math.spatial_types import Pose3Dimensional
from krrood_spatial_math.spatial_types_2_dimensional import Pose2Dimensional
from semantic_digital_twin.world import World
from ...plan_running import (
    robot_executor,
    robot_executor_moving_fingers_with_goals,
    run_plan,
    simulated_executor,
    statechart_of,
    world_of,
)
from ...statechart_json_round_trip import StatechartSentThroughJSON
from ...cramph_test.dataset.statechart_run_mimics import (
    ChannelOnBus,
    PresenceNamingDepartedPeers,
    StatechartRunBus,
    StatechartUpdateBus,
    TickedSynchronizerOnBus,
)
from ...cramph_test.dataset.statechart_stream_mimics import (
    TickedSynchronizerPublishingIntoList,
)
from ...krrood_synchronization_test.dataset.waiting import wait_until
from ..test_actions.test_action_as_statechart_node import ActionLettingAGripperTouch

# %% helpers


def _pose_in_front_of_the_robot(world, robot) -> Pose2Dimensional:
    """
    :return: A pose on the floor in the world frame, a few centimetres in front of where
        the robot stands now.
    """
    return Pose2Dimensional.from_pose(
        pose=world.transform(
            spatial_object=Pose3Dimensional.from_xyz_rpy(
                x=0.05, reference_frame=robot.root
            ),
            target_frame=world.root,
        )
    )


@dataclass(kw_only=True)
class RecordingLocationInFrontOfTheRobot(Location):
    """
    A location in front of the robot that records, each time it is sampled, whether the
    torso stood high at that moment.
    """

    world: World
    """
    The world the robot stands in.
    """

    robot: AbstractRobot
    """
    The robot the location is in front of.
    """

    torso_high_when_sampled: list[bool] = field(default_factory=list)
    """
    Whether the torso stood high, once per sampling.
    """

    def candidates(self) -> Iterator[Pose2Dimensional]:
        torso_high = self.robot.get_torso().get_joint_state_by_type(
            state_type=TorsoState.HIGH
        )
        self.torso_high_when_sampled.append(torso_high.is_achieved())
        yield _pose_in_front_of_the_robot(self.world, self.robot)


# %% one statechart per plan


def test_a_plan_grounding_an_action_mid_sequence_runs_as_one_statechart(
    pr2_apartment_context,
) -> None:
    """
    An action grounded in the middle of a sequence runs in the same statechart as the
    steps around it, which ends once.
    """
    world, robot, extensions = pr2_apartment_context
    torso = MoveTorsoAction(torso_state=TorsoState.HIGH)
    plan = Sequence(
        nodes=[
            torso,
            StatementNode(
                statement=a(NavigateAction)(
                    planar_goal_pose=variable(
                        Pose2Dimensional,
                        domain=[_pose_in_front_of_the_robot(world, robot)],
                    )
                )
            ),
        ]
    )

    run_plan(plan, extensions)

    statechart: Statechart = plan.statechart
    navigate = plan.nodes[1].grounded_nodes[-1]
    assert isinstance(navigate, NavigateAction)
    assert navigate.statechart is statechart
    assert torso.statechart is statechart
    assert len(statechart.get_nodes_by_type(node_type=EndMotion)) == 1
    assert plan.life_cycle_state == LifeCycleValue.SUCCEEDED


def test_an_underspecified_action_is_grounded_against_the_world_the_steps_before_left(
    pr2_apartment_context,
) -> None:
    """
    An underspecified action is grounded in the world as the steps before it left it,
    not as it was when the plan was built.
    """
    world, robot, extensions = pr2_apartment_context
    torso_high = robot.get_torso().get_joint_state_by_type(state_type=TorsoState.HIGH)
    assert not torso_high.is_achieved()
    location = RecordingLocationInFrontOfTheRobot(world=world, robot=robot)

    plan = Sequence(
        nodes=[
            MoveTorsoAction(torso_state=TorsoState.HIGH),
            StatementNode(
                statement=a(NavigateAction)(
                    planar_goal_pose=variable(Pose2Dimensional, domain=location)
                )
            ),
        ]
    )

    run_plan(plan, extensions)

    assert location.torso_high_when_sampled == [True]


def test_a_branch_moved_mid_plan_follows_its_new_parent(pr2_apartment_context) -> None:
    world, robot, extensions = pr2_apartment_context
    milk = world.get_body_by_name(name="milk.stl")
    tool_frame = robot.left_arm.end_effector.tool_frame
    height_before = milk.global_pose.z

    plan = Sequence(
        nodes=[
            MoveTorsoAction(torso_state=TorsoState.LOW),
            MoveBranch(branch_root=milk, new_parent=tool_frame),
            MoveTorsoAction(torso_state=TorsoState.HIGH),
        ]
    )
    run_plan(plan, extensions)

    assert milk.parent_connection.parent is tool_frame
    assert milk.global_pose.z > height_before


# %% actions as statechart nodes


def test_actions_with_the_same_parameters_are_different_nodes() -> None:
    first = MoveTorsoAction(torso_state=TorsoState.HIGH)
    second = MoveTorsoAction(torso_state=TorsoState.HIGH)

    assert first != second


def test_a_place_finds_the_grasp_of_the_pick_up_before_it(
    pr2_apartment_context,
) -> None:
    """
    The pick-up to the left of a place in a sequence is the one preceding it.
    """
    world, robot, extensions = pr2_apartment_context
    milk = world.get_semantic_annotations_by_type(semantic_annotation_type=Milk)[0]
    pick_up = PickUpAction(
        grasp_candidate=milk.grasp_candidates()[0], arm=robot.left_arm
    )
    place = PlaceAction(
        arm=robot.left_arm,
        graspable=milk,
        goal_pose=Pose3Dimensional.from_xyz_rpy(
            x=0.8, y=-1.9, z=0.7, reference_frame=world.root
        ),
    )
    statechart = Statechart(context=simulated_executor(extensions).context)

    statechart.add_node(node=Sequence(nodes=[pick_up, place]))

    assert (
        statechart.get_preceding_node_by_type(node=place, node_type=PickUpAction)
        is pick_up
    )


def test_a_place_below_a_pausing_composite_finds_the_pick_up_before_that(
    pr2_apartment_context,
) -> None:
    """
    A pause around the place makes the pick-up a sibling of its parent, which still
    counts as preceding it.
    """
    world, robot, extensions = pr2_apartment_context
    milk = world.get_semantic_annotations_by_type(semantic_annotation_type=Milk)[0]
    pick_up = PickUpAction(
        grasp_candidate=milk.grasp_candidates()[0], arm=robot.left_arm
    )
    place = PlaceAction(
        arm=robot.left_arm,
        graspable=milk,
        goal_pose=Pose3Dimensional.from_xyz_rpy(
            x=0.8, y=-1.9, z=0.7, reference_frame=world.root
        ),
    )
    paused_place = PausedUntilTrue(monitor=ConstTrueNode(), monitored_node=place)
    statechart = Statechart(context=simulated_executor(extensions).context)

    statechart.add_node(node=Sequence(nodes=[pick_up, paused_place]))

    assert (
        statechart.get_preceding_node_by_type(node=place, node_type=PickUpAction)
        is pick_up
    )


# %% running on the robot


def peers_of_the_plan() -> dict[str, Any]:
    """
    :return: The fields every initiator mimic of the plan is built with: the plan side
        as peer, alone on a bus of its own.
    """
    plan = Sender(node_name="plan", process_id=1)
    return dict(
        sender=plan,
        channel=ChannelOnBus(bus=StatechartRunBus()),
        presence=PresenceNamingDepartedPeers(),
        synchronizer=TickedSynchronizerPublishingIntoList(sender=plan),
    )


@dataclass(kw_only=True)
class InitiatorRecordingTheRun(StatechartRunInitiator):
    """
    Stands in for the initiator of the runs of the plans, recording what it is asked to
    run.
    """

    runs: list[Statechart] = field(default_factory=list)
    """
    Every statechart run, in order.
    """

    child_choosers: list[ChildChooser] = field(default_factory=list)
    """
    The chooser of the context every run statechart was built in.
    """

    closed: bool = False
    """
    Whether the initiator was closed.
    """

    def run(
        self,
        *,
        executor: StatechartExecutor,
        run_options: list[FrameworkRunOptions] | None = None,
    ) -> None:
        self.runs.append(executor.statechart)
        self.child_choosers.extend(
            executor.statechart.context.require_extension(
                extension_type=ChildChooserAccess
            ).choosers
        )

    def close(self) -> None:
        self.closed = True


def test_a_sent_plan_compiles_without_what_its_actions_read_to_expand(
    pr2_apartment_context,
) -> None:
    """
    Giskard compiles the plan it receives in a context of its own, which holds what
    motions need and nothing of what the actions read while the client expanded them.
    """
    world, robot, extensions = pr2_apartment_context
    milk = world.get_semantic_annotations_by_type(semantic_annotation_type=Milk)[0]
    client = robot_executor_moving_fingers_with_goals(extensions)
    sent = statechart_of(
        client,
        Sequence(
            nodes=[
                MoveTorsoAction(torso_state=TorsoState.HIGH),
                NavigateAction(
                    planar_goal_pose=_pose_in_front_of_the_robot(world, robot)
                ),
                PickUpAction(
                    grasp_candidate=milk.grasp_candidates()[0], arm=robot.left_arm
                ),
            ]
        ),
    )
    client.prepare(statechart=sent)
    receiver = StatechartExecutor(
        context=StatechartContext(world=world), extensions=[MotionControl()]
    )
    received = StatechartSentThroughJSON.received_in(
        sent=sent, context=receiver.context
    ).received

    receiver.compile(statechart=received)

    assert received.compiler.is_compiled


def test_an_underspecified_node_is_sent_as_a_node_choosing_its_child(
    pr2_apartment_context,
) -> None:
    """
    Giskard receives the children the client chooses, so it needs nothing but the node
    itself, and not the statement it is grounded from.
    """
    world, robot, extensions = pr2_apartment_context
    node = StatementNode(statement=a(NavigateAction)(planar_goal_pose=...))

    received = from_json(json.loads(json.dumps(to_json(node))))

    assert type(received) is CompositeNodeChoosingItsChild
    assert received.name == node.name


def test_a_plan_on_the_robot_is_run_once_with_the_chooser_grounding_its_actions(
    pr2_apartment_context,
) -> None:
    """
    A plan run on the robot is offered once, with the executor's chooser grounding its
    actions.
    """
    world, robot, extensions = pr2_apartment_context
    initiator = InitiatorRecordingTheRun(**peers_of_the_plan())
    plan = Sequence(
        nodes=[
            MoveTorsoAction(torso_state=TorsoState.HIGH),
            StatementNode(
                statement=a(NavigateAction)(
                    planar_goal_pose=variable(
                        Pose2Dimensional,
                        domain=[_pose_in_front_of_the_robot(world, robot)],
                    )
                )
            ),
        ]
    )
    executor = robot_executor(extensions, initiator=initiator)

    executor.compile(statechart=statechart_of(executor, plan))
    executor.execute()

    [statechart] = initiator.runs
    assert plan.statechart is statechart
    [chooser] = initiator.child_choosers
    assert chooser is executor.child_chooser


def test_a_plan_prepared_on_the_robot_is_not_shared_before_it_runs(
    pr2_apartment_context,
) -> None:
    """
    Its plan transformations may still change the children of the nodes another
    framework ticks, such as the motion nodes.
    """
    world, robot, extensions = pr2_apartment_context
    executor = robot_executor(
        extensions, initiator=InitiatorRecordingTheRun(**peers_of_the_plan())
    )
    statechart = statechart_of(executor, MoveTorsoAction(torso_state=TorsoState.HIGH))

    executor.prepare(statechart=statechart)

    assert not statechart.is_shared


def test_plans_run_one_after_another_are_run_by_one_initiator(
    pr2_apartment_context,
) -> None:
    world, robot, extensions = pr2_apartment_context
    initiator = InitiatorRecordingTheRun(**peers_of_the_plan())
    executor = robot_executor(extensions, initiator=initiator)
    plans = [
        MoveTorsoAction(torso_state=TorsoState.HIGH),
        MoveTorsoAction(torso_state=TorsoState.LOW),
    ]

    for plan in plans:
        executor.compile(statechart=statechart_of(executor, plan))
        executor.execute()

    assert [statechart.top_level_nodes[0] for statechart in initiator.runs] == plans


def test_closing_the_executor_closes_its_initiator(pr2_apartment_context) -> None:
    world, robot, extensions = pr2_apartment_context
    initiator = InitiatorRecordingTheRun(**peers_of_the_plan())
    executor = robot_executor(extensions, initiator=initiator)
    executor.compile(
        statechart=statechart_of(executor, MoveTorsoAction(torso_state=TorsoState.HIGH))
    )
    executor.execute()

    executor.close()

    assert initiator.closed


def test_an_executor_without_peers_to_run_a_plan_with_says_so(
    pr2_apartment_context,
) -> None:
    world, robot, extensions = pr2_apartment_context
    executor = robot_executor(extensions)
    executor.compile(
        statechart=statechart_of(executor, MoveTorsoAction(torso_state=TorsoState.HIGH))
    )

    with pytest.raises(MissingRunInitiatorError):
        executor.execute()


def test_an_executor_ticking_the_nodes_of_coraplex_names_coraplex_on_its_context(
    pr2_apartment_context,
) -> None:
    world, robot, extensions = pr2_apartment_context

    executor = robot_executor(extensions)

    assert executor.context.framework == Framework.CORAPLEX


def test_an_executor_gives_a_context_naming_no_tick_duration_its_own(
    pr2_apartment_context,
) -> None:
    world, robot, extensions = pr2_apartment_context

    executor = robot_executor(extensions)

    assert executor.context.tick_duration == executor.tick_duration.total_seconds()


def test_an_executor_keeps_the_tick_duration_its_context_names(
    pr2_apartment_context,
) -> None:
    world, robot, extensions = pr2_apartment_context
    context = StatechartContext.with_extensions(
        world=world_of(extensions), extensions=extensions
    )
    context.set_tick_duration(tick_duration=0.2)

    executor = RealRobotPlanExecutor(context=context)

    assert executor.context.tick_duration == 0.2


def test_an_executor_refuses_a_context_naming_another_framework(
    pr2_apartment_context,
) -> None:
    world, robot, extensions = pr2_apartment_context
    context = StatechartContext.with_extensions(
        world=world_of(extensions), extensions=extensions
    )
    context.framework = Framework.GISKARDPY

    with pytest.raises(PlanContextOfAnotherFrameworkError) as raised:
        RealRobotPlanExecutor(context=context)

    assert raised.value.framework == Framework.GISKARDPY


def test_an_executor_refused_a_context_another_executor_runs_on_leaves_it_as_it_was(
    pr2_apartment_context,
) -> None:
    world, robot, extensions = pr2_apartment_context
    other = simulated_executor(extensions)
    framework_before = other.context.framework
    tick_duration_before = other.context.tick_duration

    with pytest.raises(DuplicateContextExtensionError):
        RealRobotPlanExecutor(context=other.context)

    assert (other.context.framework, other.context.tick_duration) == (
        framework_before,
        tick_duration_before,
    )


def test_closing_an_executor_without_an_initiator_does_nothing(
    pr2_apartment_context,
) -> None:
    world, robot, extensions = pr2_apartment_context
    executor = robot_executor(extensions)

    executor.close()

    assert executor.initiator is None


@dataclass(kw_only=True)
class GiskardOnABus:
    """
    Stands in for Giskard, taking part in the runs offered on a bus of its own and
    ticking their motion nodes, on a thread of its own.
    """

    world: World
    """
    The world Giskard moves the robot in.
    """

    run_bus: StatechartRunBus = field(default_factory=StatechartRunBus)
    """
    Carries the offers to Giskard and its answers.
    """

    update_bus: StatechartUpdateBus = field(default_factory=StatechartUpdateBus)
    """
    Carries the updates of the copies.
    """

    stopped: threading.Event = field(default_factory=threading.Event)
    """
    Set to stop Giskard taking part in runs.
    """

    def __post_init__(self) -> None:
        giskard = Sender(node_name="giskard", process_id=0)
        synchronizer = TickedSynchronizerOnBus(sender=giskard, bus=self.update_bus)
        participant = TickingParticipant(
            sender=giskard,
            framework=Framework.GISKARDPY,
            channel=ChannelOnBus(bus=self.run_bus),
            presence=PresenceNamingDepartedPeers(),
            executor=StatechartExecutor(
                context=StatechartContext(
                    world=self.world, framework=Framework.GISKARDPY
                ),
                extensions=[MotionControl(), synchronizer],
            ),
            synchronizer=synchronizer,
        )
        threading.Thread(
            target=participant.serve,
            kwargs=dict(stopped=self.stopped, poll_interval=timedelta(seconds=0.01)),
            daemon=True,
        ).start()

    def initiator(self) -> StatechartRunInitiator:
        """
        :return: An initiator offering the plans to this Giskard.
        """
        plan = Sender(node_name="plan", process_id=1)
        return StatechartRunInitiator(
            sender=plan,
            channel=ChannelOnBus(bus=self.run_bus),
            presence=PresenceNamingDepartedPeers(),
            synchronizer=TickedSynchronizerOnBus(sender=plan, bus=self.update_bus),
            answer_timeout=timedelta(seconds=10),
            end_timeout=timedelta(seconds=10),
        )


@pytest.fixture
def giskard_on_a_bus(pr2_apartment_context) -> Iterator[GiskardOnABus]:
    """
    :return: Giskard taking part in the runs of the plans in the apartment, stopped
        after the test.
    """
    world, robot, extensions = pr2_apartment_context
    giskard = GiskardOnABus(world=world)
    yield giskard
    giskard.stopped.set()


@pytest.fixture
def giskard_in_a_world_of_its_own(pr2_apartment_context) -> Iterator[GiskardOnABus]:
    """
    :return: Giskard taking part in the runs of the plans in the apartment in a copy of
        its world, as Giskard does in a process of its own, stopped after the test.
    """
    world, robot, extensions = pr2_apartment_context
    giskard = GiskardOnABus(world=deepcopy(world))
    yield giskard
    giskard.stopped.set()


def _allows_only(*, world: World, end_effector: EndEffector) -> bool:
    """
    :return: Whether the only temporary collision rule in force in `world` lets the end
        effector of the same name as `end_effector` touch its surroundings.
    """
    return [
        (type(rule), rule.end_effector.name)
        for rule in world.collision_manager.temporary_rules
    ] == [(AllowCollisionForEndEffector, end_effector.name)]


def _start_an_action_letting_a_gripper_touch(
    *,
    extensions: list[ContextExtension],
    giskard: GiskardOnABus,
    end_effector: EndEffector,
    pool: ThreadPoolExecutor,
) -> RealRobotPlanExecutor:
    """
    Start running, on the robot with `giskard`, an action letting `end_effector` touch
    its surroundings whose step never arrives, so it runs until it is cancelled.

    :return: The executor running it.
    """
    action = ActionLettingAGripperTouch(
        steps=[
            NodeObservingAFixedValue(
                name="step", observation=ObservationStateValue.FALSE
            )
        ],
        end_effector=end_effector,
    )
    executor = robot_executor(extensions, initiator=giskard.initiator())
    executor.compile(statechart=statechart_of(executor, action))
    pool.submit(executor.execute)
    return executor


def test_giskard_keeps_the_collision_allowances_of_a_running_action_in_force(
    pr2_apartment_context, giskard_in_a_world_of_its_own: GiskardOnABus
) -> None:
    world, robot, extensions = pr2_apartment_context
    end_effector = robot.left_arm.end_effector
    with ThreadPoolExecutor(max_workers=1) as pool:
        executor = _start_an_action_letting_a_gripper_touch(
            extensions=extensions,
            giskard=giskard_in_a_world_of_its_own,
            end_effector=end_effector,
            pool=pool,
        )

        allowed = wait_until(
            condition=lambda: _allows_only(
                world=giskard_in_a_world_of_its_own.world, end_effector=end_effector
            ),
            timeout=timedelta(seconds=20),
        )
        executor.initiator.cancel()

    assert allowed


def test_giskard_takes_the_collision_allowances_of_a_cancelled_action_out(
    pr2_apartment_context, giskard_in_a_world_of_its_own: GiskardOnABus
) -> None:
    world, robot, extensions = pr2_apartment_context
    end_effector = robot.left_arm.end_effector
    giskard_world = giskard_in_a_world_of_its_own.world
    with ThreadPoolExecutor(max_workers=1) as pool:
        executor = _start_an_action_letting_a_gripper_touch(
            extensions=extensions,
            giskard=giskard_in_a_world_of_its_own,
            end_effector=end_effector,
            pool=pool,
        )
        allowed = wait_until(
            condition=lambda: _allows_only(
                world=giskard_world, end_effector=end_effector
            ),
            timeout=timedelta(seconds=20),
        )

        executor.initiator.cancel()

    assert allowed
    assert wait_until(
        condition=lambda: giskard_world.collision_manager.temporary_rules == []
    )


def test_a_plan_that_fails_on_the_robot_raises_motion_did_not_finish(
    pr2_apartment_context, giskard_on_a_bus: GiskardOnABus
) -> None:
    world, robot, extensions = pr2_apartment_context
    plan = NodeFailingOnObservingFalse(observation=ObservationStateValue.FALSE)
    executor = robot_executor(extensions, initiator=giskard_on_a_bus.initiator())
    executor.compile(statechart=statechart_of(executor, plan))

    with pytest.raises(MotionDidNotFinish) as failure:
        executor.execute()

    assert failure.value.unfinished_motions == [plan]
    assert plan.life_cycle_state == LifeCycleValue.FAILED


def test_an_underspecified_action_out_of_candidates_on_the_robot_says_it_is_empty(
    pr2_apartment_context, giskard_on_a_bus: GiskardOnABus
) -> None:
    """
    An underspecified action left without candidates on the robot fails, naming itself
    as empty.
    """
    world, robot, extensions = pr2_apartment_context
    plan = StatementNode(
        statement=a(NavigateAction)(
            planar_goal_pose=variable(Pose2Dimensional, domain=[])
        )
    )
    executor = robot_executor(extensions, initiator=giskard_on_a_bus.initiator())
    executor.compile(statechart=statechart_of(executor, plan))

    with pytest.raises(EmptyUnderspecified) as failure:
        executor.execute()

    assert failure.value.node is plan


def test_an_expanded_action_is_received_with_the_goal_it_reaches(
    pr2_apartment_context,
) -> None:
    """
    A receiver does not expand the nodes of a statechart again, so an action has to
    arrive knowing the goal it reaches.
    """
    world, robot, extensions = pr2_apartment_context
    sent = Statechart(context=simulated_executor(extensions).context)
    sent.add_node(
        node=(
            action := SetGripperAction(
                gripper_configuration=robot.left_arm.end_effector.default_configuration(
                    state_type=GripperState.OPEN
                )
            )
        )
    )

    received = Statechart.from_json(
        data=json.loads(json.dumps(sent.to_json())),
        context=simulated_executor(extensions).context,
        **WorldEntityWithIDKwargsTracker.from_world(world=world).create_kwargs(),
    )

    received_action = received.get_node_by_index(index=action.index)
    assert received_action.goal is received.get_node_by_index(index=action.goal.index)


def test_an_expanded_action_is_received_with_the_steps_it_runs(
    pr2_apartment_context,
) -> None:
    """
    The steps of an action are its children, which arrive linked to it rather than
    created again.
    """
    world, robot, extensions = pr2_apartment_context
    target = Pose3Dimensional.from_xyz_rpy(
        x=1.0, y=0.0, z=1.0, reference_frame=world.root
    )
    sent = Statechart(context=simulated_executor(extensions).context)
    sent.add_node(
        node=(
            action := FaceAndLookAtAction(
                face_at=FaceAtAction(look_target=target),
                look_at=LookAtAction(look_target=target),
            )
        )
    )

    received = Statechart.from_json(
        data=json.loads(json.dumps(sent.to_json())),
        context=simulated_executor(extensions).context,
        **WorldEntityWithIDKwargsTracker.from_world(world=world).create_kwargs(),
    )

    received_action = received.get_node_by_index(index=action.index)
    assert type(received_action) is FaceAndLookAtAction
    assert received_action.nodes == [
        received.get_node_by_index(index=step.index) for step in action.nodes
    ]
    assert [type(step) for step in received_action.nodes] == [
        FaceAtAction,
        LookAtAction,
    ]
