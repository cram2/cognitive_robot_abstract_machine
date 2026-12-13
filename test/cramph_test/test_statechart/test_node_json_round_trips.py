"""
Every node class of cramph sent through JSON inside a statechart.
"""

from __future__ import annotations

import pytest

import cramph
from cramph import nodes_for_testing
from cramph.composites import (
    CancelledWhenTrue,
    ChildChooserAccess,
    CompositeNodeChoosingItsChild,
    Parallel,
    PausedUntilTrue,
    StartedWhenTrue,
    PausedWhileTrue,
    RepeatUntil,
    Sequence,
    StatementNode,
    StoppedWhenTrue,
    TryAll,
    TryInOrder,
)
from cramph.context import StatechartContext
from cramph.data_types import ObservationStateValue
from cramph.exceptions import NodeNotFoundError
from cramph.executor import StatechartExecutor
from cramph.failure_handling import (
    FailureHandlingNode,
    HandledOnFailure,
    RetryFailedNode,
)
from cramph.monitors import (
    CheckTickCount,
    CountNodeResets,
    CountSeconds,
    CountSimulationTimeSeconds,
    CountTicks,
    Print,
    Pulse,
)
from cramph.node import (
    CancelStatechart,
    EndedByOwner,
    EndStatechart,
    StatechartNode,
    StructureCopyCompositeNode,
    StructureCopyNode,
    SucceedsOnObservingTrue,
)
from cramph.nodes_for_testing import (
    ConstFalseNode,
    ConstTrueNode,
    NodeFailingOnObservingFalse,
)
from cramph.threaded_nodes import FunctionCall
from cramph.world_modification_nodes import MoveBranch
from krrood.entity_query_language.factories import a
from semantic_digital_twin.world import World

from .test_composite_node_choosing_its_child import ChooserAnsweringInTurn
from ...statechart_json_round_trip import (
    NodeRoundTripCase,
    NodeRoundTripTests,
    concrete_node_types,
)

# %% nodes of the cases


def _node_that_can_fail() -> NodeFailingOnObservingFalse:
    """
    :return: A node that can fail, as the nodes moving on after a failure need it.
    """
    return NodeFailingOnObservingFalse(observation=ObservationStateValue.TRUE)


def _context(world: World) -> StatechartContext:
    """
    :return: A context on `world` holding what the nodes of the cases read.
    """
    context = StatechartContext(world=world)
    context.add_extension(
        extension=ChildChooserAccess(choosers=[ChooserAnsweringInTurn(children=[])])
    )
    return context


def _watched_node_and_its_reset_counter(world: World) -> list[StatechartNode]:
    watched = ConstTrueNode()
    return [watched, CountNodeResets(node=watched, target=2)]


def _failing_node_and_its_failure_handler(world: World) -> list[StatechartNode]:
    failing = _node_that_can_fail()
    return [
        failing,
        FailureHandlingNode(
            observed_node=failing,
            failure_handling_strategy=RetryFailedNode(maximum_attempts=2),
        ),
    ]


def _cases() -> list[NodeRoundTripCase]:
    """
    :return: One case per node class of cramph.
    """
    return [
        NodeRoundTripCase(
            node_type=EndedByOwner, build_nodes=lambda world: [EndedByOwner()]
        ),
        NodeRoundTripCase(
            node_type=SucceedsOnObservingTrue,
            build_nodes=lambda world: [SucceedsOnObservingTrue()],
        ),
        NodeRoundTripCase(
            node_type=StructureCopyNode, build_nodes=lambda world: [StructureCopyNode()]
        ),
        NodeRoundTripCase(
            node_type=StructureCopyCompositeNode,
            build_nodes=lambda world: [StructureCopyCompositeNode()],
        ),
        NodeRoundTripCase(
            node_type=EndStatechart, build_nodes=lambda world: [EndStatechart()]
        ),
        NodeRoundTripCase(
            node_type=CancelStatechart,
            build_nodes=lambda world: [
                never_true := ConstFalseNode(),
                CancelStatechart.when_true(
                    node=never_true, exception=NodeNotFoundError(name="node")
                ),
            ],
        ),
        NodeRoundTripCase(
            node_type=CheckTickCount,
            build_nodes=lambda world: [CheckTickCount(threshold=3)],
        ),
        NodeRoundTripCase(
            node_type=Print, build_nodes=lambda world: [Print(message="message")]
        ),
        NodeRoundTripCase(
            node_type=CountSeconds,
            build_nodes=lambda world: [CountSeconds(seconds=1.5)],
        ),
        NodeRoundTripCase(
            node_type=CountSimulationTimeSeconds,
            build_nodes=lambda world: [CountSimulationTimeSeconds(seconds=1.5)],
        ),
        NodeRoundTripCase(
            node_type=CountTicks, build_nodes=lambda world: [CountTicks(ticks=3)]
        ),
        NodeRoundTripCase(node_type=Pulse, build_nodes=lambda world: [Pulse(length=2)]),
        NodeRoundTripCase(
            node_type=CountNodeResets, build_nodes=_watched_node_and_its_reset_counter
        ),
        NodeRoundTripCase(
            node_type=MoveBranch,
            build_nodes=lambda world: [
                MoveBranch(
                    branch_root=world.get_kinematic_structure_entity_by_name(
                        name="tip"
                    ),
                    new_parent=world.get_kinematic_structure_entity_by_name(
                        name="root"
                    ),
                )
            ],
        ),
        NodeRoundTripCase(
            node_type=Sequence,
            build_nodes=lambda world: [
                Sequence(nodes=[ConstTrueNode(), ConstTrueNode()])
            ],
        ),
        NodeRoundTripCase(
            node_type=Parallel,
            build_nodes=lambda world: [
                Parallel(nodes=[ConstTrueNode(), ConstFalseNode()], minimum_success=1)
            ],
        ),
        NodeRoundTripCase(
            node_type=TryInOrder,
            build_nodes=lambda world: [
                TryInOrder(nodes=[_node_that_can_fail(), _node_that_can_fail()])
            ],
        ),
        NodeRoundTripCase(
            node_type=TryAll,
            build_nodes=lambda world: [
                TryAll(nodes=[ConstTrueNode(), ConstTrueNode()])
            ],
        ),
        NodeRoundTripCase(
            node_type=CompositeNodeChoosingItsChild,
            build_nodes=lambda world: [CompositeNodeChoosingItsChild()],
        ),
        NodeRoundTripCase(
            node_type=StatementNode,
            build_nodes=lambda world: [StatementNode(statement=a(ConstTrueNode)())],
        ),
        NodeRoundTripCase(
            node_type=RepeatUntil,
            build_nodes=lambda world: [
                RepeatUntil(
                    task=_node_that_can_fail(), stop_retry_monitor=ConstFalseNode()
                )
            ],
        ),
        NodeRoundTripCase(
            node_type=PausedWhileTrue,
            build_nodes=lambda world: [
                PausedWhileTrue(
                    monitor=ConstFalseNode(), monitored_node=ConstTrueNode()
                )
            ],
        ),
        NodeRoundTripCase(
            node_type=PausedUntilTrue,
            build_nodes=lambda world: [
                PausedUntilTrue(monitor=ConstTrueNode(), monitored_node=ConstTrueNode())
            ],
        ),
        NodeRoundTripCase(
            node_type=StartedWhenTrue,
            build_nodes=lambda world: [
                StartedWhenTrue(monitor=ConstTrueNode(), monitored_node=ConstTrueNode())
            ],
        ),
        NodeRoundTripCase(
            node_type=StoppedWhenTrue,
            build_nodes=lambda world: [
                StoppedWhenTrue(
                    monitor=ConstFalseNode(), monitored_node=ConstTrueNode()
                )
            ],
        ),
        NodeRoundTripCase(
            node_type=CancelledWhenTrue,
            build_nodes=lambda world: [
                CancelledWhenTrue(
                    monitor=ConstFalseNode(),
                    monitored_node=ConstTrueNode(),
                    exception=NodeNotFoundError(name="node"),
                )
            ],
        ),
        NodeRoundTripCase(
            node_type=FailureHandlingNode,
            build_nodes=_failing_node_and_its_failure_handler,
        ),
        NodeRoundTripCase(
            node_type=HandledOnFailure,
            build_nodes=lambda world: [
                HandledOnFailure(
                    handled_node=_node_that_can_fail(),
                    failure_handling_strategy=RetryFailedNode(maximum_attempts=2),
                )
            ],
        ),
    ]


# %% sender and receiver


@pytest.fixture(params=_cases(), ids=lambda case: case.node_type.__name__)
def case(request: pytest.FixtureRequest) -> NodeRoundTripCase:
    return request.param


@pytest.fixture()
def cases() -> list[NodeRoundTripCase]:
    return _cases()


@pytest.fixture()
def node_types_needing_a_case() -> set[type[StatechartNode]]:
    """
    :return: The node classes of cramph, apart from those it gives tests to build on
        and the one holding a Python callable, which cannot be sent.
    """
    return (
        concrete_node_types(cramph)
        - concrete_node_types(nodes_for_testing)
        - {FunctionCall}
    )


@pytest.fixture()
def sending_context(
    case: NodeRoundTripCase, request: pytest.FixtureRequest
) -> StatechartContext:
    return _context(request.getfixturevalue(case.world_fixture))


@pytest.fixture()
def receiving_executor(
    case: NodeRoundTripCase, request: pytest.FixtureRequest
) -> StatechartExecutor:
    return StatechartExecutor(
        context=_context(request.getfixturevalue(case.world_fixture))
    )


# %% round trips


class TestCramphNodeRoundTrips(NodeRoundTripTests):
    pass
