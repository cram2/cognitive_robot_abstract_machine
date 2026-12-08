"""
Choosing the child of a node of a running goal on the client.

A node of a goal may choose its child only once it runs, see
:class:`~cramph.composites.CompositeNodeChoosingItsChild`. What it runs is decided by
the client, which holds what the choice is made from, so Giskard publishes the nodes
waiting for a child in its feedback, the client chooses on its copy of the statechart
and sends the nodes the choice added, and Giskard adds them to the running statechart.
Each side takes a choice only once its world contains the changes the other side
published before.

.. note:: This is an interim way of getting a client's choices into a running goal,
    meant to be replaced by a proper interface between client and Giskard.
"""

from __future__ import annotations

from cramph.reported_statechart import StatechartPayloadKey
from dataclasses import dataclass, field
from enum import StrEnum
from threading import Lock

from typing_extensions import Any, Self

from cramph.composites import (
    ChildChooser,
    ChildChooserAccess,
    CompositeNodeChoosingItsChild,
)
from cramph.data_types import LifeCycleValue
from cramph.node import StatechartNode
from cramph.statechart import Statechart
from giskardpy.middleware.ros2.action_server import ActionServerHandler
from giskardpy.middleware.ros2.exceptions import StatechartOutOfStepError
from giskardpy.middleware.ros2.feedback_publisher import MotionStatechartPayloadKey
from giskardpy.middleware.ros2.world_updates import (
    CatchingUpWithGiskard,
    ClientWorldUpdates,
    IncomingWorldUpdates,
)
from krrood.adapters.json_serializer import SubclassJSONSerializer, from_json, to_json
from krrood_synchronization.messages import StreamPosition
from semantic_digital_twin.adapters.world_entity_kwargs_tracker import (
    WorldEntityWithIDKwargsTracker,
)

# %% where the client sends it


class GiskardTopicSuffix(StrEnum):
    """
    The names of the topics below Giskard's node name.
    """

    CHILD_CHOICES = "child_choices"
    """
    The topic a client sends its child choices to.
    """


def child_choices_topic(giskard_node_name: str) -> str:
    """
    :param giskard_node_name: The name of Giskard's node.
    :return: The topic a client sends its child choices to.
    """
    return f"{giskard_node_name}/{GiskardTopicSuffix.CHILD_CHOICES}"


# %% what the client sends


class ChildChoicePayloadKey(StrEnum):
    """
    The keys of a child choice sent to Giskard on top of
    :attr:`~cramph.reported_statechart.StatechartPayloadKey.GOAL_ID`.
    """

    NODE_ID = "node_id"
    """
    The id of the node the child was chosen for.
    """

    FIRST_NODE_INDEX = "first_node_index"
    """
    The index the first sent node has in the statechart.
    """

    NODES = "nodes"
    """
    The nodes the choice added, or nothing if no child is left.
    """

    REQUIRED_POSITION = "required_position"
    """
    The change of the client's world the choice was made on.
    """


@dataclass(kw_only=True)
class ChildChoiceMessage(SubclassJSONSerializer):
    """
    The child a client chose for a node of a running goal.
    """

    goal_id: int
    """
    The goal the choice belongs to.
    """

    node_id: str
    """
    The id of the node the child was chosen for.
    """

    first_node_index: int
    """
    The index the first sent node has in the statechart.
    """

    nodes: dict[str, Any] | None
    """
    The nodes the choice added, as written by
    :meth:`~cramph.statechart.Statechart.nodes_from_to_json`, the first of them the
    child, or ``None`` if no child is left.
    """

    required_position: StreamPosition | None = field(default=None, kw_only=True)
    """
    The position in the client's stream the world has to contain before the nodes are
    added, ``None`` if there is nothing to wait for.
    """

    def to_json(self, **kwargs: Any) -> dict[str, Any]:
        """
        Writes the fields of the choice next to the type :meth:`SubclassJSONSerializer.to_json`
        writes.
        """
        return {
            **super().to_json(**kwargs),
            StatechartPayloadKey.GOAL_ID: self.goal_id,
            ChildChoicePayloadKey.NODE_ID: self.node_id,
            ChildChoicePayloadKey.FIRST_NODE_INDEX: self.first_node_index,
            ChildChoicePayloadKey.NODES: self.nodes,
            ChildChoicePayloadKey.REQUIRED_POSITION: (
                None
                if self.required_position is None
                else to_json(self.required_position, **kwargs)
            ),
        }

    @classmethod
    def _from_json(cls, *, data: dict[str, Any], **kwargs: Any) -> Self:
        """
        Reads the choice :meth:`to_json` wrote.
        """
        required_position = data[ChildChoicePayloadKey.REQUIRED_POSITION]
        return cls(
            goal_id=data[StatechartPayloadKey.GOAL_ID],
            node_id=data[ChildChoicePayloadKey.NODE_ID],
            first_node_index=data[ChildChoicePayloadKey.FIRST_NODE_INDEX],
            nodes=data[ChildChoicePayloadKey.NODES],
            required_position=(
                None if required_position is None else from_json(required_position)
            ),
        )

    def apply_to(self, *, statechart: Statechart) -> StatechartNode | None:
        """
        Add the sent nodes to `statechart`. The block taking the choice counts as
        received, since the client made the change and holds it already, see
        :meth:`~cramph.statechart_changes.StructureChangeRecorderInStatechart.mark_open_block_received`.

        :return: The chosen child, or ``None`` if no child is left.
        :raises StatechartOutOfStepError: If `statechart` does not hold the nodes the
            client's copy held before the choice.
        """
        if self.nodes is not None and self.first_node_index != len(statechart.nodes):
            raise StatechartOutOfStepError(
                node_count=len(statechart.nodes),
                first_sent_node_index=self.first_node_index,
            )
        with statechart.modify():
            statechart.structure_change_recorder.mark_open_block_received()
            if self.nodes is None:
                return None
            world = statechart.context.world
            kwargs = WorldEntityWithIDKwargsTracker.from_world(
                world=world
            ).create_kwargs()
            statechart.add_nodes_from_json(data=self.nodes, world=world, **kwargs)
        return statechart.get_node_by_index(index=self.first_node_index)


# %% Giskard's side


@dataclass(kw_only=True)
class ChildSentByClient(ChildChooser[CompositeNodeChoosingItsChild]):
    """
    Lets every node of a running goal run the child the client sent for it, and wait
    until one arrived.

    The choices are taken in the order the client made them, whatever order the nodes
    ask in, so the running statechart gains its nodes in the order the client's copy
    did.
    """

    world_updates: IncomingWorldUpdates
    """
    Tells whether the world contains the change a choice was made on.
    """

    action_server: ActionServerHandler
    """
    Tells which goal is running.
    """

    _received: dict[str, ChildChoiceMessage] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The choices received and not yet taken, by the id of their node.
    """

    _lock: Lock = field(default_factory=Lock, init=False, repr=False)
    """
    Guards :attr:`_received`, which the thread receiving messages writes.
    """

    def receive(self, *, message: ChildChoiceMessage) -> None:
        """
        :param message: A choice the client sent.
        """
        with self._lock:
            self._received[message.node_id] = message

    def has_choice_for(self, *, node: CompositeNodeChoosingItsChild) -> bool:
        """
        A choice for another goal is dropped.

        :return: Whether a choice for `node` in the running goal was received, every
            choice made before it was taken, and the world contains what it was made
            on.
        """
        with self._lock:
            message = self._received.get(node._node_id)
            if message is None:
                return False
            if message.goal_id != self.action_server.goal_id:
                del self._received[node._node_id]
                return False
            if self._is_made_after_a_choice_still_to_take(
                message=message, statechart=node.statechart
            ):
                return False
            return message.required_position is None or (
                self.world_updates.has_applied(position=message.required_position)
            )

    def _is_made_after_a_choice_still_to_take(
        self, *, message: ChildChoiceMessage, statechart: Statechart
    ) -> bool:
        """
        A choice whose node ended can no longer be taken, so nothing waits for it.

        :param message: A received choice.
        :param statechart: The running statechart.
        :return: Whether the client made another received choice of the same goal
            before `message`, and the node of that choice can still take it.
        """
        return any(
            earlier.goal_id == message.goal_id
            and earlier.first_node_index < message.first_node_index
            and statechart.get_node_by_id(node_id=earlier.node_id).life_cycle_state
            in (LifeCycleValue.RUNNING, LifeCycleValue.PAUSED)
            for earlier in self._received.values()
        )

    def choose_child(
        self, *, node: CompositeNodeChoosingItsChild
    ) -> StatechartNode | None:
        """
        Add the nodes the client sent for `node`.
        """
        with self._lock:
            message = self._received.pop(node._node_id)
        return message.apply_to(statechart=node.statechart)

    def cleanup(self) -> None:
        with self._lock:
            self._received.clear()


# %% the client's side


@dataclass(kw_only=True, frozen=True)
class ChildRequest:
    """
    A node of a running goal reporting that it waits for its next child.
    """

    goal_id: int
    """
    The goal the node belongs to.
    """

    node_id: str
    """
    The id of the node in the statechart of the goal.
    """

    child_count: int
    """
    How many children the node held when it reported, which tells its requests apart.
    """

    @classmethod
    def from_feedback(cls, *, feedback: dict[str, Any]) -> list[Self]:
        """
        :param feedback: The feedback of a running goal.
        :return: The request of every node the feedback reports as waiting for a child.
        """
        return [
            cls(
                goal_id=feedback[StatechartPayloadKey.GOAL_ID],
                node_id=node_id,
                child_count=child_count,
            )
            for node_id, child_count in feedback[
                MotionStatechartPayloadKey.WAITING_FOR_CHILD
            ].items()
        ]


@dataclass(kw_only=True)
class ChildChoiceClient:
    """
    Answers the nodes a running goal reports as waiting for a child, by choosing on the
    client's copy of the statechart.
    """

    statechart: Statechart
    """
    The client's copy of the statechart that was sent as the goal.
    """

    child_chooser_access: ChildChooserAccess
    """
    Holds the choosers that choose the children.
    """

    world_updates: ClientWorldUpdates
    """
    Tells whether the client's world contains the changes Giskard published while
    running the goal.
    """

    required_position: StreamPosition | None = None
    """
    The change of the client's world every choice is made on.
    """

    _answered: set[ChildRequest] = field(default_factory=set, init=False, repr=False)
    """
    Every request answered, including those of the nodes a choice answered before they
    asked, see :meth:`_choose`.
    """

    _catching_up: CatchingUpWithGiskard = field(init=False, repr=False)
    """
    Tells whether the client's world caught up with the changes the feedback reports.
    """

    def __post_init__(self) -> None:
        self._catching_up = CatchingUpWithGiskard(world_updates=self.world_updates)

    def answer(self, *, feedback: dict[str, Any]) -> list[ChildChoiceMessage]:
        """
        :param feedback: The feedback of the running goal.
        :return: A choice for every node waiting for a child that was not answered
            before, and for every node one of these choices answered too, see
            :meth:`_choose`; none while the client's world does not contain the changes
            the feedback reports. A choice that is still pending is asked for again next
            time.
        :raises GiskardWorldUpdateNotReceivedError: If a change the feedback reports
            does not reach the client's world within the timeout of
            :attr:`world_updates` while a request waits for an answer.
        """
        requests = [
            request
            for request in ChildRequest.from_feedback(feedback=feedback)
            if request not in self._answered
        ]
        if not requests:
            return []
        if not self._catching_up.has_applied_the_changes_reported_in(report=feedback):
            return []
        messages = []
        for request in requests:
            if request in self._answered:
                continue
            messages += self._choose(
                goal_id=request.goal_id,
                node=self.statechart.get_node_by_id(node_id=request.node_id),
            )
        return messages

    def _choose(
        self, *, goal_id: int, node: CompositeNodeChoosingItsChild
    ) -> list[ChildChoiceMessage]:
        """
        Choose the next child of `node` on the client's copy, and note the request of
        every node the choice answered as answered.

        A choice may hand other nodes their child, or leave them without one, before
        they ask, so each of them gets a message of its own, which the running side
        takes as its answer.

        :return: The messages telling Giskard about the choice: one for every node it
            gave a child, in the order their children joined the copy, then one for
            every node it left without a child; empty if the choice is pending.
        """
        choosing_nodes = self.statechart.get_nodes_by_type(
            node_type=CompositeNodeChoosingItsChild
        )
        children_before = {
            choosing_node: len(choosing_node.children)
            for choosing_node in choosing_nodes
        }
        out_of_children_before = {
            choosing_node
            for choosing_node in choosing_nodes
            if choosing_node.ran_out_of_children
        }
        if not node.choose_child_with(
            chooser=self.child_chooser_access.chooser_for(node=node)
        ):
            return []
        given_a_child = sorted(
            (
                choosing_node
                for choosing_node in choosing_nodes
                if choosing_node.latest_child is not None
                and len(choosing_node.children) > children_before[choosing_node]
            ),
            key=lambda choosing_node: choosing_node.latest_child.index,
        )
        left_without_a_child = [
            choosing_node
            for choosing_node in choosing_nodes
            if choosing_node.ran_out_of_children
            and choosing_node not in out_of_children_before
        ]
        messages = self._messages_answering(
            goal_id=goal_id,
            given_a_child=given_a_child,
            left_without_a_child=left_without_a_child,
        )
        self._answered |= {
            ChildRequest(
                goal_id=goal_id,
                node_id=answered._node_id,
                child_count=children_before[answered],
            )
            for answered in [*given_a_child, *left_without_a_child]
        }
        return messages

    def _messages_answering(
        self,
        *,
        goal_id: int,
        given_a_child: list[CompositeNodeChoosingItsChild],
        left_without_a_child: list[CompositeNodeChoosingItsChild],
    ) -> list[ChildChoiceMessage]:
        """
        :param goal_id: The goal the nodes belong to.
        :param given_a_child: The nodes one choice gave a child, in the order their
            children joined the copy, each child with the nodes after it up to the next
            one's.
        :param left_without_a_child: The nodes the choice left without a child.
        :return: One message for each node of `given_a_child`, then one for each of
            `left_without_a_child`.
        """
        chosen_child_indices = [
            answered.latest_child.index for answered in given_a_child
        ]
        stop_node_indices = [*chosen_child_indices[1:], len(self.statechart.nodes)]
        return [
            ChildChoiceMessage(
                goal_id=goal_id,
                node_id=answered._node_id,
                first_node_index=chosen_child_index,
                nodes=self.statechart.nodes_from_to_json(
                    first_node_index=chosen_child_index, stop_node_index=stop_node_index
                ),
                required_position=self.required_position,
            )
            for answered, chosen_child_index, stop_node_index in zip(
                given_a_child, chosen_child_indices, stop_node_indices
            )
        ] + [
            ChildChoiceMessage(
                goal_id=goal_id,
                node_id=answered._node_id,
                first_node_index=len(self.statechart.nodes),
                nodes=None,
                required_position=self.required_position,
            )
            for answered in left_without_a_child
        ]
