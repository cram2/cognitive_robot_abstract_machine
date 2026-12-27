"""
The statechart: a graph of nodes that is compiled and ticked to run them.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from uuid import UUID, uuid4

import rustworkx as rx
from typing_extensions import (
    TYPE_CHECKING,
    Any,
    Callable,
    Self,
)

from cramph.plotters.gantt_chart_plotter import HistoryGanttChartPlotter
from krrood.adapters.json_serializer import SubclassJSONSerializer, from_json, to_json
from krrood.rustworkx_utils.graph_visualizer_base import (
    GraphLayout,
    GraphVisualizerBackend,
    GraphVisualizerBase,
)
from cramph.context import ContextExtension, StatechartContext
from cramph.compiled_tick import LifeCycleChange
from cramph.data_types import (
    Framework,
    LifeCycleValue,
    TransitionKind,
    ObservationStateValue,
)
from cramph.exceptions import (
    EmptyStatechartError,
    NodesMissingContextExtensionsError,
    PrerequisiteNotExpandedError,
    StatechartAlreadyCompiledError,
    NotHeldByControlStructureNodeError,
    NodeWithIdNotFoundError,
    NotInStatechartError,
    RemovedNodeStillReferencedError,
    StatechartBrokenByFailedModificationError,
)
from cramph.node import (
    CancelStatechart,
    CompositeNode,
    DerivedConditionVariable,
    DeserializedNodeTracker,
    EndStatechart,
    GenericStatechartNode,
    StatechartNode,
    TransitionCondition,
)
from cramph.composites import CompositeNodeChoosingItsChild, ControlStructureNode
from cramph.compiler import StatechartCompiler
from cramph.plotters.graphviz import StatechartGraphviz
from cramph.plotters.interactive_graph import StatechartGraphVisualizer
from cramph.state import (
    LastObservationState,
    LifeCycleState,
    ObservationData,
    ObservationState,
)
from cramph.state_history import StateHistory, StateHistoryItem
from cramph.statechart_changes import (
    ChosenChildrenChange,
    NodeAddition,
    NodeRemoval,
    RebuildRequest,
    ResetRequest,
    StatechartChangeBlock,
    StructureChangeRecorderInStatechart,
)
from semantic_digital_twin.world_description.world_entity import (
    WorldEntityReferenceWriter,
)

if TYPE_CHECKING:
    from types import TracebackType

    from krrood.entity_query_language.query.match import Match

logger = logging.getLogger(__name__)


# %% modifying a statechart


@dataclass(kw_only=True)
class StatechartModification:
    """
    Batches changes to a statechart, which the outermost of any nested
    modifications closes into a
    :class:`~cramph.statechart_changes.StatechartChangeBlock` and a compiled
    statechart compiles once.

    A block that raises after it changed the structure breaks the
    statechart, which stays as the block left it, see
    :meth:`Statechart.check_not_broken`; one that raises before leaves
    it usable.
    """

    statechart: Statechart
    """
    The statechart being changed.
    """

    rewrites_compiled_nodes: bool = False
    """
    Whether composite nodes the latest compile covered take new children inside this
    block.
    """

    _recorded_change_count_at_start: int = field(init=False, default=0)
    """
    How often the statechart had recorded a change when this block started.
    """

    def __enter__(self) -> Self:
        """
        :raises StatechartBrokenByFailedModificationError: If a block of the statechart
            raised before.
        """
        self.statechart.check_not_broken()
        self._recorded_change_count_at_start = (
            self.statechart.structure_change_recorder.recorded_change_count
        )
        self.statechart._open_modifications += 1
        if self.rewrites_compiled_nodes:
            self.statechart._open_rewriting_modifications += 1
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """
        Breaks the statechart if the block raised after it changed the structure.
        Otherwise the outermost block closes its changes into a block and compiles a
        compiled statechart that changed.

        :raises StatechartBrokenByFailedModificationError: If a block nested in this one
            raised and this one did not.
        """
        statechart = self.statechart
        statechart._open_modifications -= 1
        if self.rewrites_compiled_nodes:
            statechart._open_rewriting_modifications -= 1
        if exception is not None:
            changed_structure = (
                statechart.structure_change_recorder.recorded_change_count
                != self._recorded_change_count_at_start
            )
            if changed_structure and statechart._modification_error is None:
                statechart._modification_error = exception
            return
        statechart.check_not_broken()
        if statechart._open_modifications > 0:
            return
        statechart.structure_change_recorder.close_change_block()
        compiler = statechart.compiler
        if not compiler.is_compiled or not compiler.changed_since_compile:
            return
        compiler.compile()


# %% serialization keys


class StatechartJSONKey(StrEnum):
    """
    Keys a serialized statechart carries.
    """

    NODES = "nodes"
    """
    The nodes of the statechart, in the order of their index.
    """

    CONDITIONS = "conditions"
    """
    Every transition condition of every node the document holds, including the children
    of goals that join the statechart only when it is compiled.
    """

    CHILDREN = "children"
    """
    The indices of the children of every node that is the parent of a node the document
    holds, in the order the parent holds them, by the index of the parent.
    """

    CHOSEN_CHILDREN = "chosen_children"
    """
    The indices of the children every node choosing its child that the document holds
    has chosen, in the order it chose them, by the index of the node.
    """

    STATECHART_ID = "statechart_id"
    """
    The id of the statechart, see :attr:`Statechart.statechart_id`.
    """


# %% the statechart


@dataclass(kw_only=True)
class Statechart(SubclassJSONSerializer):
    """
    A directed graph of nodes whose life cycle and observation states
    :meth:`tick` brings up to date, until an :class:`EndStatechart` observes
    True or a :class:`CancelStatechart` starts.

    .. seealso:: ``cramph/doc/statecharts.md`` for the states, the transitions between
        them and their precedence, what one tick does and how a statechart is built,
        run and ended.
    """

    context: StatechartContext = field(kw_only=True, repr=False)
    """
    The context the nodes of this statechart are expanded, built and ticked in.
    """

    statechart_id: UUID = field(default_factory=uuid4, kw_only=True)
    """
    The id that names this statechart and every copy of it, so that a process tells the
    changes of its copy apart from those of other statecharts.
    """

    pass_limit: int = field(default=20, kw_only=True, repr=False)
    """
    The most passes that may change a statechart without nested nodes within one tick,
    so that even at the limit a statechart of a few hundred nodes settles within a 50 Hz
    tick.
    """

    passes_per_nesting_level: int = field(default=2, kw_only=True, repr=False)
    """
    The passes added to :attr:`pass_limit` for every nesting level: one to pass an
    outcome on to the parent, and one for a sibling of that parent to react to it.
    """

    rx_graph: rx.PyDiGraph[StatechartNode] = field(
        default_factory=lambda: rx.PyDAG(multigraph=True), init=False, repr=False
    )
    """
    The underlying graph of the statechart.
    """

    observation_state: ObservationState = field(init=False)
    """
    Combined representation of the observation state of the statechart, to enable an
    efficient tick().
    """

    life_cycle_state: LifeCycleState = field(init=False)
    """
    Combined representation of the life cycle state of the statechart, to enable an
    efficient tick().
    """

    last_observation_state: LastObservationState = field(init=False)
    """
    Combined representation of the observation every node took most recently, to enable
    an efficient tick().
    """

    observation_data: ObservationData = field(init=False)
    """
    The data every node observes, beside the truth values of
    :attr:`observation_state`.
    """

    last_observation_data: ObservationData = field(init=False)
    """
    The data of the observation every node took most recently, beside the truth values
    of :attr:`last_observation_state`.
    """

    state_history: StateHistory = field(default_factory=StateHistory, init=False)
    """
    The history of how the state of the statechart changed over time.
    """

    compiler: StatechartCompiler = field(init=False, repr=False, compare=False)
    """
    Compiles this statechart and keeps track of what changed since it compiled last.
    """

    _open_modifications: int = field(default=0, init=False, repr=False)
    """
    How many :class:`StatechartModification` blocks are open on this statechart.
    """

    _open_rewriting_modifications: int = field(default=0, init=False, repr=False)
    """
    How many of the open :class:`StatechartModification` blocks rewrite compiled nodes.
    """

    _requested_resets: list[StatechartNode] = field(
        default_factory=list, init=False, repr=False
    )
    """
    The nodes :meth:`request_reset` was called for since the latest settled tick, in
    order.
    """

    _modification_error: BaseException | None = field(
        default=None, init=False, repr=False
    )
    """
    The error with which a :meth:`modify` block broke this statechart, or None while no
    block raised after it changed the structure.
    """

    _nodes: list[StatechartNode] = field(default_factory=list, init=False, repr=False)
    """
    Cache of all nodes in index order, appended to in :meth:`add_node`.

    Reading this instead of rebuilding the list from `rx_graph` on every access is what
    keeps :meth:`tick` cheap.
    """

    ticking_framework: Framework | None = field(init=False, default=None)
    """
    The framework that ticks the nodes on the top layer whose class names none, see
    :meth:`name_ticking_framework`; a node below them takes the framework of its parent.
    """

    is_shared: bool = field(init=False, default=False)
    """
    Whether copies of this statechart may live in other processes, from when a
    synchronizer started keeping it in step; only then may the children of a node be
    changed by the framework that ticks it alone.
    """

    _nodes_by_id: dict[str, StatechartNode] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    The nodes of :attr:`_nodes` by their :attr:`~cramph.node.StatechartNode._node_id`.
    """

    _choosing_nodes: list[CompositeNodeChoosingItsChild] = field(
        default_factory=list, init=False, repr=False
    )
    """
    Cache of all :class:`~cramph.composites.CompositeNodeChoosingItsChild` nodes,
    checked every tick in :meth:`_let_waiting_nodes_choose_their_child`.
    """

    _cancel_nodes: list[CancelStatechart] = field(
        default_factory=list, init=False, repr=False
    )
    """
    Cache of all :class:`CancelStatechart` nodes, checked every tick in
    :meth:`_end_if_cancelled`.
    """

    _end_nodes: list[EndStatechart] = field(
        default_factory=list, init=False, repr=False
    )
    """
    Cache of all :class:`EndStatechart` nodes, checked every tick in :meth:`is_ended`.
    """

    structure_change_recorder: StructureChangeRecorderInStatechart = field(
        init=False, repr=False, compare=False
    )
    """
    Records the changes to the structure of this statechart in blocks.
    """

    def __post_init__(self) -> None:
        """
        Creates the (initially empty) life cycle, observation and last observation
        states and observation data for this statechart, its compiler and its structure change recorder.
        """
        self.life_cycle_state = LifeCycleState(statechart=self)
        self.observation_state = ObservationState(statechart=self)
        self.last_observation_state = LastObservationState(statechart=self)
        self.observation_data = ObservationData(statechart=self)
        self.last_observation_data = ObservationData(statechart=self)
        self.compiler = StatechartCompiler(statechart=self)
        self.structure_change_recorder = StructureChangeRecorderInStatechart(
            statechart=self
        )

    def create_structure_copy(self) -> Statechart:
        """
        Creates a copy of the statechart, where every node is an instance of the base
        class of its kind with the id of the node it copies, see
        :meth:`~cramph.node.StatechartNode.create_structure_counterpart`.

        This is useful if only the structure of the statechart is needed, for example,
        for visualization.

        :return: The structural copy.
        """
        statechart_copy = Statechart(
            context=self.context, statechart_id=self.statechart_id
        )
        with statechart_copy.modify():
            self._copy_structure_into(statechart_copy=statechart_copy)
        return statechart_copy

    def _copy_structure_into(self, *, statechart_copy: Statechart) -> None:
        """
        Registers the structure counterpart of every node of this statechart in
        `statechart_copy`, which is empty, with the children and the conditions of the
        node it copies.
        """
        # copy nodes in order to make sure index is correct
        for node in self.nodes:
            statechart_copy._register_node(node=node.create_structure_counterpart())
        # link parent/child
        for node in self.get_nodes_by_type(node_type=CompositeNode):
            goal_copy: CompositeNode = statechart_copy.get_node_by_index(
                index=node.index
            )
            children_copies = [
                statechart_copy.get_node_by_index(index=child_node.index)
                for child_node in node.nodes
            ]
            for child_node_copy in children_copies:
                child_node_copy.parent_node_index = node.index
            goal_copy.set_children(children=[*goal_copy.nodes, *children_copies])
        # copy conditions
        for node in self.nodes:
            node_copy = statechart_copy.get_node_by_index(index=node.index)
            for transition_kind in TransitionKind:
                node_copy.set_condition(
                    transition_kind=transition_kind,
                    expression=DerivedConditionVariable.reading_counterparts(
                        condition=node.get_condition(transition_kind=transition_kind),
                        counterpart_of=lambda read: statechart_copy.get_node_by_index(
                            index=read.index
                        ),
                    ),
                )

    @property
    def nodes(self) -> list[StatechartNode]:
        """
        :return: All nodes of the statechart.
        """
        return list(self._nodes)

    @property
    def top_level_nodes(self) -> list[StatechartNode]:
        """
        :return: All nodes that don't belong to a CompositeNode.
        """
        return [node for node in self.nodes if node.parent_node is None]

    @property
    def edges(self) -> list[TransitionCondition]:
        """
        The edges of the underlying graph.

        .. warning:: This may return duplicate edges if a transition uses multiple nodes.

        :return: The edges of the underlying graph.
        """
        return self.rx_graph.edges()

    @property
    def unique_edges(self) -> list[TransitionCondition]:
        """
        :return: The edges of the statechart, without duplicates.
        """
        return list(set(self.edges))

    def modify(
        self, *, rewrites_compiled_nodes: bool = False
    ) -> StatechartModification:
        """
        :param rewrites_compiled_nodes: Whether composite nodes the latest compile
            covered take new children inside the block, however their class decides
            otherwise.
        :return: A block batching changes to this statechart. A compiled statechart
            compiles again once the outermost block ends, keeping the state and the
            history of the nodes it already held.
        """
        return StatechartModification(
            statechart=self, rewrites_compiled_nodes=rewrites_compiled_nodes
        )

    @property
    def is_broken(self) -> bool:
        """
        :return: Whether a :meth:`modify` block raised after it changed the structure,
            so the statechart stays as that block left it, half changed.
        """
        return self._modification_error is not None

    def check_not_broken(self) -> None:
        """
        :raises StatechartBrokenByFailedModificationError: If the statechart
            :attr:`is_broken`.
        """
        if not self.is_broken:
            return
        raise StatechartBrokenByFailedModificationError(
            modification_error=self._modification_error
        ) from self._modification_error

    @property
    def may_rewrite_compiled_nodes(self) -> bool:
        """
        :return: Whether a block of :meth:`modify` that rewrites compiled nodes is open.
        """
        return self._open_rewriting_modifications > 0

    def request_reset(self, *, node: StatechartNode) -> None:
        """
        Puts `node` and everything below it back to not started at the start of the next
        settled tick, so a callback can run a node again without a reset condition.

        What `node` reached this tick stays recorded in the history. It starts again on
        the tick after the reset at the earliest, if its start condition holds then.

        :param node: A node of this statechart.
        :raises NotInStatechartError: If `node` does not belong to this statechart.
        """
        if node._statechart is not self:
            raise NotInStatechartError(name=node.name)
        if node in self._requested_resets:
            return
        self._requested_resets.append(node)
        self.structure_change_recorder.record_change(change=ResetRequest(node=node))

    def take_requested_resets(self) -> list[StatechartNode]:
        """
        :return: The nodes :meth:`request_reset` was called for since this was last
            called, in order. They count as carried out from then on.
        """
        requested_resets = self._requested_resets
        self._requested_resets = []
        return requested_resets

    def request_rebuild(self, *, node: StatechartNode) -> None:
        """
        Builds `node` again on the next compile, because an expression it builds from
        changed, such as the children it reads.

        Called outside a :meth:`modify` block, the statechart compiles right away.

        :param node: A node of this statechart.
        """
        with self.modify():
            if node not in self.compiler.nodes_to_rebuild:
                self.compiler.nodes_to_rebuild.append(node)
            self.compiler.changed_since_compile = True
            self.structure_change_recorder.record_change(
                change=RebuildRequest(node=node)
            )

    def add_node(self, *, node: StatechartNode) -> None:
        """
        Adds a node to the statechart, and expands it right away if it is a
        :class:`CompositeNode`, which adds its children in turn.

        A compiled statechart compiles again once the node joined, or once the outermost
        :meth:`modify` block around the addition ends.

        :param node: The node to add.
        :raises PrerequisiteNotExpandedError: If `node` is a composite node that reads a
            composite node which has not joined this statechart yet.
        :raises NodesMissingContextExtensionsError: If :attr:`context` lacks an
            extension `node` requires to expand.
        """
        self._check_can_join(node=node)
        with self.modify():
            self._register_node(node=node)
            if isinstance(node, CompositeNode):
                self._expand(node=node)

    def _check_can_join(
        self, *, node: StatechartNode, taken_over: StatechartNode | None = None
    ) -> None:
        """
        Rejects `node` before it changes this statechart, so that a rejected node leaves
        it usable; a child created while `node` expands is checked once it joins.

        :param node: The node about to join.
        :param taken_over: A child `node` was handed that it takes over before it adopts
            its children, see :meth:`~cramph.node.CompositeNode.take_over`.
        :raises PrerequisiteNotExpandedError: If `node` is a composite node that reads a
            composite node which has not joined this statechart yet.
        :raises NodesMissingContextExtensionsError: If :attr:`context` lacks an
            extension `node` requires to expand.
        """
        if not isinstance(node, CompositeNode):
            return
        for prerequisite in node.prerequisite_nodes:
            if isinstance(prerequisite, CompositeNode) and (
                prerequisite._statechart is not self
            ):
                raise PrerequisiteNotExpandedError(node=node, prerequisite=prerequisite)
        self.check_context_holds(
            nodes=[node],
            required_extensions_of=lambda expanding_node: (
                expanding_node.context_extensions_required_to_expand
            ),
        )
        node.check_handed_children(taken_over=taken_over)

    def _expand(self, *, node: CompositeNode) -> None:
        """
        Expands `node` in :attr:`context`.

        :param node: The composite node that just joined this statechart, checked by
            :meth:`_check_can_join`.
        """
        node.adopt_handed_children()
        if node.expansion_copied:
            return
        node.expand()

    def _register_node(self, *, node: StatechartNode) -> None:
        """
        Adds a node to the statechart without expanding it, and finalizes its
        initialization.

        :param node: The node to add.
        """
        self.structure_change_recorder.record_change(change=NodeAddition(node=node))
        node.statechart = self
        self._take_inherited_ticking_framework(node=node)
        node.index = self.rx_graph.add_node(node)
        self.life_cycle_state.append_default_value()
        self.observation_state.append_default_value()
        self.last_observation_state.append_default_value()
        self.observation_data.append_default_value()
        self.last_observation_data.append_default_value()
        self._nodes.append(node)
        self._nodes_by_id[node._node_id] = node
        self.compiler.changed_since_compile = True
        if isinstance(node, CancelStatechart):
            self._cancel_nodes.append(node)
        if isinstance(node, EndStatechart):
            self._end_nodes.append(node)
        if isinstance(node, CompositeNodeChoosingItsChild):
            self._choosing_nodes.append(node)
        node._record_structure(recorder=self.structure_change_recorder)

    def apply_change_block_from_json(
        self, *, data: dict[str, Any], **kwargs: Any
    ) -> None:
        """
        Makes the changes of a block a statechart holding the same nodes as this one
        recorded, see :class:`~cramph.statechart_changes.StatechartChangeBlock`.

        :param data: The JSON dict of the block.
        :param kwargs: Forwarded to :func:`~krrood.adapters.json_serializer.from_json`
            for every change.
        """
        block = StatechartChangeBlock.from_json(
            data=data,
            **{
                **DeserializedNodeTracker.from_statechart(
                    statechart=self
                ).create_kwargs(),
                **kwargs,
            },
        )
        block.apply(statechart=self)

    def remove_node(self, *, node: StatechartNode) -> None:
        """
        Removes a node and everything below it from the statechart, and from the node it
        is a child of.

        The nodes that stay keep their order and are numbered anew without gaps.

        :param node: The node to remove.
        :raises NotInStatechartError: If `node` does not belong to this statechart.
        :raises StatechartAlreadyCompiledError: If the latest compile covers `node`.
        :raises RemovedNodeStillReferencedError: If a node that stays refers to a
            removed node through a condition or as a prerequisite.
        :raises ChildrenOwnedByAnotherFrameworkError: If another framework than the one
            running this statechart ticks the parent of `node`, see
            :meth:`~cramph.node.CompositeNode.check_may_change_children`.
        """
        parent_node = node.parent_node
        if parent_node is not None and node in parent_node.nodes:
            parent_node.check_may_change_children()
        self._remove_node(node=node)

    def _remove_node(self, *, node: StatechartNode) -> None:
        """
        Does what :meth:`remove_node` does, without checking which framework ticks the
        parent of `node`, for a removal the framework that ticks it made.
        """
        if node._statechart is not self:
            raise NotInStatechartError(name=node.name)
        if self.compiler.is_compiled and self.compiler.latest_compile_covers(node=node):
            raise StatechartAlreadyCompiledError()
        removed_nodes = [node, *node.descendants]
        kept_nodes = [kept for kept in self._nodes if kept not in removed_nodes]
        self._check_not_referenced(removed_nodes=removed_nodes, kept_nodes=kept_nodes)
        with self.modify():
            self.structure_change_recorder.record_change(change=NodeRemoval(node=node))
            parent_node = node.parent_node
            if parent_node is not None and node in parent_node.nodes:
                parent_node._stop_listing_child(child=node)
            self._renumber(kept_nodes=kept_nodes)
            self.compiler.nodes_to_rebuild = [
                rebuilt
                for rebuilt in self.compiler.nodes_to_rebuild
                if rebuilt in kept_nodes
            ]
            for removed_node in removed_nodes:
                removed_node._statechart = None
                removed_node.index = None
                removed_node.parent_node_index = None

    def replace(
        self, *, node: StatechartNode, replacement: StatechartNode | Match
    ) -> None:
        """
        Puts `replacement` where `node` is among the children of the control structure
        node holding it, or on the top level. A composite `replacement` holding `node`
        keeps it as its child and decides its transitions anew; otherwise `node` leaves
        with everything below it.

        :param node: A node of this statechart, on the top level or a child of a control
            structure node.
        :param replacement: The node to put in its place, which belongs to no
            statechart yet, or a statement of it.
        :raises NotInStatechartError: If `node` does not belong to this statechart.
        :raises NotHeldByControlStructureNodeError: If a node other than a control structure node
            holds `node`.
        :raises StatechartAlreadyCompiledError: If the latest compile covers `node`.
        :raises ChildrenOwnedByAnotherFrameworkError: If another framework than the one
            running this statechart ticks the node holding `node`, see
            :meth:`~cramph.node.CompositeNode.check_may_change_children`.
        """
        if node._statechart is not self:
            raise NotInStatechartError(name=node.name)
        holder = node.parent_node
        if holder is not None and not isinstance(holder, ControlStructureNode):
            raise NotHeldByControlStructureNodeError(node=node, parent=holder)
        if self.compiler.is_compiled and self.compiler.latest_compile_covers(node=node):
            raise StatechartAlreadyCompiledError()
        replacement = ControlStructureNode._as_node(node=replacement)
        if holder is not None:
            holder.check_may_change_children()
            holder._check_is_not_a_child(node=replacement)
            holder._check_can_be_a_child(node=replacement)
        holds_node = isinstance(replacement, CompositeNode) and any(
            child is node for child in replacement.nodes
        )
        self._check_can_join(node=replacement, taken_over=node if holds_node else None)
        with self.modify():
            replacement.parent_node = holder
            self._register_node(node=replacement)
            if holder is not None:
                holder.list_in_place_of(child=node, substitute=replacement)
            if holds_node:
                replacement.take_over(node=node)
            if isinstance(replacement, CompositeNode):
                self._expand(node=replacement)
            if holder is not None:
                holder._wire_children()
                if holder.parent_node is not None:
                    holder.parent_node._succeed_at_its_goal(child=holder)
            if not holds_node:
                self.remove_node(node=node)

    @staticmethod
    def _check_not_referenced(
        *, removed_nodes: list[StatechartNode], kept_nodes: list[StatechartNode]
    ) -> None:
        """
        :raises RemovedNodeStillReferencedError: If a node of `kept_nodes` refers to a
            node of `removed_nodes` through a condition or as a prerequisite.
        """
        for kept_node in kept_nodes:
            referenced_nodes = list(kept_node.prerequisite_nodes) + [
                dependency
                for condition in kept_node.effective_conditions
                for dependency in condition.node_dependencies
            ]
            for referenced_node in referenced_nodes:
                if referenced_node in removed_nodes:
                    raise RemovedNodeStillReferencedError(
                        removed_node=referenced_node, referencing_node=kept_node
                    )

    def _renumber(self, *, kept_nodes: list[StatechartNode]) -> None:
        """
        Keeps only `kept_nodes`, numbering them anew in their current order.

        The graph loses its edges, which the next compile adds again.

        :param kept_nodes: The nodes that stay, in index order.
        """
        kept_indices = [kept_node.index for kept_node in kept_nodes]
        new_index_of = {old: new for new, old in enumerate(kept_indices)}
        for state in (
            self.life_cycle_state,
            self.observation_state,
            self.last_observation_state,
        ):
            state.data = state.data[kept_indices]
        for observation_data in (self.observation_data, self.last_observation_data):
            observation_data.keep_only(indices=kept_indices)
        for kept_node in kept_nodes:
            if kept_node.parent_node_index is not None:
                kept_node.parent_node_index = new_index_of[kept_node.parent_node_index]
        self._number_nodes(nodes=kept_nodes)
        self._requested_resets = [
            requested_node
            for requested_node in self._requested_resets
            if requested_node in kept_nodes
        ]

    def _number_nodes(self, *, nodes: list[StatechartNode]) -> None:
        """
        Holds `nodes` in this order, numbering them from 0, in a graph without edges,
        which the next compile adds again.

        :param nodes: Every node of this statechart, with the parent indices of the new
            numbering.
        """
        self.rx_graph = rx.PyDAG(multigraph=True)
        for node in nodes:
            node.index = self.rx_graph.add_node(node)
        self._nodes = nodes
        self._nodes_by_id = {node._node_id: node for node in nodes}
        self._cancel_nodes = [
            cancel_node
            for cancel_node in nodes
            if isinstance(cancel_node, CancelStatechart)
        ]
        self._end_nodes = [
            end_node for end_node in nodes if isinstance(end_node, EndStatechart)
        ]
        self._choosing_nodes = [
            choosing_node
            for choosing_node in nodes
            if isinstance(choosing_node, CompositeNodeChoosingItsChild)
        ]

    def add_nodes(self, *, nodes: list[StatechartNode]) -> None:
        """
        Adds every node in `nodes` to the statechart in one :meth:`modify` block, see
        :meth:`add_node`.

        :param nodes: The nodes to add.
        """
        with self.modify():
            for node in nodes:
                self.add_node(node=node)

    def get_node_by_index(self, *, index: int) -> StatechartNode:
        """
        :param index: The :attr:`~StatechartNode.index` of the node to look up.
        :return: The node with the given index.
        """
        return self.rx_graph.get_node_data(index)

    def get_node_by_id(self, *, node_id: str) -> StatechartNode:
        """
        :param node_id: The :attr:`~StatechartNode._node_id` of the node to look up.
        :return: The node with the given id.
        :raises NodeWithIdNotFoundError: If this statechart holds no node with that id.
        """
        node = self.find_node_by_id(node_id=node_id)
        if node is None:
            raise NodeWithIdNotFoundError(node_id=node_id)
        return node

    def find_node_by_id(self, *, node_id: str) -> StatechartNode | None:
        """
        :param node_id: The :attr:`~StatechartNode._node_id` of the node to look up.
        :return: The node with the given id, or None if this statechart holds none.
        """
        return self._nodes_by_id.get(node_id)

    def check_context_holds(
        self,
        *,
        nodes: list[StatechartNode],
        required_extensions_of: Callable[
            [StatechartNode], tuple[type[ContextExtension], ...]
        ],
    ) -> None:
        """
        :param nodes: The nodes to check.
        :param required_extensions_of: Gives the extension types a node requires.
        :raises NodesMissingContextExtensionsError: If :attr:`context` lacks an
            extension a node in `nodes` requires.
        """
        nodes_by_missing_extension = {}
        for node in nodes:
            for extension_type in required_extensions_of(node):
                if self.context.get_extension(extension_type=extension_type) is None:
                    nodes_by_missing_extension.setdefault(extension_type, []).append(
                        node
                    )
        if nodes_by_missing_extension:
            raise NodesMissingContextExtensionsError(
                nodes_by_missing_extension=nodes_by_missing_extension
            )

    def tick(self) -> None:
        """
        Executes a single tick of the statechart in its :attr:`context`.

        Every node a reset was requested for is reset, see :meth:`request_reset`, and
        every node is brought to the state it reaches in this tick, see
        :class:`~cramph.compiled_tick.CompiledTick`, then every node waiting for a child
        chooses one, then the life cycle callbacks of every change run and the tick is
        recorded. A :class:`CancelStatechart` that started in this
        tick ends the statechart only after that, even if a
        :class:`~cramph.state_history.StateHistoryObserver` of the record failed, see
        :meth:`_end_if_cancelled`.

        If the statechart changed since it compiled last, or the kinematic structure of
        the world did, it compiles again before this tick settles once every
        :class:`~cramph.compiler.RecompileCallback` is at rest, see
        :meth:`~cramph.compiler.StatechartCompiler.compile`; a change made by a
        callback of this tick is picked up by the next one. While a change of the
        statechart waits for that, no node changes its state, so nothing runs on the
        tick compiled before the change.

        :raises StatechartBrokenByFailedModificationError: If a :meth:`modify` block of
            this statechart raised.
        """
        self.check_not_broken()
        self.compiler.compile_if_changed()
        if not self.compiler.changed_since_compile:
            changes = self.compiler.compiled_tick.settle()
            # Before the callbacks, so a child is chosen against the world as it was
            # when the nodes starting beside it in this tick had not acted yet.
            self._let_waiting_nodes_choose_their_child()
            for change in changes:
                change.run_callback()
        try:
            self.record_state(
                tick_count=self.context.tick_count, time=self.context.clock()
            )
        finally:
            self._end_if_cancelled()

    def record_state(
        self,
        *,
        tick_count: int,
        time: float,
        cancelled_by: StatechartNode | None = None,
        cancellation_error: Exception | None = None,
    ) -> None:
        """
        Records the current state of every node in :attr:`state_history`, which tells
        its observers.

        :param tick_count: The number of ticks run by now.
        :param time: The time the state is taken at, see
            :attr:`~cramph.state_history.StateHistoryItem.time`.
        :param cancelled_by: The node whose cancellation ends the statechart with this
            state, None if it does not end it.
        :param cancellation_error: The exception `cancelled_by` ends the statechart
            with.
        """
        self.state_history.append(
            next_item=StateHistoryItem(
                tick_count=tick_count,
                time=time,
                life_cycle_state=self.life_cycle_state,
                observation_state=self.observation_state,
                observation_data_changes=self.state_history.observation_data_changes(
                    observation_data=self.observation_data
                ),
                cancelled_by=cancelled_by,
                cancellation_error=cancellation_error,
            )
        )

    def _let_waiting_nodes_choose_their_child(self) -> None:
        """
        Lets every node waiting for a child whose children this framework may change
        choose one, in one :meth:`modify` block, so the statechart compiles at most once.
        The others wait for the change of the framework that ticks them.

        Choosing waits until every :class:`~cramph.compiler.RecompileCallback` is at rest.
        """
        waiting_nodes = [
            node
            for node in self._choosing_nodes
            if node.is_waiting_for_a_child and node.may_change_children
        ]
        if not waiting_nodes:
            return
        self.compiler.when_held_still(
            step=lambda: self._choose_children_of(waiting_nodes=waiting_nodes)
        )

    def _choose_children_of(
        self, *, waiting_nodes: list[CompositeNodeChoosingItsChild]
    ) -> None:
        """
        Let every node of `waiting_nodes` choose its child, compiling once for all.

        A choice may hand another node its child, or let the chooser of another node
        answer, so the nodes still waiting are asked again until a round chooses
        nothing.
        """
        with self.modify():
            while waiting_nodes:
                for node in waiting_nodes:
                    if node.is_waiting_for_a_child:
                        node.choose_child()
                still_waiting = [
                    node for node in waiting_nodes if node.is_waiting_for_a_child
                ]
                if len(still_waiting) == len(waiting_nodes):
                    return
                waiting_nodes = still_waiting

    def name_ticking_framework(self, *, framework: Framework | None) -> None:
        """
        Names `framework` as :attr:`ticking_framework`, and lets every node that names
        no ticking framework take it from its parent, or on the top layer `framework`.
        """
        self.ticking_framework = framework
        self._take_inherited_ticking_frameworks(nodes=self.top_level_nodes)

    def _take_inherited_ticking_frameworks(
        self, *, nodes: list[StatechartNode]
    ) -> None:
        """
        Lets each of `nodes` and then the nodes below it take an inherited ticking
        framework, see :meth:`_take_inherited_ticking_framework`.
        """
        for node in nodes:
            self._take_inherited_ticking_framework(node=node)
            self._take_inherited_ticking_frameworks(nodes=node.children)

    def _take_inherited_ticking_framework(self, *, node: StatechartNode) -> None:
        """
        Names the ticking framework of the parent of `node`, or :attr:`ticking_framework`
        on the top layer, as the one that ticks `node`, unless `node` names one, every
        framework ticks it or it does not
        :attr:`~cramph.node.StatechartNode.inherits_ticking_framework`.
        """
        if (
            node.ticking_framework is not None
            or node.is_ticked_by_every_framework
            or not node.inherits_ticking_framework
        ):
            return
        parent = node.parent_node
        node.ticking_framework = (
            self.ticking_framework if parent is None else parent.ticking_framework
        )

    def get_nodes_by_type(
        self, *, node_type: type[GenericStatechartNode]
    ) -> list[GenericStatechartNode]:
        """
        :param node_type: The node type to filter for.
        :return: All nodes that are an instance of `node_type`.
        """
        return [node for node in self.nodes if isinstance(node, node_type)]

    def get_preceding_node_by_type(
        self, *, node: StatechartNode, node_type: type[GenericStatechartNode]
    ) -> GenericStatechartNode | None:
        """
        :param node: A node of this statechart.
        :param node_type: The node type to look for.
        :return: The closest node of `node_type` that runs before `node`, see
            :meth:`get_preceding_nodes_by_type`, or None if there is none.
        """
        return next(
            iter(self.get_preceding_nodes_by_type(node=node, node_type=node_type)), None
        )

    def get_preceding_nodes_by_type(
        self, *, node: StatechartNode, node_type: type[GenericStatechartNode]
    ) -> list[GenericStatechartNode]:
        """
        :param node: A node of this statechart.
        :param node_type: The node type to look for.
        :return: Every node of `node_type` that runs before `node`, closest first,
            searching the nodes left of `node` and of each of its ancestors.
        """
        return [
            earlier
            for ancestor_or_self in [node, *node.path]
            for sibling in reversed(ancestor_or_self.left_siblings)
            for earlier in reversed([sibling, *sibling.descendants])
            if isinstance(earlier, node_type)
        ]

    def is_ended(self) -> bool:
        """
        :return: True if the statechart is done, meaning at least one
            :class:`EndStatechart` observes True, False otherwise.
        """
        return any(
            self.observation_state[node] == ObservationStateValue.TRUE
            for node in self._end_nodes
        )

    def _end_if_cancelled(self) -> None:
        """
        Ends the statechart if a :class:`CancelStatechart` node started in the current
        tick: every other node still running or paused is interrupted, which is recorded
        as the last snapshot of :attr:`state_history`, naming the first such cancel
        node and its exception, and then that exception is raised.
        """
        cancelling_node = next(
            (node for node in self._cancel_nodes if node.has_pending_exception), None
        )
        if cancelling_node is None:
            return
        for change in self._interrupt_unfinished_nodes(cancelling_node=cancelling_node):
            change.run_callback()
        try:
            self.record_state(
                tick_count=self.context.tick_count,
                time=self.context.clock(),
                cancelled_by=cancelling_node,
                cancellation_error=cancelling_node.pending_exception,
            )
        finally:
            cancelling_node.raise_pending_exception()

    def _interrupt_unfinished_nodes(
        self, *, cancelling_node: CancelStatechart
    ) -> list[LifeCycleChange]:
        """
        :param cancelling_node: The node cancelling the statechart, which is left as it
            is.
        :return: The change of every node but `cancelling_node` that was running or
            paused and is interrupted now.
        """
        changes = [
            LifeCycleChange(
                node=node,
                previous_state=node.life_cycle_state,
                new_state=LifeCycleValue.INTERRUPTED,
            )
            for node in self.nodes
            if node is not cancelling_node
            and node.life_cycle_state in (LifeCycleValue.RUNNING, LifeCycleValue.PAUSED)
        ]
        for change in changes:
            self.life_cycle_state[change.node] = change.new_state
        return changes

    def cleanup_nodes(self) -> None:
        """
        Calls :meth:`~StatechartNode.cleanup` on every node, in :attr:`context`.
        """
        for node in self.nodes:
            node.cleanup()

    def draw(self, *, file_name: Path) -> None:
        """
        Uses graphviz to draw the statechart and safe it at `file_name`.

        :param file_name: Where to save the resulting file.
        """
        StatechartGraphviz(statechart=self).to_dot_graph_pdf(file_name=file_name)

    @property
    def layers(self) -> list[list[StatechartNode]]:
        """
        :return: The nodes layer by layer, from the top-level nodes down to the most
            deeply nested children, each layer in order.
        """
        layers = []
        layer = self.top_level_nodes
        while layer:
            layers.append(layer)
            layer = [child for node in layer for child in node.children]
        return layers

    def visualize(
        self,
        *,
        backend: GraphVisualizerBackend = GraphVisualizerBackend.CYTOSCAPE,
        layout: GraphLayout = GraphLayout.LAYERED,
    ) -> GraphVisualizerBase:
        """
        Open an interactive visualization of the nodes and their children,
        see
        :class:`~cramph.plotters.interactive_graph.StatechartGraphVisualizer`.

        :param backend: The rendering technology to use.
        :param layout: The algorithm used to place the nodes.
        :return: The running visualizer.
        """
        visualizer = StatechartGraphVisualizer(statechart=self).create_visualizer(
            backend=backend, layout=layout
        )
        visualizer.run()
        return visualizer

    def plot_gantt_chart(
        self,
        *,
        path: Path = Path("ganttchart.pdf"),
        context: StatechartContext | None = None,
        second_length_in_cm: float = 2.0,
        uses_clock_time: bool = False,
    ) -> None:
        """
        Renders a Gantt chart of :attr:`state_evolution_history` and saves it at `path`.

        :param path: Where to save the resulting PDF.
        :param context: If given, the x-axis is scaled to seconds using its
            :attr:`~StatechartContext.tick_duration` instead of ticks.
        :param second_length_in_cm: Width in cm of one second on the x-axis.
        :param uses_clock_time: Whether the x-axis shows the seconds the snapshots were
            taken at, see :attr:`HistoryGanttChartPlotter.uses_clock_time`.
        """
        HistoryGanttChartPlotter(
            statechart=self,
            second_width_in_cm=second_length_in_cm,
            context=context,
            uses_clock_time=uses_clock_time,
        ).plot_gantt_chart(file_name=path)

    def to_json(self, **kwargs: Any) -> dict[str, Any]:
        """
        World entities are written as references, because whoever reads a statechart
        resolves them against its own world, which has the same entities.

        :return: The JSON representation of this statechart, including all nodes and the
            transition conditions of every node the document holds.
        """
        return {
            **super().to_json(**kwargs),
            StatechartJSONKey.STATECHART_ID: to_json(self.statechart_id),
            **self.nodes_from_to_json(first_node_index=0, **kwargs),
        }

    def nodes_from_to_json(
        self,
        *,
        first_node_index: int,
        stop_node_index: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        World entities are written as references, see :meth:`to_json`.

        :param first_node_index: The index of the first node to write.
        :param stop_node_index: The index of the first node not to write, None to write
            every node from `first_node_index` on.
        :return: The JSON representation of the nodes from `first_node_index` up to
            `stop_node_index` and of their transition conditions, which
            :meth:`add_nodes_from_json` adds to a statechart holding the nodes before
            them.
        """
        kwargs = {**kwargs, **WorldEntityReferenceWriter().create_kwargs()}
        written_nodes = self.nodes[first_node_index:stop_node_index]
        return {
            StatechartJSONKey.NODES: [
                to_json(node, **kwargs) for node in written_nodes
            ],
            StatechartJSONKey.CONDITIONS: [
                condition.to_json(**kwargs)
                for node in written_nodes
                for condition in node.conditions
            ],
            StatechartJSONKey.CHILDREN: {
                node.parent_node.index: [
                    child.index for child in node.parent_node.nodes
                ]
                for node in written_nodes
                if node.parent_node is not None
            },
            StatechartJSONKey.CHOSEN_CHILDREN: {
                node.index: [child.index for child in node.chosen_children]
                for node in written_nodes
                if isinstance(node, CompositeNodeChoosingItsChild)
                and node.chosen_children
            },
        }

    @classmethod
    def _from_json(
        cls, *, data: dict[str, Any], context: StatechartContext, **kwargs: Any
    ) -> Self:
        """
        Reconstructs a statechart from its JSON representation, as produced by
        :meth:`to_json`: first all nodes, then the transition conditions of every node
        the document holds, then the children of every goal in the order it was written
        with. The goals are not expanded again, because they expanded before they were
        serialized.

        :param data: The JSON dict.
        :param context: The context the deserialized statechart is built and run in.
        :param kwargs: Forwarded to :func:`~krrood.adapters.json_serializer.from_json`
            for every node.
        :return: The deserialized statechart.
        """
        statechart = cls(
            context=context,
            statechart_id=from_json(data[StatechartJSONKey.STATECHART_ID]),
        )
        with statechart.modify():
            statechart._register_nodes_from_json(data=data, **kwargs)
        return statechart

    def add_nodes_from_json(self, *, data: dict[str, Any], **kwargs: Any) -> None:
        """
        Adds the nodes written by :meth:`nodes_from_to_json` of a statechart holding the
        same nodes as this one before them, in one :meth:`modify` block.

        The nodes are not expanded again, because they expanded before they were
        written, and their conditions may read the nodes this statechart already holds.

        :param data: The JSON dict.
        :param kwargs: Forwarded to :func:`~krrood.adapters.json_serializer.from_json`
            for every node.
        """
        with self.modify():
            self._register_nodes_from_json(
                data=data,
                **{
                    **DeserializedNodeTracker.from_statechart(
                        statechart=self
                    ).create_kwargs(),
                    **kwargs,
                },
            )

    def _register_nodes_from_json(self, *, data: dict[str, Any], **kwargs: Any) -> None:
        """
        Registers the written nodes, then their transition conditions, then hands every
        goal holding one of them its children in the order it was written with.
        """
        DeserializedNodeTracker.from_kwargs(from_json_kwargs=kwargs)
        for json_data in data[StatechartJSONKey.NODES]:
            node = from_json(json_data, **kwargs)
            self._register_node(node=node)
        for json_data in data[StatechartJSONKey.CONDITIONS]:
            transition = TransitionCondition.from_json(data=json_data, **kwargs)
            transition.owner._set_transition(transition=transition)
        for parent_index, child_indices in data[StatechartJSONKey.CHILDREN].items():
            # JSON writes the integer keys as strings
            self.get_node_by_index(index=int(parent_index))._hold_children_of_owner(
                children=[
                    self.get_node_by_index(index=child_index)
                    for child_index in child_indices
                ]
            )
        for node_index, child_indices in data[
            StatechartJSONKey.CHOSEN_CHILDREN
        ].items():
            ChosenChildrenChange(
                node=self.get_node_by_index(index=int(node_index)),
                children=[
                    self.get_node_by_index(index=child_index)
                    for child_index in child_indices
                ],
            ).apply(statechart=self)

    def sanity_check(self) -> None:
        """
        Executes a sanity check on the statechart to ensure that it is valid.
        """
        if len(self.nodes) == 0:
            raise EmptyStatechartError()
