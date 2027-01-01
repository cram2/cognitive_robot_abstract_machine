"""
Exceptions raised while building, compiling, modifying and running statecharts.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from datetime import timedelta
from uuid import UUID

from typing_extensions import TYPE_CHECKING

from krrood.adapters.exceptions import JSONSerializationError
from krrood.exceptions import DataclassException
from krrood.symbolic_math.symbolic_math import FloatVariable, Scalar
from krrood_synchronization.messages import Sender, StreamPosition

if TYPE_CHECKING:
    from cramph.composites import ChildChooser, CompositeNodeChoosingItsChild
    from cramph.context import ContextExtension
    from cramph.data_types import Framework, TransitionKind
    from cramph.node import NodeStateVariable, StatechartNode, TransitionCondition


@dataclass(kw_only=True)
class StatechartError(DataclassException, ABC):
    """
    Base class for errors in a statechart.
    """


@dataclass(kw_only=True)
class NodeInitializationError(StatechartError, ABC):
    """
    Base class for errors that a single node raises while it is set up or built.
    """

    node: StatechartNode
    """
    The node that could not be initialized.
    """


@dataclass(kw_only=True)
class EmptyStatechartError(StatechartError):
    """
    Raised when a statechart without any node is executed.
    """

    def error_message(self) -> str:
        return "Statechart is empty."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NodeAlreadyBelongsToDifferentNodeError(NodeInitializationError):
    """
    Raised when a node that is already part of the statechart is added a second time.
    """

    new_node: StatechartNode
    """
    The node that was about to be added again.
    """

    def error_message(self) -> str:
        if self.new_node.parent_node is not None:
            parent_name = self.new_node.parent_node.unique_name
        else:
            parent_name = "top level of statechart"
        return f'Node "{self.new_node.unique_name}" already belongs to "{parent_name}".'

    def suggest_correction(self) -> str:
        return "Create a copy of the node or remove it from its current parent first."


@dataclass(kw_only=True)
class EndInCompositeNodeError(NodeInitializationError):
    """
    Raised when a node that ends the statechart is added as a child of a composite
    statechart node.
    """

    def error_message(self) -> str:
        return "Composite nodes are not allowed to have EndStatechart as a child."

    def suggest_correction(self) -> str:
        return "Use a different node type or move the EndStatechart node outside the CompositeNode."


@dataclass(kw_only=True)
class ChildCannotFailError(NodeInitializationError):
    """
    Raised when a template that only moves on once a child failed is handed a child that
    cannot fail.
    """

    child: StatechartNode
    """
    The child that has no way to fail on its own.
    """

    def error_message(self) -> str:
        return (
            f'"{self.child.unique_name}" cannot fail, but "{self.node.unique_name}" '
            f"only moves on once it failed."
        )

    def suggest_correction(self) -> str:
        return (
            "Give the child a fail condition, for example one reading a monitor that "
            "decides when to give up on it."
        )


@dataclass(kw_only=True)
class ChildTransitionAlreadyWiredError(NodeInitializationError):
    """
    Raised when a child handed to a template already has one of its life cycle
    transitions wired, which is the template's to decide.
    """

    child: StatechartNode
    """
    The child whose transition was already wired.
    """

    transition_kind: TransitionKind
    """
    The transition that was already wired.
    """

    def error_message(self) -> str:
        return (
            f"The {self.transition_kind.name.lower()} condition of "
            f'"{self.child.unique_name}" was wired before it was passed to '
            f'"{self.node.unique_name}", which decides it.'
        )

    def suggest_correction(self) -> str:
        return (
            "Leave the child's life cycle to the template, or express the condition "
            "where the template cannot: a fail condition stays with the node itself."
        )


@dataclass(kw_only=True)
class TransitionHasNoOutcomeError(StatechartError):
    """
    Raised when the outcome of a transition that does not end a node is asked for.
    """

    transition_kind: TransitionKind
    """
    The transition whose outcome was asked for.
    """

    def error_message(self) -> str:
        return (
            f"The {self.transition_kind.name.lower()} transition does not end a node, "
            f"so it has no outcome."
        )

    def suggest_correction(self) -> str:
        return "Only ask the transitions that end a node for their outcome."


@dataclass(kw_only=True)
class UnknownTransitionKindError(StatechartError):
    """
    Raised when a node is asked for a transition of a kind it does not have.
    """

    transition_kind: TransitionKind
    """
    The kind that was asked for.
    """

    def error_message(self) -> str:
        return f"{self.transition_kind!r} is not a kind of transition."

    def suggest_correction(self) -> str:
        return "Pass a member of TransitionKind."


@dataclass(kw_only=True)
class CompositeNodeWithoutChildrenError(NodeInitializationError):
    """
    Raised when a composite node that exists to hold child nodes is built without any.
    """

    def error_message(self) -> str:
        return f'CompositeNode "{self.node.unique_name}" was given no child nodes.'

    def suggest_correction(self) -> str:
        return "Pass at least one node to it, or leave it out entirely."


@dataclass(kw_only=True)
class NodeNotBuiltError(NodeInitializationError):
    """
    Raised when the build artifacts of a node are read before it has been built.
    """

    def error_message(self) -> str:
        return f'Node "{self.node.unique_name}" has not been built yet.'

    def suggest_correction(self) -> str:
        return "Compile the statechart before reading a node's build artifacts."


@dataclass(kw_only=True)
class CyclicNodeDependencyError(NodeInitializationError):
    """
    Raised when nodes depend on each other in a cycle, so no build order exists.
    """

    cycle: list[StatechartNode]
    """
    The nodes forming the cycle, in the order in which they depend on each other.
    """

    def error_message(self) -> str:
        cycle = " -> ".join(node.unique_name for node in self.cycle)
        return f"Nodes depend on each other in a cycle: {cycle}."

    def suggest_correction(self) -> str:
        return "Break the cycle so the nodes can be expanded and built in some order."


@dataclass(kw_only=True)
class TickDoesNotSettleError(StatechartError):
    """
    Raised when passes through a statechart return it to a state it already had within
    one tick, or still change it after the most passes one tick may take.
    """

    pass_limit: int
    """
    The most passes that may change the statechart within one tick.
    """

    passes_taken: int
    """
    The passes that changed the statechart before the tick was stopped.
    """

    unsettled_nodes: list[StatechartNode]
    """
    The nodes whose state the last pass changed.
    """

    def error_message(self) -> str:
        names = ", ".join(node.unique_name for node in self.unsettled_nodes)
        return (
            f"The statechart did not settle within one tick after "
            f"{self.passes_taken} of at most {self.pass_limit} passes, at {names}."
        )

    def suggest_correction(self) -> str:
        return (
            "Check whether these nodes read each other's observations in a way no state "
            "satisfies, for example each observing True while the other does not."
        )


@dataclass(kw_only=True)
class NodeNotFoundError(StatechartError):
    """
    Raised when a node is looked up by name and the statechart has no such node.
    """

    name: str
    """
    The name that was looked up.
    """

    def error_message(self) -> str:
        return f"Node '{self.name}' not found in Statechart."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class NodeWithIdNotFoundError(StatechartError):
    """
    Raised when a node is looked up by its id and the statechart has no such node.
    """

    node_id: str
    """
    The id that was looked up.
    """

    def error_message(self) -> str:
        return f"The statechart holds no node with the id '{self.node_id}'."

    def suggest_correction(self) -> str:
        return (
            "Look the node up in the statechart it joined, or in a copy that took over "
            "every change the node joined that statechart through."
        )


@dataclass(kw_only=True)
class ReportedNodeNotInStatechartError(StatechartError):
    """
    Raised when a server reports the states of nodes a copy of its statechart does not
    hold.
    """

    node_ids: list[str]
    """
    The ids of the reported nodes the copy does not hold.
    """

    def error_message(self) -> str:
        return (
            f"The states of the nodes {self.node_ids} were reported, but the statechart "
            f"holds no nodes with these ids."
        )

    def suggest_correction(self) -> str:
        return (
            "Take over the states only into a copy of the reported statechart that "
            "holds every node the server added, for example through its change blocks."
        )


@dataclass(kw_only=True)
class UnknownConditionVariableError(StatechartError):
    """
    Raised when a rendered condition names a variable that no node offers.
    """

    variable_name: str
    """
    The name the rendered condition uses for the variable.
    """

    def error_message(self) -> str:
        return f'The condition names "{self.variable_name}", which no node offers.'

    def suggest_correction(self) -> str:
        return (
            "Name a predicate of a node, e.g. 'observes_true', 'last_observed_true' or "
            "'is_succeeded'."
        )


@dataclass(kw_only=True)
class UnsupportedConditionSyntaxError(StatechartError):
    """
    Raised when a rendered condition contains syntax that has no meaning as a condition.
    """

    unsupported_part: str
    """
    The part of the rendered condition that is not supported.
    """

    def error_message(self) -> str:
        return (
            f'The condition contains "{self.unsupported_part}", which is not supported.'
        )

    def suggest_correction(self) -> str:
        return (
            "Write the condition from quoted node predicates, True and False, combined "
            "with 'and', 'or' and 'not'."
        )


@dataclass(kw_only=True)
class NotInStatechartError(StatechartError):
    """
    Raised when an operation that requires a surrounding statechart is performed on a
    node that does not belong to one.
    """

    name: str
    """
    The name of the node that does not belong to a statechart.
    """

    def error_message(self) -> str:
        return f"Operation can't be performed because node '{self.name}' does not belong to a Statechart."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class InvalidConditionError(StatechartError):
    """
    Base class for errors raised when a condition is set to an unusable expression.
    """

    condition: TransitionCondition
    """
    The condition that was about to be set.
    """

    new_expression: Scalar
    """
    The rejected expression.
    """

    def reason(self) -> str:
        """
        Returns why the expression is not a valid condition.
        """
        raise NotImplementedError

    def error_message(self) -> str:
        return f'Invalid {self.condition.kind.name} condition of node "{self.condition.owner.unique_name}": "{self.new_expression}". Reason: "{self.reason()}"'

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class InputNotExpressionError(InvalidConditionError):
    """
    Raised when a condition is set to something that is not a symbolic expression.
    """

    def reason(self) -> str:
        return "Input is not an expression."

    def suggest_correction(self) -> str:
        return "did you forget '.observes_true'?"


@dataclass(kw_only=True)
class SelfInStartConditionError(InvalidConditionError):
    """
    Raised when the start condition of a node references the node itself.
    """

    def reason(self) -> str:
        return "Start condition cannot contain the node itself."


@dataclass(kw_only=True)
class UnsupportedConditionVariableError(InvalidConditionError):
    """
    Raised when a condition contains a variable that is not a two-valued predicate of a
    node, such as a node's observation, which may be unknown.
    """

    unsupported_variable: FloatVariable
    """
    The variable in the condition that a transition may not read.
    """

    def reason(self) -> str:
        return (
            f'Contains "{self.unsupported_variable}", which a transition may not read.'
        )

    def suggest_correction(self) -> str:
        return (
            "Use a predicate of a node, e.g. 'node.observes_true', "
            "'node.last_observed_true' or 'node.is_failed'."
        )


@dataclass(kw_only=True)
class ConditionScopeError(InvalidConditionError):
    """
    Raised when a condition references a node from a different scope level.

    A condition may only reference the owning node itself or nodes sharing the same
    parent.
    """

    dependency: StatechartNode
    """
    The referenced node that lives in a different scope than the condition's owner.
    """

    def reason(self) -> str:
        owner_scope = self._scope_name(node=self.condition.owner)
        dependency_scope = self._scope_name(node=self.dependency)
        return (
            f'References "{self.dependency.unique_name}" from scope "{dependency_scope}", '
            f'but the condition\'s owner lives in scope "{owner_scope}". '
            f"Conditions may only reference the node itself or its siblings."
        )

    def suggest_correction(self) -> str:
        return "Reference a sibling of the owning node instead, e.g. the template node that contains the dependency."

    @staticmethod
    def _scope_name(*, node: StatechartNode) -> str:
        """
        Returns the name of the scope level that a node belongs to.

        Top-level nodes are called "top level".
        """
        parent_node = node.parent_node
        if parent_node is None:
            return "top level"
        return parent_node.unique_name


@dataclass(kw_only=True)
class TerminalNodeInConditionError(InvalidConditionError):
    """
    Raised when a condition references a node that ends the statechart.

    Such a condition can never take effect, because the statechart is already over by
    the time the referenced node is true.
    """

    terminal_node: StatechartNode
    """
    The referenced node that ends the statechart when its observation state turns true.
    """

    def reason(self) -> str:
        return (
            f'References "{self.terminal_node.unique_name}", which ends the statechart when '
            "it turns true, so no transition can depend on it."
        )

    def suggest_correction(self) -> str:
        return "Reference the node that makes it true instead."


@dataclass(kw_only=True)
class MissingContextExtensionError(StatechartError):
    """
    Raised when a context extension is requested that was never added to the context.
    """

    expected_extension: type
    """
    The type of the requested extension.
    """

    def error_message(self) -> str:
        return f'Missing context extension "{self.expected_extension.__name__}".'

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class DuplicateContextExtensionError(StatechartError):
    """
    Raised when an extension is added to a context that already holds one of that type.
    """

    extension_type: type
    """
    The type of the extension that is already present.
    """

    def error_message(self) -> str:
        return f"Extension of type {self.extension_type.__name__} already exists. You cannot add it twice."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class AmbiguousContextExtensionError(StatechartError):
    """
    Raised when a context extension is requested by a type that several extensions of
    the context are instances of.
    """

    requested_type: type[ContextExtension]
    """
    The type of the requested extension.
    """

    matching_extensions: list[ContextExtension]
    """
    The extensions that are instances of :attr:`requested_type`.
    """

    def error_message(self) -> str:
        matching_types = ", ".join(
            type(extension).__name__ for extension in self.matching_extensions
        )
        return (
            f'Several context extensions are a "{self.requested_type.__name__}": '
            f"{matching_types}."
        )

    def suggest_correction(self) -> str:
        return "Request one of them by its own type, or add only one of them."


@dataclass(kw_only=True)
class NodesMissingContextExtensionsError(StatechartError):
    """
    Raised when a statechart compiles nodes that require context extensions its context
    does not hold.
    """

    nodes_by_missing_extension: dict[type[ContextExtension], list[StatechartNode]]
    """
    The nodes requiring each missing extension type.
    """

    def error_message(self) -> str:
        lines = [
            f'"{extension_type.__name__}", required by '
            + ", ".join(f'"{node.unique_name}"' for node in nodes)
            for extension_type, nodes in self.nodes_by_missing_extension.items()
        ]
        return "Missing context extensions: " + "; ".join(lines) + "."

    def suggest_correction(self) -> str:
        return (
            "Add the extensions to the context, or the executor extensions providing "
            "them to the executor, before compiling."
        )


@dataclass(kw_only=True)
class NonPositiveRealTimeFactorError(StatechartError):
    """
    Raised when a simulation is configured to run at a non positive speed.
    """

    real_time_factor: float
    """
    The rejected factor.
    """

    def error_message(self) -> str:
        return f"A real time factor of {self.real_time_factor} would never advance the simulation."

    def suggest_correction(self) -> str:
        return "Use a positive factor, or NoPacing to run as fast as possible."


@dataclass(kw_only=True)
class TickDurationUnknownError(StatechartError):
    """
    Raised when something needs to know how long a tick lasts, but the context does not
    say.
    """

    def error_message(self) -> str:
        return "The statechart context does not know how many seconds one tick lasts."

    def suggest_correction(self) -> str:
        return "Pass a tick_duration to the StatechartContext."


@dataclass(kw_only=True)
class ConflictingTickDurationError(StatechartError):
    """
    Raised when a context is told a tick lasts a different time than it already knows.
    """

    tick_duration: float
    """
    How many seconds one tick lasts according to the context.
    """

    requested_tick_duration: float
    """
    How many seconds one tick was requested to last.
    """

    def error_message(self) -> str:
        return (
            f"One tick already lasts {self.tick_duration} seconds, it cannot also last "
            f"{self.requested_tick_duration} seconds."
        )

    def suggest_correction(self) -> str:
        return "Configure everything that sets the tick duration with the same value."


@dataclass(kw_only=True)
class TickLimitReachedError(StatechartError):
    """
    Raised when a statechart has not ended after the most ticks it was given.
    """

    tick_limit: int
    """
    How many ticks the statechart was given to end.
    """

    def error_message(self) -> str:
        return f"The statechart did not end within {self.tick_limit} ticks."

    def suggest_correction(self) -> str:
        return (
            "Check that an EndStatechart node can start, or allow more ticks if the "
            "statechart needs them."
        )


@dataclass(kw_only=True)
class MissingExecutorExtensionError(StatechartError):
    """
    Raised when an executor extension is requested that the executor was not given.
    """

    expected_extension: type
    """
    The type of the requested extension.
    """

    def error_message(self) -> str:
        return f'Missing executor extension "{self.expected_extension.__name__}".'

    def suggest_correction(self) -> str:
        return "Pass an instance of it in the extensions of the StatechartExecutor."


@dataclass(kw_only=True)
class StatechartOfDifferentContextError(StatechartError):
    """
    Raised when an executor is handed a statechart that was built in a context other
    than its own.
    """

    def error_message(self) -> str:
        return "The statechart was built in a context other than the executor's."

    def suggest_correction(self) -> str:
        return "Create the statechart with the context of the executor that runs it."


@dataclass(kw_only=True)
class NoChildChooserForNodeError(StatechartError):
    """
    Raised when a node choosing its child finds no chooser of its kind of node in its
    context.
    """

    node: CompositeNodeChoosingItsChild
    """
    The node that asked for its child.
    """

    choosers: list[ChildChooser]
    """
    The choosers the context holds.
    """

    def error_message(self) -> str:
        node_types = [chooser.node_type.__name__ for chooser in self.choosers]
        return (
            f"{self.node} is no {' or '.join(node_types) or 'node any chooser chooses for'}"
            f", so no chooser of the context chooses its child."
        )

    def suggest_correction(self) -> str:
        return (
            f"add a chooser for {type(self.node).__name__} to the ChildChooserAccess of "
            f"the context."
        )


@dataclass(kw_only=True)
class SeveralChildChoosersForNodeError(StatechartError):
    """
    Raised when a node choosing its child finds more than one chooser for the most
    specific kind of node it is of.
    """

    node: CompositeNodeChoosingItsChild
    """
    The node that asked for its child.
    """

    choosers: list[ChildChooser]
    """
    The equally specific choosers for the node.
    """

    def error_message(self) -> str:
        return (
            f"{len(self.choosers)} choosers are equally specific for {self.node}: "
            f"{', '.join(type(chooser).__name__ for chooser in self.choosers)}."
        )

    def suggest_correction(self) -> str:
        return (
            f"keep one chooser for {type(self.node).__name__} in the ChildChooserAccess "
            f"of the context."
        )


@dataclass(kw_only=True)
class StatechartAlreadyCompiledError(StatechartError):
    """
    Raised when a compiled part of a statechart is changed: a node is removed, or a node
    is added as the child of a composite node that is compiled already.
    """

    def error_message(self) -> str:
        return "That part of the statechart is compiled, so it can no longer change."

    def suggest_correction(self) -> str:
        return (
            "Add new nodes at the top level or inside a composite node that joins with "
            "them; batch several additions in Statechart.modify()."
        )


@dataclass(kw_only=True)
class PrerequisiteNotExpandedError(NodeInitializationError):
    """
    Raised when a composite node joins a statechart before a composite node it reads
    while expanding.
    """

    prerequisite: StatechartNode
    """
    The composite node that has not joined the statechart yet.
    """

    def error_message(self) -> str:
        return (
            f"{self.node.name} reads {self.prerequisite.name} while it expands, but "
            f"{self.prerequisite.name} has not joined the statechart yet."
        )

    def suggest_correction(self) -> str:
        return (
            f"Add {self.prerequisite.name} to the statechart before {self.node.name}."
        )


@dataclass(kw_only=True)
class NodeIsNotAChildError(NodeInitializationError):
    """
    Raised when a composite node is asked about a node that is not its child.
    """

    child: StatechartNode
    """
    The node that is not a child of the composite node.
    """

    def error_message(self) -> str:
        return f"{self.child.name} is not a child of {self.node.name}."

    def suggest_correction(self) -> str:
        return f"Refer to one of the children of {self.node.name}."


@dataclass(kw_only=True)
class NodeAlreadyAChildError(NodeInitializationError):
    """
    Raised when a composite node is handed a node that is its child already.
    """

    child: StatechartNode
    """
    The node that is a child of the composite node already.
    """

    def error_message(self) -> str:
        return f"{self.child.name} is a child of {self.node.name} already."

    def suggest_correction(self) -> str:
        return "Hand the composite node a node that is not its child yet."


@dataclass(kw_only=True)
class NoControlStructureNodeAboveError(NodeInitializationError):
    """
    Raised when the closest control structure node above a node is asked for, but there
    is none, which leaves nothing that could hold a neighbour of it.
    """

    def error_message(self) -> str:
        return f"No control structure node is above {self.node.name}."

    def suggest_correction(self) -> str:
        return (
            f"Put {self.node.name} below a control structure node, or add the new node as "
            f"the last child of one."
        )


@dataclass(kw_only=True)
class NotHeldByControlStructureNodeError(NodeInitializationError):
    """
    Raised when a node is to be replaced whose parent is not a control structure node,
    which leaves nothing that could run another node in its place.
    """

    parent: StatechartNode
    """
    The parent of the node.
    """

    def error_message(self) -> str:
        return (
            f"{self.parent.name} holds {self.node.name}, and is no control structure node "
            f"that could run another node in its place."
        )

    def suggest_correction(self) -> str:
        return (
            f"Replace the node above {self.node.name} that a control structure node or the "
            f"top level holds."
        )


@dataclass(kw_only=True)
class ChildrenOwnedByAnotherFrameworkError(StatechartError):
    """
    Raised when a framework changes the children of a composite node another framework
    ticks, which alone may change them.
    """

    node_name: str
    """
    The name of the composite node.
    """

    ticking_framework: Framework
    """
    The framework that ticks the node.
    """

    framework: Framework
    """
    The framework that tried to change them.
    """

    def error_message(self) -> str:
        return (
            f"The framework '{self.framework}' changed the children of the node "
            f"'{self.node_name}', which '{self.ticking_framework}' ticks."
        )

    def suggest_correction(self) -> str:
        return (
            f"Change the children in '{self.ticking_framework}', or let the framework "
            f"that changes them tick the node."
        )


@dataclass(kw_only=True)
class TerminalNodeTickedByAFrameworkError(StatechartError):
    """
    Raised when a node that ends or cancels the statechart names a framework that ticks
    it, since every framework has to end its statechart through it.
    """

    node_name: str
    """
    The name of the terminal node.
    """

    ticking_framework: Framework
    """
    The framework the node names.
    """

    def error_message(self) -> str:
        return (
            f"The terminal node '{self.node_name}' names the framework "
            f"'{self.ticking_framework}' as the one ticking it."
        )

    def suggest_correction(self) -> str:
        return (
            "Leave the ticking framework of terminal nodes at None, so that every "
            "framework builds and ticks them."
        )


@dataclass(kw_only=True)
class NodeWithoutTickingFrameworkError(StatechartError):
    """
    Raised when a copy ticked by a framework asks whether it ticks a node that names no
    framework, which every node of such a copy names once its executor compiled it.
    """

    node_name: str
    """
    The name of the node naming no framework.
    """

    framework: Framework
    """
    The framework of the copy that asked.
    """

    def error_message(self) -> str:
        return (
            f"The node '{self.node_name}' names no framework ticking it, so "
            f"'{self.framework}' cannot tell whether it ticks the node."
        )

    def suggest_correction(self) -> str:
        return (
            "Compile the statechart with an executor, which names the framework of every "
            "node its class or parent does not name, or give the node's class one. A "
            "node whose class does not inherit the framework of its parent names its "
            "framework where it is added."
        )


@dataclass(kw_only=True)
class RemovedNodeStillReferencedError(StatechartError):
    """
    Raised when a node is removed from a statechart while a node that stays still refers
    to it.
    """

    removed_node: StatechartNode
    """
    The node that was about to be removed.
    """

    referencing_node: StatechartNode
    """
    The node that stays and still refers to :attr:`removed_node`.
    """

    def error_message(self) -> str:
        return (
            f"{self.removed_node.name} cannot be removed, because "
            f"{self.referencing_node.name} still refers to it."
        )

    def suggest_correction(self) -> str:
        return (
            f"Rewire {self.referencing_node.name} so it no longer refers to "
            f"{self.removed_node.name} before removing it."
        )


@dataclass(kw_only=True)
class StatechartBrokenByFailedModificationError(StatechartError):
    """
    Raised when a statechart is used after a
    :meth:`~cramph.statechart.Statechart.modify` block of it raised once it had changed
    the structure, which left the statechart half changed.
    """

    modification_error: BaseException
    """
    The error the block raised.
    """

    def error_message(self) -> str:
        return (
            f"A modify() block of this statechart raised "
            f"{type(self.modification_error).__name__}, see the error this one was "
            f"raised from. The statechart stays half changed, as that block left it, "
            f"and cannot be used any more."
        )

    def suggest_correction(self) -> str:
        return (
            "Fix what made the block raise, which shows that the statechart was built "
            "wrongly, and build the statechart anew instead of catching the error."
        )


@dataclass(kw_only=True)
class NodeStateVariableNotSerializableError(JSONSerializationError):
    """
    Raised when a node state variable is serialized to JSON, which has no way to refer
    to the node the variable belongs to.
    """

    variable: NodeStateVariable
    """
    The variable that was serialized.
    """

    def error_message(self) -> str:
        return (
            f"Cannot serialize {self.variable}, since JSON cannot refer to the node it "
            f"belongs to."
        )

    def suggest_correction(self) -> str:
        return ""


# %% a statechart that ran but did not reach its goal


@dataclass(kw_only=True)
class ExecutionFailure(DataclassException):
    """
    Raised when a statechart was run but did not reach its goal, as opposed to an error
    in how it was built.

    Whoever runs a statechart can recover from it, for example by trying something else.
    """

    def error_message(self) -> str:
        return "The statechart did not reach its goal."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class RepetitionsExhausted(ExecutionFailure):
    """
    Raised when a repeating node ran out of attempts.
    """

    repeated_node: StatechartNode
    """
    The node that never succeeded.
    """

    maximum_repetitions: int
    """
    How many attempts were allowed.
    """

    def error_message(self) -> str:
        return (
            f"{self.repeated_node} was attempted {self.maximum_repetitions} "
            f"times without succeeding."
        )

    def suggest_correction(self) -> str:
        return (
            "Allow more repetitions, or check whether the children can succeed at all "
            "from the state each attempt starts in."
        )


@dataclass(kw_only=True)
class CancelledByNode(ExecutionFailure, ABC):
    """
    Raised when a :class:`~cramph.node.CancelStatechart` given no exception of its own
    ends the statechart because of the node it watches.
    """

    node: StatechartNode
    """
    The node whose outcome cancelled the statechart.
    """

    def suggest_correction(self) -> str:
        return "Give the cancelling node an exception that says why it cancels."


@dataclass(kw_only=True)
class CancelledByNodeReachingItsGoal(CancelledByNode):
    """
    Raised when the watched node observed True or succeeded.
    """

    def error_message(self) -> str:
        return f"Cancelled because {self.node.unique_name} reached its goal."


@dataclass(kw_only=True)
class CancelledByNodeFailing(CancelledByNode):
    """
    Raised when the watched node failed.
    """

    def error_message(self) -> str:
        return f"Cancelled because {self.node.unique_name} failed."


@dataclass(kw_only=True)
class PlanCancelled(ExecutionFailure):
    """
    Raised when a monitor cancelled the part of a plan it was watching.
    """

    monitor: StatechartNode
    """
    The monitor that cancelled the plan.
    """

    def error_message(self) -> str:
        return f"{self.monitor} cancelled the plan."

    def suggest_correction(self) -> str:
        return (
            "The world is no longer in the state the rest of the plan assumed, so plan "
            "again from the state the robot is in now."
        )


# %% keeping copies of a statechart in step


@dataclass(kw_only=True)
class NoStatechartSynchronizedError(DataclassException):
    """
    Raised when a synchronizer is asked for its stream before it keeps a statechart in
    step.
    """

    def error_message(self) -> str:
        return "The synchronizer keeps no statechart in step, so it has no stream yet."

    def suggest_correction(self) -> str:
        return (
            "Add the synchronizer to the extensions of the executor that compiles the "
            "statechart, or hand it a copy that is not executed with "
            "start_synchronizing."
        )


# %% running one statechart in the processes of several frameworks


@dataclass(kw_only=True)
class StatechartRunError(DataclassException, ABC):
    """
    Base class for errors of running one statechart together with the peers of other
    frameworks.
    """

    statechart_id: UUID
    """
    The statechart run together.
    """


@dataclass(kw_only=True)
class MissingPeersError(StatechartRunError):
    """
    Raised when no peer of some framework a statechart needs took part in running it.
    """

    frameworks: list[Framework]
    """
    The frameworks no peer answered for.
    """

    timeout: timedelta
    """
    How long the answers were waited for.
    """

    def error_message(self) -> str:
        names = ", ".join(framework.value for framework in self.frameworks)
        return (
            f"No peer of {names} took part in statechart {self.statechart_id} within "
            f"{self.timeout.total_seconds()} s."
        )

    def suggest_correction(self) -> str:
        return (
            "Start a process of each of these frameworks in the ROS namespace of this "
            "process, and check that it is not busy with another statechart."
        )


@dataclass(kw_only=True)
class SeveralPeersOfOneFrameworkError(StatechartRunError):
    """
    Raised when more than one peer of a framework took part in running a statechart,
    which would tick the nodes of that framework twice.
    """

    framework: Framework
    """
    The framework several peers answered for.
    """

    peers: list[Sender]
    """
    The peers that answered for :attr:`framework`.
    """

    def error_message(self) -> str:
        names = ", ".join(
            f"'{peer.node_name}' (process {peer.process_id})" for peer in self.peers
        )
        return (
            f"The peers {names} all took part in statechart {self.statechart_id} for "
            f"{self.framework.value}."
        )

    def suggest_correction(self) -> str:
        return (
            "Run one process of each framework per ROS namespace, or move the processes "
            "of different robots into namespaces of their own."
        )


@dataclass(kw_only=True)
class PeerFailedError(StatechartRunError):
    """
    Stands in for the error a peer's run failed with when that error could not be
    rebuilt here, so that the initiator still learns what went wrong.
    """

    peer: Sender
    """
    The peer whose run failed.
    """

    error_class_name: str
    """
    The fully qualified name of the class of the error the run failed with.
    """

    message: str
    """
    The message of the error the run failed with.
    """

    def error_message(self) -> str:
        return (
            f"The run of statechart {self.statechart_id} by '{self.peer.node_name}' "
            f"failed with '{self.error_class_name}': {self.message}"
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class PeerLeftStatechartError(StatechartRunError):
    """
    Raised when peers that announced that they run a statechart stopped announcing it
    before they ended their run, so the nodes they tick never change again.
    """

    peers: list[Sender]
    """
    The peers that left.
    """

    def error_message(self) -> str:
        names = ", ".join(
            f"'{peer.node_name}' (process {peer.process_id})" for peer in self.peers
        )
        return f"The peers {names} stopped running statechart {self.statechart_id}."

    def suggest_correction(self) -> str:
        return (
            "Check whether the processes of these peers died or are too busy to announce "
            "themselves, then run the statechart again."
        )


@dataclass(kw_only=True)
class StatechartRunCancelledError(StatechartRunError):
    """
    Raised in a peer whose run of a statechart its initiator cancelled.
    """

    initiator: Sender
    """
    The peer that cancelled the run.
    """

    def error_message(self) -> str:
        return (
            f"'{self.initiator.node_name}' cancelled the run of statechart "
            f"{self.statechart_id}."
        )

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class MissingRunInitiatorError(DataclassException):
    """
    Raised when an executor that runs its statecharts with peers is asked to run one but
    holds no initiator to offer it.
    """

    def error_message(self) -> str:
        return "The executor has no initiator to run its statechart with its peers."

    def suggest_correction(self) -> str:
        return "Give the executor an initiator connected to the peers."


@dataclass(kw_only=True)
class StatechartRunNotStartedError(StatechartRunError):
    """
    Raised when a peer that took part in running a statechart was neither told to start
    it nor that it was cancelled.
    """

    timeout: timedelta
    """
    How long the peer waited.
    """

    def error_message(self) -> str:
        return (
            f"Statechart {self.statechart_id} was neither started nor cancelled within "
            f"{self.timeout.total_seconds()} s."
        )

    def suggest_correction(self) -> str:
        return "Check whether the process that offered the statechart still runs."


@dataclass(kw_only=True)
class ParticipantBusyError(StatechartRunError):
    """
    Raised when a peer is offered a statechart while it runs another one.
    """

    framework: Framework
    """
    The framework of the busy peer.
    """

    def error_message(self) -> str:
        return (
            f"The peer of {self.framework.value} runs another statechart, so it cannot "
            f"take part in statechart {self.statechart_id}."
        )

    def suggest_correction(self) -> str:
        return "Wait until the other statechart ended, then offer this one again."


@dataclass(kw_only=True)
class StatechartRunEndsMissingError(StatechartRunError):
    """
    Raised when peers that took part in running a statechart did not report how their
    run ended.
    """

    peers: list[Sender]
    """
    The peers that reported nothing.
    """

    timeout: timedelta
    """
    How long the reports were waited for.
    """

    def error_message(self) -> str:
        names = ", ".join(f"'{peer.node_name}'" for peer in self.peers)
        return (
            f"The peers {names} did not report the end of statechart "
            f"{self.statechart_id} within {self.timeout.total_seconds()} s."
        )

    def suggest_correction(self) -> str:
        return "Check whether the processes of these peers still run."


@dataclass(kw_only=True)
class RequiredChangesNotReceivedError(StatechartRunError):
    """
    Raised when a peer does not receive, in time, the changes of the other peers it has
    to hold before it goes on, such as those of the world.
    """

    positions: list[StreamPosition]
    """
    The positions of the changes waited for.
    """

    timeout: timedelta
    """
    How long they were waited for.
    """

    def error_message(self) -> str:
        return (
            f"The changes at {self.positions} that statechart {self.statechart_id} "
            f"requires did not arrive within {self.timeout.total_seconds()} s."
        )

    def suggest_correction(self) -> str:
        return (
            "Check that the processes publishing these changes still run and share "
            "this process's ROS domain."
        )


@dataclass(kw_only=True)
class StatechartRunChannelFailedError(DataclassException):
    """
    Raised in a process that no longer receives the messages of its peers, because
    handling one of them failed.
    """

    def error_message(self) -> str:
        return (
            "This process no longer receives the messages about running statecharts, "
            "because handling one of them failed."
        )

    def suggest_correction(self) -> str:
        return (
            "Look for the traceback of the thread that received the message, check that "
            "every peer runs the same version, then restart this process."
        )


# %% visualization


@dataclass(kw_only=True)
class RvizUnavailableError(DataclassException):
    """
    Raised when the world is to be shown in RViz without ROS installed.
    """

    def error_message(self) -> str:
        return "RViz cannot show the world, because ROS is not installed."

    def suggest_correction(self) -> str:
        return (
            "Source a ROS installation, or show the world with another visualization."
        )
