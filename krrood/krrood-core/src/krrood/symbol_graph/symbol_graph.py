"""
The symbol graph: every live instance of a :class:`Symbol` subclass and the relations
between them.
"""

from __future__ import annotations

import gc
import os
import sys
import weakref
from collections import defaultdict
from contextlib import AbstractContextManager
from dataclasses import InitVar, dataclass, field
from enum import StrEnum, auto

from rustworkx import PyDiGraph
from typing_extensions import (
    TYPE_CHECKING,
    Any,
    Callable,
    ClassVar,
    Iterable,
    Iterator,
    TypeVar,
)

if TYPE_CHECKING:
    from krrood.entity_query_language.explanation.explanation import (
        InferenceExplanation,
    )

from krrood.class_diagrams.class_diagram import ClassDiagram
from krrood.class_diagrams.wrapped_field import WrappedField
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.patterns.dataclass_field_descriptor import DataclassFieldDescriptorOwner
from typing_extensions import Generic
from krrood.singleton import SingletonMeta
from krrood.utils import recursive_subclasses
from krrood.class_diagrams.utils import T
from krrood.patterns.dataclass_association_with_delegation import (
    DataclassAssociationWithDelegation,
)


class GraphType(StrEnum):
    """
    Graph type for symbol graphs.
    """

    CLASS = "class"
    """
    Refers to the class diagram graph.
    """
    INSTANCE = "instance"
    """
    Refers to the instances graph in the SymbolGraph.
    """


@dataclass(kw_only=True, eq=False)
class Symbol(DataclassFieldDescriptorOwner):
    """Base class for things that can be cached in the symbol graph."""

    _cache_instances_: ClassVar[bool] = True
    """
    Whether instances of this class should be cached or not in the symbol graph.
    """
    _inference_explanation_: InferenceExplanation | None = field(
        default=None, init=False, repr=False, compare=False
    )
    """If this symbol was inferred, this field can contain an explanation of how it
     was inferred.
    """
    _persist_instance_: bool = field(default=True, repr=False, compare=False)
    """
    Whether the symbol graph holds this instance, where its class caches instances.
    ``False`` builds an object that exists only where it is used, such as in a state.
    """

    def __new__(cls, *args, **kwargs):
        """
        Updates the cache with the given instance of a symbolic type, unless it is built
        with ``_persist_instance_=False``.
        """
        instance = super().__new__(cls)
        if cls._cache_instances_ and kwargs.get("_persist_instance_", True):
            SymbolGraph().add_node(wrapped_instance=WrappedInstance(instance=instance))
        return instance

    def __getnewargs_ex__(self) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """
        :return: The arguments a copy or an unpickled instance is created with, which
            keep it out of the symbol graph where this instance is kept out of it.
        """
        return (), {"_persist_instance_": self._persist_instance_}


TSymbol = TypeVar("TSymbol", bound=Symbol)


@dataclass(kw_only=True)
class PredicateClassRelation(Generic[TSymbol], SubClassSafeGeneric):
    """
    Edge data representing a predicate-based relation between two wrapped instances.

    The relation carries a flag indicating whether it was inferred or added directly.
    """

    source: WrappedInstance[TSymbol]
    """
    The source of the predicate
    """
    target: WrappedInstance
    """
    The target of the predicate
    """
    wrapped_field: WrappedField
    """
    The dataclass field in the source class that represents this relation with the target.
    """
    inferred: bool = False
    """
    Whether it was inferred or not.
    """

    def __post_init__(self):
        self.source = SymbolGraph().ensure_wrapped_instance(instance=self.source)
        self.target = SymbolGraph().ensure_wrapped_instance(instance=self.target)

    def add_to_graph(self) -> bool:
        """
        Add the relation to the graph.

        :return: True if the relation was newly added, False if it already existed.
        """
        return SymbolGraph().add_relation(relation=self)

    def __str__(self):
        """Return the predicate type name for labeling the edge."""
        return self.__class__.__name__

    @property
    def color(self) -> str:
        return "red" if self.inferred else "black"

    def __hash__(self):
        return hash(
            (self.__class__, self.source.index, self.wrapped_field, self.target.index)
        )

    def __eq__(self, other):
        return hash(self) == hash(other)


@dataclass(kw_only=True)
class WrappedInstance(Generic[TSymbol], SubClassSafeGeneric):
    """
    A node wrapper around a concrete Symbol instance used in the instance graph.
    """

    instance: InitVar[TSymbol]
    """
    The instance to wrap. Only passed as initialization variable.
    """

    instance_reference: weakref.ReferenceType[TSymbol] = field(init=False, default=None)
    """
    A weak reference to the symbol instance this wraps.
    """

    index: int | None = field(init=False, default=None)
    """
    Index in the instance graph of the symbol graph that manages this object.
    """

    symbol_graph: SymbolGraph | None = field(
        init=False, hash=False, default=None, repr=False
    )
    """
    The symbol graph that manages this object.
    """

    inferred: bool = False
    """
    Rather is instance was inferred or constructed.
    """

    instance_type: type[Symbol] = field(init=False, default=None)
    """
    The type of the instance.
    This is needed to clean it up from the cache after the instance reference died.
    """

    def __post_init__(self, instance: TSymbol):
        self.instance_reference = weakref.ref(instance)
        self.instance_type = type(instance)

    @property
    def instance(self) -> TSymbol | None:
        """
        :return: The symbol that is referenced to. Can return None if this symbol is garbage collected already.
        """
        return self.instance_reference()

    @property
    def name(self):
        """Return a unique display name composed of class name and node index."""
        return self.instance.__class__.__name__ + str(self.index)

    @property
    def color(self) -> str:
        return "red" if self.inferred else "black"

    def __eq__(self, other):
        return (
            self.instance == other.instance
            if self.instance is not None and other.instance is not None
            else False
        )

    def __hash__(self):
        return id(self.instance)


@dataclass(kw_only=True)
class SymbolGraph(metaclass=SingletonMeta):
    """
    A singleton combination of a class and instance diagram.
    This class tracks the life cycles `Symbol` instance created in the python process.
    Furthermore, relations between instances are also tracked.

    Relations are represented as edges where each edge has a relation object attached to it. The relation object
    contains also the Predicate object that represents the relation.

    The construction of this object will do nothing if a singleton instance of this already exists.
    Make sure to call `clear()` before constructing this object if you want a new one.
    """

    _class_diagram: ClassDiagram = field(default=None)
    """
    The class diagram of all registered classes.
    """

    _instance_graph: PyDiGraph[WrappedInstance, PredicateClassRelation] = field(
        default_factory=PyDiGraph, init=False
    )
    """
    A directed graph that stores all instances of included classes and how they relate to each other.
    """

    _instance_index: dict[int, WrappedInstance] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    Dictionary that maps the ids of objects to wrapped instances.
    Used for faster access when only the WrappedInstance.instance is available.
    """

    _class_to_wrapped_instances: defaultdict[type, dict[int, WrappedInstance]] = field(
        init=False, default_factory=lambda: defaultdict(dict)
    )
    """
    The wrapped instances of each type, by their node index, in the order they were added.

    This enables quick behavior similar to selecting everything from an entire table in SQL.
    """

    _relation_index: dict[WrappedField, set[tuple[int, int]]] = field(
        default_factory=dict, init=False, repr=False
    )

    packages: list[str] = field(default_factory=list, kw_only=True)
    """
    List of packages to include in the symbol graph.
    """

    def __post_init__(self):
        if self._class_diagram is None:
            self._class_diagram = self._build_class_diagram()

    def _collect_classes(self) -> list[type]:
        """
        :return: The classes that belong in the class diagram, honouring the configured
            package filter: the ``Symbol`` subclasses, the association classes, and the
            classes they extend with their subclasses.
        """
        association_classes = recursive_subclasses(DataclassAssociationWithDelegation)
        extended_classes = [
            association_class.get_type_of_generic_parameter(parameter=T)
            for association_class in association_classes
            if association_class.binds_generic_parameter(parameter=T)
        ]
        candidates = dict.fromkeys(
            [
                *recursive_subclasses(Symbol),
                *association_classes,
                *extended_classes,
                *(
                    subclass
                    for extended_class in extended_classes
                    if isinstance(extended_class, type)
                    for subclass in recursive_subclasses(extended_class)
                ),
            ]
        )
        return [
            cls
            for cls in candidates
            if isinstance(cls, type)
            and (cls.__module__ in sys.modules)
            and (
                (not self.packages)
                or any(
                    cls.__module__.startswith(pkg_name) for pkg_name in self.packages
                )
            )
            and not (
                getattr(sys.modules[cls.__module__], "__file__", "").endswith(".pyi")
            )
        ]

    def _build_class_diagram(self) -> ClassDiagram:
        """Build a class diagram from the classes :meth:`_collect_classes` collects."""
        from krrood.ontomatic.property_descriptor.attribute_introspector import (
            DescriptorAwareIntrospector,
        )

        classes = self._collect_classes()
        return ClassDiagram(classes=classes, introspector=DescriptorAwareIntrospector())

    @property
    def class_diagram(self) -> ClassDiagram:
        return self._class_diagram

    def add_node(self, *, wrapped_instance: WrappedInstance):
        """
        Add a wrapped instance to the cache.

        :param wrapped_instance: The instance to add.
        """
        wrapped_instance.index = self._instance_graph.add_node(wrapped_instance)
        wrapped_instance.symbol_graph = self
        self._instance_index[id(wrapped_instance.instance)] = wrapped_instance
        self._class_to_wrapped_instances[wrapped_instance.instance_type][
            wrapped_instance.index
        ] = wrapped_instance

    def remove_node(self, *, wrapped_instance: WrappedInstance) -> None:
        """
        Remove a wrapped instance from the cache.

        :param wrapped_instance: The instance to remove.
        """
        self._instance_index.pop(id(wrapped_instance.instance), None)
        del self._class_to_wrapped_instances[wrapped_instance.instance_type][
            wrapped_instance.index
        ]
        self._instance_graph.remove_node(wrapped_instance.index)

    def remove_dead_instances(self):
        for node in self._instance_graph.nodes():
            if node.instance is None:
                self.remove_node(wrapped_instance=node)

    def get_instances_of_type(self, *, type_: type) -> Iterable:
        """
        Get all wrapped instances of the given type and all its subclasses.

        :param type_: The symbol type to look for
        :return: All wrapped instances that refer to an instance of the given type.
        """
        yield from (
            instance.instance
            for cls in [type_] + recursive_subclasses(type_)
            for instance in list(self._class_to_wrapped_instances[cls].values())
        )

    def get_wrapped_instance(self, *, instance: Any) -> WrappedInstance | None:
        if isinstance(instance, WrappedInstance):
            return instance
        return self._instance_index.get(id(instance), None)

    def ensure_wrapped_instance(self, *, instance: Any) -> WrappedInstance:
        """
        Ensures that the given instance is wrapped into a `WrappedInstance`. If the
        instance is not already wrapped, creates a new `WrappedInstance` object and
        adds it as a node. Returns the wrapped instance.

        :param instance: The object to be checked and wrapped if necessary.:
        :return: WrappedInstance: The wrapped object.
        """
        wrapped_instance = self.get_wrapped_instance(instance=instance)
        if wrapped_instance is None:
            wrapped_instance = WrappedInstance(instance=instance)
            self.add_node(wrapped_instance=wrapped_instance)
        return wrapped_instance

    @classmethod
    def clear(cls) -> None:
        if cls in cls._instances:
            cls._instances[cls]._class_diagram.clear()
        cls.clear_instance()

    # Adapters to align with ORM alternative mapping expectations
    def add_instance(self, *, wrapped_instance: WrappedInstance) -> None:
        """Add a wrapped instance to the graph.

        This is an adapter that delegates to add_node to keep API compatibility with
        SymbolGraphMapping.create_from_dao.
        """
        self.add_node(wrapped_instance=wrapped_instance)

    def add_relation(self, *, relation: PredicateClassRelation) -> bool:
        """Add a relation edge to the instance graph."""
        if self.relation_exists(relation=relation):
            return False
        self._instance_graph.add_edge(
            relation.source.index, relation.target.index, relation
        )
        if relation.wrapped_field not in self._relation_index:
            self._relation_index[relation.wrapped_field] = set()
        self._relation_index[relation.wrapped_field].add(
            (relation.source.index, relation.target.index)
        )
        return True

    def relation_exists(self, *, relation: PredicateClassRelation) -> bool:
        return (
            relation.source.index,
            relation.target.index,
        ) in self._relation_index.get(relation.wrapped_field, set())

    def relations(self) -> Iterable[PredicateClassRelation]:
        yield from self._instance_graph.edges()

    @property
    def wrapped_instances(self) -> list[WrappedInstance]:
        return self._instance_graph.nodes()

    @property
    def instances(self) -> list[WrappedInstance]:
        """
        :return: All wrapped instances tracked by this graph.
        """
        return self.wrapped_instances

    @property
    def predicate_relations(self) -> list[PredicateClassRelation]:
        """
        :return: All relations between the instances tracked by this graph.
        """
        return list(self.relations())

    def get_incoming_relations_with_type(
        self,
        *,
        wrapped_instance: WrappedInstance,
        relation_type: type[PredicateClassRelation[TSymbol]],
    ) -> Iterator[PredicateClassRelation[TSymbol]]:
        """
        Get all relations with the given type that are incoming to the given wrapped instance.

        :param wrapped_instance: The wrapped instance to get the relations from.
        :param relation_type: The type of the relation to filter for.
        """
        yield from self.get_incoming_relations_with_condition(
            wrapped_instance=wrapped_instance,
            edge_condition=lambda edge: isinstance(edge, relation_type),
        )

    def get_incoming_relations_with_condition(
        self,
        *,
        wrapped_instance: WrappedInstance,
        edge_condition: Callable[[PredicateClassRelation], bool],
    ) -> Iterator[PredicateClassRelation]:
        """
        Get all relations with the given condition that are incoming to the given wrapped instance.

        :param wrapped_instance: The wrapped instance to get the relations from.
        :param edge_condition: The condition to filter for.
        """
        yield from filter(
            edge_condition,
            self.get_incoming_relations(wrapped_instance=wrapped_instance),
        )

    def get_incoming_relations(
        self,
        *,
        wrapped_instance: WrappedInstance,
    ) -> Iterator[PredicateClassRelation]:
        """
        Get all relations incoming to the given wrapped instance.

        :param wrapped_instance: The wrapped instance to get the relations from.
        """
        wrapped_instance = self.get_wrapped_instance(instance=wrapped_instance)
        if not wrapped_instance:
            return
        if wrapped_instance.index is None:
            return
        yield from (
            edge for _, _, edge in self._instance_graph.in_edges(wrapped_instance.index)
        )

    def get_outgoing_relations_with_type(
        self,
        *,
        wrapped_instance: WrappedInstance,
        relation_type: type[PredicateClassRelation],
    ) -> Iterable[PredicateClassRelation]:
        """
        Get all relations with the given type that are outgoing from the given wrapped instance.

        :param wrapped_instance: The wrapped instance to get the relations from.
        :param relation_type: The type of the relation to filter for.
        """
        yield from self.get_outgoing_relations_with_condition(
            wrapped_instance=wrapped_instance,
            edge_condition=lambda edge: isinstance(edge, relation_type),
        )

    def get_outgoing_relations_with_condition(
        self,
        *,
        wrapped_instance: WrappedInstance,
        edge_condition: Callable[[PredicateClassRelation], bool],
    ) -> Iterable[PredicateClassRelation]:
        """
        Get all relations with the given condition that are outgoing from the given wrapped instance.

        :param wrapped_instance: The wrapped instance to get the relations from.
        :param edge_condition: The condition to filter for.
        """
        yield from filter(
            edge_condition,
            self.get_outgoing_relations(wrapped_instance=wrapped_instance),
        )

    def get_outgoing_relations(
        self,
        *,
        wrapped_instance: WrappedInstance,
    ) -> Iterable[PredicateClassRelation]:
        """
        Get all relations outgoing from the given wrapped instance.

        :param wrapped_instance: The wrapped instance to get the relations from.
        """
        wrapped_instance = self.get_wrapped_instance(instance=wrapped_instance)
        if not wrapped_instance:
            return
        yield from (
            edge
            for _, _, edge in self._instance_graph.out_edges(wrapped_instance.index)
        )

    def to_dot(
        self,
        *,
        filepath: str,
        format_="svg",
        graph_type: GraphType = GraphType.INSTANCE,
        without_inherited_associations: bool = True,
    ) -> None:
        """
        Generate a dot file from the instance graph, requires graphviz and pydot libraries.

        :param filepath: The path to the dot file.
        :param format_: The format of the dot file (svg, png, ...).
        :param graph_type: The type of the graph to generate (instance, class).
        :param without_inherited_associations: Whether to include inherited associations in the graph.
        """
        if graph_type == GraphType.CLASS:
            if without_inherited_associations:
                graph = self.class_diagram.to_subdiagram_without_inherited_associations(
                    include_field_name=True
                )._dependency_graph
            else:
                graph = self.class_diagram._dependency_graph
        else:
            graph = self._instance_graph
        ClassDiagram.graph_to_dot(filepath=filepath, graph=graph, format_=format_)


# %% pausing the garbage collector


@dataclass(kw_only=True)
class GarbageCollectionPause(AbstractContextManager):
    """
    Keeps Python's cyclic garbage collector from running inside a ``with`` block.
    """

    collector_was_running: bool = False
    """
    Whether the collector ran when the block was entered, so it runs again after it.
    """

    def __enter__(self) -> GarbageCollectionPause:
        """
        Pauses the collector, unlike :meth:`contextlib.AbstractContextManager.__enter__`.
        """
        self.collector_was_running = gc.isenabled()
        gc.disable()
        return self

    def __exit__(self, *exception_information: Any) -> None:
        if self.collector_was_running:
            gc.enable()
