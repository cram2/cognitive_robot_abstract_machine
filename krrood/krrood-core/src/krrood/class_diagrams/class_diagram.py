"""
The diagram of a set of classes: the classes, their fields, and the inheritance and
association relations between them.
"""

from __future__ import annotations

import ast
import dataclasses
import logging
import inspect
import os
import sys
import types
from abc import ABC
from copy import copy
from dataclasses import dataclass, is_dataclass
from dataclasses import field
from functools import cached_property
from itertools import chain, pairwise
from typing import _GenericAlias
from typing_extensions import get_args, get_origin, get_original_bases, Any

import rustworkx as rx

from krrood.class_diagrams.utils import (
    get_type_hints_of_object,
    loaded_package_modules,
    resolve_type,
)
from krrood.patterns.caching import clear_memoization_cache, memoize
from krrood.utils import (
    module_and_class_name,
    own_dataclass_fields,
    T,
)

from typing_extensions import Callable, Iterable, TYPE_CHECKING, TypeVar, Iterator


from krrood.class_diagrams.attribute_introspector import (
    AttributeIntrospector,
    DataclassOnlyIntrospector,
)
from krrood.class_diagrams.method_classifier import factory_method_names
from krrood.class_diagrams.progress_report import (
    is_progress_wanted,
    report_progress,
)
from krrood.class_diagrams.wrapped_field import WrappedField
from krrood.patterns.field_metadata import FieldMetadata
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from typing_extensions import Generic

from krrood.class_diagrams.exceptions import (
    AssociationFieldClashesWithMember,
    AssociationFieldNarrowedByRedeclaration,
    AssociationFieldNeverRead,
    AssociationFieldNotSubstitutable,
    ClassIsUnMappedInClassDiagram,
    CouldNotResolveType,
    FieldIsUnMappedInClassDiagram,
    SeveralAssociationsDeclareField,
)
from krrood.class_diagrams.field_declaration import FieldDeclaration
from krrood.patterns.classproperty import classproperty
from krrood.patterns.dataclass_association_with_delegation import (
    AssociationFamilyHandler,
    DataclassAssociationWithDelegation,
)

if TYPE_CHECKING:
    from krrood.patterns.role import Role


logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class ClassRelation(ABC):
    """
    Abstract base class representing a relationship between two classes in a UML class
    diagram.
    """

    source: WrappedClass
    """
    The source class in the relation.
    """

    target: WrappedClass
    """
    The target class in the relation.
    """

    index: int | None = field(init=False, default=None)
    """
    The index of the relation in the dependency graph.

    This is used to uniquely identify the relation.
    """

    inferred: bool = field(default=False, init=False)
    """
    Whether this relation was inferred (e.g. associations from role takers) or
    explicitly defined.
    """

    def __str__(self):
        """
        Return the relation name for display purposes.
        """
        return f"{self.__class__.__name__}"

    @property
    def color(self) -> str:
        """
        Default edge color used when visualizing the relation.
        """
        if self.inferred:
            return "red"
        return "black"


@dataclass(kw_only=True)
class Inheritance(ClassRelation):
    """
    Represents an inheritance (generalization) relationship in UML.

    This is an "is-a" relationship where the source class inherits from the target
    class. In UML notation, this is represented by a solid line with a hollow triangle
    pointing to the parent class.
    """

    def __str__(self):
        return f"isSuperClassOf"


@dataclass(kw_only=True, eq=False)
class Association(ClassRelation):
    """
    Represents a general association relationship between two classes.

    This is the most general form of relationship, indicating that instances of one
    class are connected to instances of another class. In UML notation, this is shown as
    a solid line.
    """

    wrapped_field: WrappedField
    """
    The field in the source class that creates this association with the target class.
    """

    def get_original_source_instance_given_this_relation_source_instance(
        self, *, source_instance: Any
    ):
        """
        Given a source instance, returns the original source instance that has the
        wrapped field of this association.
        """
        if not isinstance(source_instance, self.source.clazz):
            raise ValueError(
                f"The source instance is not of type {self.source.clazz}, got {source_instance}."
            )
        return source_instance

    @cached_property
    def many_to_many(self) -> bool:
        """
        Whether the association is one-to-many (True) or many-to-one (False).
        """
        return (
            self.wrapped_field.is_many_to_many_relationship
            and not self.wrapped_field.is_type_type
        )

    def get_key(self, *, include_field_name: bool = False) -> tuple:
        """
        A tuple representing the key of the association.
        """
        if include_field_name:
            return (self.__class__, self.target.clazz, self.wrapped_field.field.name)
        return (self.__class__, self.target.clazz)

    def __str__(self):
        return f"has-{self.wrapped_field.public_name}"

    def __hash__(self):
        return hash((self.__class__, self.source.index, self.target.index))

    def __eq__(self, other):
        return hash(self) == hash(other)


@dataclass(kw_only=True, eq=False)
class HasAssociatedObject(Association, AssociationFamilyHandler):
    """
    An association between an association class, which adds fields to the objects of
    another class without changing them, and that class, through the field that holds
    the object.
    """

    @classproperty
    def handled_association_family(cls) -> type[DataclassAssociationWithDelegation]:
        return DataclassAssociationWithDelegation

    @property
    def has_one_per_associated_object(self) -> bool:
        """
        Whether an object has exactly one association of the source class, rather than
        any number of them.
        """
        return self.source.clazz.has_one_per_associated_object

    def __str__(self) -> str:
        """
        :return: The label of the relation, naming the field that holds the object.
        """
        return f"associated-object({self.wrapped_field.public_name})"


@dataclass(kw_only=True, eq=False)
class HasRoleTaker(HasAssociatedObject):
    """
    This is an association between a role and a role taker where the role class contains
    a role taker field.
    """

    @classproperty
    def handled_association_family(cls) -> type[DataclassAssociationWithDelegation]:
        """
        Unlike :meth:`HasAssociatedObject.handled_association_family`, only roles.
        """
        # Imported lazily: Role lives in patterns, and importing it at module level would close an
        # import cycle through symbol_graph -> class_diagram.
        from krrood.patterns.role import Role

        return Role

    def __str__(self) -> str:
        """
        :return: The label of the relation, naming the field that holds the role taker.
        """
        return f"role-taker({self.wrapped_field.public_name})"


@dataclass(kw_only=True, eq=False)
class AssociationThroughRoleTaker(Association):
    """
    This is an association between a role and a role taker where the role taker class
    contains an association.

    This applies transitively to the role taker's role takers and so on. The path is a
    list of fields that are traversed to get to the target class.
    """

    wrapped_field: WrappedField = field(init=False)
    """
    The last field in the path that is the association to the target class.
    """

    association_path: list[Association]
    """
    The path of associations that are traversed to get to the target class.
    """

    field_path: list[WrappedField] = field(init=False)
    """
    The path of fields that are traversed to get to the target class.
    """

    inferred: bool = field(init=False, default=True)
    """
    Redefined inferred to be always true, and never initialized through the init method.
    """

    def __post_init__(self):
        flat_association_path = []
        for assoc in self.association_path:
            if isinstance(assoc, AssociationThroughRoleTaker):
                flat_association_path.extend(assoc.association_path)
            else:
                flat_association_path.append(assoc)
        self.association_path = flat_association_path
        self.field_path = [assoc.wrapped_field for assoc in self.association_path]
        self.wrapped_field = self.field_path[-1]

    @memoize
    def get_original_source_instance_given_this_relation_source_instance(
        self, *, source_instance: Any
    ):
        """
        Resolve the instance that actually owns the target, following the role-taker
        path.

        Walks every field in the path except the last (the association to the target),
        so the returned instance is the role taker on which the target association is
        declared.

        :param source_instance: The role instance this association starts from.
        :return: The instance along the role-taker path that owns the target
            association.
        """
        source_instance = (
            super().get_original_source_instance_given_this_relation_source_instance(
                source_instance=source_instance
            )
        )
        for wrapped_field in self.field_path[:-1]:
            source_instance = getattr(source_instance, wrapped_field.public_name)
        return source_instance

    def __hash__(self):
        return hash(
            (
                self.__class__,
                self.source.index,
                tuple(self.association_path),
                self.target.index,
            )
        )

    def __eq__(self, other):
        return hash(self) == hash(other)


class ParseError(TypeError):
    """
    Error that will be raised when the parser encounters something that can/should not
    be parsed.

    For instance, Union types
    """


@dataclass(kw_only=True)
class WrappedClass(Generic[T], SubClassSafeGeneric):
    """
    A node wrapper around a Python class used in the class diagram graph.
    """

    index: int | None = field(init=False, default=None)
    """
    The class unique index in the graph.
    """

    clazz: type[T]
    """
    The class to be wrapped.
    """

    _class_diagram: ClassDiagram | None = field(
        init=False, hash=False, default=None, repr=False
    )
    """
    The class diagram where this class is part of.
    """

    _wrapped_field_name_map_: dict[str, WrappedField] = field(
        init=False, hash=False, default_factory=dict, repr=False
    )
    """
    A mapping from field name to its WrappedField instance.
    """

    def fields_with_metadata(
        self, *, metadata_type: type[FieldMetadata]
    ) -> list[WrappedField]:
        """
        :return: the fields of this class carrying metadata of *metadata_type*, in
            declaration order.
        """
        return [
            wrapped_field
            for wrapped_field in self.fields
            if metadata_type.of_wrapped_field(wrapped_field=wrapped_field) is not None
        ]

    def _get_introspector(self) -> AttributeIntrospector:
        """
        :return: The introspector to use for finding the fields to wrap in a WrappedField.
        """
        if self._class_diagram is None:
            introspector = DataclassOnlyIntrospector()
        else:
            introspector = self._class_diagram.introspector
        return introspector

    @cached_property
    def class_to_introspect(self) -> type:
        """
        :return: The class where the introspector should be called on.
        """
        return self.clazz

    @cached_property
    def type_hints(self) -> dict[str, Any]:
        """
        The resolved type hints of every field of the wrapped class, resolved together
        on first use.
        """
        return get_type_hints_of_object(
            self.class_to_introspect,
            namespace=tuple(self._build_initial_namespace().items()),
            wrapped_class=self,
        )

    def _build_initial_namespace(self) -> dict:
        """
        Build the fallback namespace for resolving the class's annotations.

        It holds the class diagram's classes whose names the declaring modules do not
        bind, such as names imported only for type checking, so that a module's own
        binding wins over a same-named class from another module.
        """
        if self._class_diagram is None:
            return {}
        names_bound_by_declaring_modules = self._names_bound_by_declaring_modules_()
        namespace = {}
        for cls in self._class_diagram.wrapped_classes:
            # Only add to namespace if it's a real type.
            # Specialized generics (which have _GenericAlias as clazz) are skipped
            # to avoid shadowing the origin classes.
            if (
                isinstance(cls.clazz, type)
                and cls.name not in names_bound_by_declaring_modules
            ):
                namespace[cls.name] = cls.clazz
        return namespace

    def _names_bound_by_declaring_modules_(self) -> set[str]:
        """
        :return: The global names of the modules of the introspected class and its base
            classes, whose annotations the type resolution evaluates.
        """
        names = set()
        for base in self.class_to_introspect.__mro__:
            module = sys.modules.get(base.__module__)
            if module is not None:
                names.update(vars(module))
        return names

    @cached_property
    def roles(self) -> tuple[WrappedClass, ...]:
        """
        A tuple of roles that this class plays, represented by the HasRoleTaker
        instances.

        There are HasRoleTaker edges connecting the roles to this class.
        """
        return tuple(
            [
                self._class_diagram.role_association_subgraph[n]
                for n, _, _ in self._class_diagram.role_association_subgraph.in_edges(
                    self.index
                )
            ]
        )

    @cached_property
    def own_member_names(self) -> frozenset[str]:
        """
        The names of the fields, methods and other attributes the wrapped class declares
        itself rather than inherits.
        """
        return frozenset(vars(self.clazz)) | {
            wrapped_field.name for wrapped_field in self.own_fields
        }

    @cached_property
    def own_fields(self) -> list[WrappedField]:
        return [
            wrapped_field
            for wrapped_field in self.fields
            if wrapped_field.field in own_dataclass_fields(self.clazz)
        ]

    @cached_property
    def fields(self) -> list[WrappedField]:
        """
        Return wrapped fields discovered by the diagram’s attribute introspector.

        Public names from the introspector are used to index `_wrapped_field_name_map_`.
        """
        wrapped_fields: list[WrappedField] = []
        introspector = self._get_introspector()
        try:
            discovered = introspector.discover(owner_cls=self.class_to_introspect)
            for item in discovered:
                wf = WrappedField(
                    clazz=self,
                    field=item.field,
                    public_name=item.public_name,
                    property_descriptor=item.property_descriptor,
                )
                # Map under the public attribute name
                self._wrapped_field_name_map_[item.public_name] = wf
            return list(self._wrapped_field_name_map_.values())
        except TypeError as e:
            logging.error(f"Error parsing class {self.clazz}: {e}")
            raise ParseError(e) from e

    @property
    def name(self) -> str:
        """
        :return: The name of the class that is wrapped.
        """
        return self.clazz.__name__

    def get_field(self, *, name: str) -> WrappedField:
        """
        :param name: The public name of one of the class's fields.
        :return: That field.
        :raises FieldIsUnMappedInClassDiagram: If the class has no field of that name.
        """
        for wrapped_field in self.fields:
            if wrapped_field.name == name:
                return wrapped_field
        raise FieldIsUnMappedInClassDiagram(class_=self.clazz, field_name=name)

    @cached_property
    def factory_methods(self) -> tuple[str, ...]:
        """
        :return: The names of the factory classmethods of the wrapped class (see
            :func:`krrood.class_diagrams.method_classifier.is_factory_method`).
        """
        return factory_method_names(self.clazz)

    def __hash__(self):
        return hash((self.index, self.clazz))

    @property
    def name_with_entire_path(self) -> str:
        return module_and_class_name(self.clazz)

    # %% names that aliases of other modules refer to

    @staticmethod
    def names_in_postponed_annotations(*, clazz: type) -> set[str]:
        """
        :param clazz: The class whose own annotations are read, not those of its bases.
        :return: The names that the postponed annotations of the class use, such as
            ``shapes`` and ``Polygon`` for an annotation ``list[shapes.Polygon]``.
        """
        return {
            node.id
            for annotation in vars(clazz).get("__annotations__", {}).values()
            if isinstance(annotation, str)
            for node in ast.walk(ast.parse(annotation, mode="eval"))
            if isinstance(node, ast.Name)
        }

    @cached_property
    def modules_named_in_annotations(self) -> tuple[types.ModuleType, ...]:
        """
        :return: The modules that the postponed annotations of the wrapped class and of
            its bases name, such as the module ``shapes`` for an annotation
            ``shapes.Polygon``.
        """
        modules = {}
        for base in self.clazz.__mro__:
            owner_module = inspect.getmodule(base)
            if owner_module is None:
                continue
            for name in self.names_in_postponed_annotations(clazz=base):
                named = vars(owner_module).get(name)
                if isinstance(named, types.ModuleType):
                    modules[named.__name__] = named
        return tuple(modules.values())

    def resolve_name_in_annotated_modules(self, *, name: str) -> Any | None:
        """
        Resolve a name that an alias of another module refers to, but that the module of
        the wrapped class never binds: an annotation ``shapes.Tree`` reaches a recursive
        alias ``Tree = Union[Polygon, list["Tree"]]`` whose name only ``shapes`` binds.

        :param name: The name to resolve.
        :return: The one object of that name in a loaded module among
            :attr:`modules_named_in_annotations` and their submodules, or None if there is
            none or more than one.
        """
        candidates = {
            id(vars(module)[name]): vars(module)[name]
            for named_module in self.modules_named_in_annotations
            for module in loaded_package_modules(package=named_module)
            if name in vars(module)
        }
        if len(candidates) != 1:
            return None
        return next(iter(candidates.values()))


@dataclass(kw_only=True, unsafe_hash=True)
class WrappedSpecializedGeneric(WrappedClass):
    """
    Specialization of WrappedClass for completely parameterized generic types, e.g.
    Generic[float].
    """

    @property
    def name_with_entire_path(self) -> str:
        return str(self.clazz)

    @cached_property
    def class_to_introspect(self):
        return make_specialized_dataclass(self.clazz)

    @property
    def name(self):
        return self.class_to_introspect.__name__


@dataclass(kw_only=True)
class ClassDiagram:
    """
    A graph of classes and their relations discovered via attribute introspection.
    """

    classes: list[type]
    """
    A list of classes to be represented in the diagram.
    """

    introspector: AttributeIntrospector = field(
        default_factory=DataclassOnlyIntrospector, init=True, repr=False
    )
    """
    The attribute introspector used to discover class attributes.
    """

    _dependency_graph: rx.PyDiGraph[WrappedClass, ClassRelation] = field(
        default_factory=rx.PyDiGraph, init=False
    )
    """
    A directed graph representing class relationships.
    """

    _cls_wrapped_cls_map: dict[type, WrappedClass] = field(
        default_factory=dict, init=False, repr=False
    )
    """
    A mapping of class types to their corresponding wrapped class instances.
    """

    def __post_init__(self):
        """
        Initialize the diagram with the provided classes and build relations.
        """
        self._rebuild_diagram(classes=self.classes)

    def _rebuild_diagram(self, *, classes: Iterable[type]) -> None:
        self.classes = list(classes)
        self._cls_wrapped_cls_map = {}
        self._dependency_graph = rx.PyDiGraph()
        generics = []
        for clazz in self.classes:
            if is_dataclass(get_origin(clazz)):
                generics.append(clazz)
                clazz = get_origin(clazz)
            # pass the bare class so add_node() dedupes it against classes/generics
            self.add_node(clazz=clazz)
        self._create_nodes_for_specialized_generic_type_hints(
            additional_classes=generics
        )
        self._create_all_relations()

    def get_roles_of_class(self, *, cls: type) -> tuple[WrappedClass[Role], ...]:
        """
        Get all roles that are subclasses of the given class.

        :param cls: The class for which to retrieve roles.
        :return: A tuple of role classes that are roles for the given class (the role
            taker).
        """
        return self.get_incoming_neighbors_with_relation_type(
            cls=cls, relation_type=HasRoleTaker
        )

    @cached_property
    def role_takers(self) -> tuple[type, ...]:
        """
        :return: all classes that are role takers.
        """
        from krrood.patterns.role import Role

        all_takers = []
        for wrapped_class in self.wrapped_classes:
            if isinstance(wrapped_class.clazz, type) and issubclass(
                wrapped_class.clazz, Role
            ):
                taker_type = wrapped_class.clazz.get_role_taker_type()
                origin = get_origin(taker_type)
                if origin:
                    taker_type = origin
                if taker_type not in all_takers:
                    all_takers.append(taker_type)
        return tuple(all_takers)

    def get_outgoing_associations_with_condition(
        self,
        *,
        clazz: type | WrappedClass,
        condition: Callable[[Association], bool],
    ) -> Iterator[Association]:
        """
        Get all outgoing associations that match the condition.

        :param clazz: The source class or wrapped class for which outgoing edges are to
            be retrieved.
        :param condition: The condition to filter relations by.
        """
        for relation in self.get_outgoing_relations(clazz=clazz):
            if isinstance(relation, Association) and condition(relation):
                yield relation

    def get_incoming_associations_with_condition(
        self,
        *,
        clazz: type | WrappedClass,
        condition: Callable[[Association], bool],
    ) -> Iterator[Association]:
        """
        Get all incoming associations that match the condition.

        :param clazz: The target (class or wrapped class) for which incoming
            associations are to be retrieved.
        :param condition: The condition to filter relations by.
        """
        for relation in self.get_incoming_relations(clazz=clazz):
            if isinstance(relation, Association) and condition(relation):
                yield relation

    def get_outgoing_relations(
        self,
        *,
        clazz: type | WrappedClass,
    ) -> Iterable[ClassRelation]:
        """
        Get all outgoing edge relations of the given class.

        :param clazz: The source class or wrapped class for which outgoing edges are to
            be retrieved.
        """
        wrapped_cls = self.get_wrapped_class(clazz=clazz)
        yield from self.get_out_edges(cls=wrapped_cls)

    def get_incoming_relations(
        self,
        *,
        clazz: type | WrappedClass,
    ) -> Iterable[ClassRelation]:
        """
        Get all incoming edge relations of the given class.

        :param clazz: The target class or wrapped class for which incoming edges are to
            be retrieved.
        """
        wrapped_cls = self.get_wrapped_class(clazz=clazz)
        yield from self.get_in_edges(cls=wrapped_cls)

    @memoize
    def get_common_role_taker_associations(
        self, *, cls1: type | WrappedClass, cls2: type | WrappedClass
    ) -> tuple[HasRoleTaker | None, HasRoleTaker | None]:
        """
        Return pair of role-taker associations if both classes point to the same target.

        The method checks whether both classes have a HasRoleTaker association to the
        same target class and returns the matching associations, otherwise ``(None,
        None)``.
        """
        cls1 = self.get_wrapped_class(clazz=cls1)
        cls2 = self.get_wrapped_class(clazz=cls2)
        assoc1 = self.get_role_taker_associations_of_cls(cls=cls1)
        if not assoc1:
            return None, None
        target_1 = assoc1.target
        for _, _, assoc2 in self._dependency_graph.in_edges(target_1.index):
            if not isinstance(assoc2, HasRoleTaker):
                continue
            if assoc2.source.clazz != cls2.clazz:
                continue
            if assoc2.wrapped_field.is_role_taker:
                return assoc1, assoc2
        return None, None

    @memoize
    def get_role_taker_associations_of_cls(
        self, *, cls: type | WrappedClass
    ) -> HasRoleTaker | None:
        """
        Return the role-taker association of a class if present.

        A role taker is a field that is a one-to-one relationship and is not optional.
        """
        cls = self.get_wrapped_class(clazz=cls)
        for assoc in self.get_out_edges(cls=cls):
            if isinstance(assoc, HasRoleTaker) and assoc.wrapped_field.is_role_taker:
                return assoc
        return None

    @memoize
    def get_neighbors_with_relation_type(
        self,
        *,
        cls: type | WrappedClass,
        relation_type: type[ClassRelation],
    ) -> tuple[WrappedClass, ...]:
        """
        Return all neighbors of a class whose connecting edge matches the relation type.

        :param cls: The class or wrapped class for which neighbors are to be found.
        :param relation_type: The type of the relation to filter edges by.
        :return: A tuple containing the neighbors of the class, filtered by the
            specified relation type.
        """
        wrapped_cls = self.get_wrapped_class(clazz=cls)
        edge_filter_func = lambda edge: isinstance(edge, relation_type)
        filtered_neighbors = [
            self._dependency_graph.get_node_data(n)
            for n, e in self._dependency_graph.adj(wrapped_cls.index).items()
            if edge_filter_func(e)
        ]
        return tuple(filtered_neighbors)

    @memoize
    def get_outgoing_neighbors_with_relation_type(
        self,
        *,
        cls: type | WrappedClass,
        relation_type: type[ClassRelation],
    ) -> tuple[WrappedClass, ...]:
        """
        Caches and retrieves the outgoing neighbors of a given class with a specific
        relation type using the dependency graph.

        :param cls: The class or wrapped class for which outgoing neighbors are to be found.
            relation_type: The type of the relation to filter edges by.
        :return: A tuple containing the outgoing neighbors of the class, filtered by the specified relation type.
        :raises: Any exceptions raised internally by `find_successors_by_edge` or during class wrapping.
        """
        wrapped_cls = self.get_wrapped_class(clazz=cls)
        edge_filter_func = lambda edge: isinstance(edge, relation_type)
        find_successors_by_edge = self._dependency_graph.find_successors_by_edge
        return tuple(find_successors_by_edge(wrapped_cls.index, edge_filter_func))

    @memoize
    def get_incoming_neighbors_with_relation_type(
        self,
        *,
        cls: type | WrappedClass,
        relation_type: type[ClassRelation],
    ) -> tuple[WrappedClass, ...]:
        wrapped_cls = self.get_wrapped_class(clazz=cls)
        edge_filter_func = lambda edge: isinstance(edge, relation_type)
        find_predecessors_by_edge = self._dependency_graph.find_predecessors_by_edge
        return tuple(find_predecessors_by_edge(wrapped_cls.index, edge_filter_func))

    @memoize
    def get_out_edges(self, *, cls: type | WrappedClass) -> tuple[ClassRelation, ...]:
        """
        Caches and retrieves the outgoing edges (relations) for the provided class in a
        dependency graph.

        :param cls: The class or wrapped class for which outgoing edges are to be
            retrieved.
        :return: A tuple of outgoing edges (relations) associated with the provided
            class.
        """
        wrapped_cls = self.get_wrapped_class(clazz=cls)
        out_edges = [
            edge for _, _, edge in self._dependency_graph.out_edges(wrapped_cls.index)
        ]
        return tuple(out_edges)

    def get_in_edges(self, *, cls: type | WrappedClass) -> tuple[ClassRelation, ...]:
        """
        Caches and retrieves the incoming edges (relations) for the provided class in a
        dependency graph.

        :param cls: The class or wrapped class for which incoming edges are to be
            retrieved.
        :return: A tuple of incoming edges (relations) associated with the provided
            class.
        """
        wrapped_cls = self.get_wrapped_class(clazz=cls)
        out_edges = [
            edge for _, _, edge in self._dependency_graph.in_edges(wrapped_cls.index)
        ]
        return tuple(out_edges)

    @property
    def parent_map(self):
        """
        Build parent map from inheritance edges: child_idx -> set(parent_idx)
        """
        parent_map: dict[int, set[int]] = {}
        edges = self._dependency_graph.weighted_edge_list()
        for parent_index, child_index, relation in edges:
            if isinstance(relation, Inheritance):
                parent_map.setdefault(child_index, set()).add(parent_index)
        return parent_map

    def all_ancestors(self, *, node_index: int) -> set[int]:
        """
        :param node_index: The index of a class in the dependency graph.
        :return: The indices of every class it inherits from, directly or indirectly.
        """
        parent_map = self.parent_map
        parents = parent_map.get(node_index, set())
        if not parents:
            return set()
        stack = list(parents)
        seen: set[int] = set(parents)
        while stack:
            current = stack.pop()
            for parent in parent_map.get(current, set()):
                if parent not in seen:
                    seen.add(parent)
                    stack.append(parent)
        return seen

    def get_association_keys_by_source(
        self, *, include_field_name: bool = False
    ) -> dict[int, set[tuple]]:
        """
        Fetches association keys grouped by their source from the internal dependency
        graph.

        This method traverses the edges of the dependency graph, identifies
        associations, and groups their keys by their source nodes. Optionally includes
        the field name of associations in the resulting keys.

        :include_field_name: Optional; If True, includes the field name in the
        association keys. Defaults to False.

        :return: A dictionary where the keys are source node identifiers (int), and the
            values are sets of tuples representing association keys.
        """
        association_keys_by_source = {}
        edges = self._dependency_graph.weighted_edge_list()
        for source_index, _, relation in edges:
            if isinstance(relation, Association):
                association_keys_by_source.setdefault(source_index, set()).add(
                    relation.get_key(include_field_name=include_field_name)
                )
        return association_keys_by_source

    @memoize
    def to_subdiagram_without_inherited_associations(
        self,
        *,
        include_field_name: bool = False,
    ) -> ClassDiagram:
        """
        Return a new class diagram where association edges that are present on any
        ancestor of the source class are removed from descendants.

        Inheritance edges are preserved.
        """
        result = copy(self)
        result._dependency_graph = self._dependency_graph.copy()
        dependency_graph = result._dependency_graph

        association_keys_by_source = result.get_association_keys_by_source(
            include_field_name=include_field_name
        )

        # Mark redundant descendant association edges for removal
        edges_to_remove: list[int] = []
        edges = dependency_graph.edge_index_map().items()
        for edge_index, (source_index, _, relation) in edges:
            if not isinstance(relation, Association):
                continue

            key = relation.get_key(include_field_name=include_field_name)
            # Collect all keys defined by any ancestor of the source
            inherited_keys: set[tuple] = set()
            for ancestor_index in result.all_ancestors(node_index=source_index):
                inherited_keys |= association_keys_by_source.get(ancestor_index, set())

            if key in inherited_keys:
                edges_to_remove.append(edge_index)

        for edge_index in edges_to_remove:
            dependency_graph.remove_edge_from_index(edge_index)

        return result

    @property
    def wrapped_classes(self):
        """
        Return all wrapped classes present in the diagram.
        """
        return self._dependency_graph.nodes()

    @property
    def associations(self) -> list[Association]:
        """
        Return all association relations present in the diagram.
        """
        return [
            edge
            for edge in self._dependency_graph.edges()
            if isinstance(edge, Association)
        ]

    @property
    def inheritance_relations(self) -> list[Inheritance]:
        """
        Return all inheritance relations present in the diagram.
        """
        return [
            edge
            for edge in self._dependency_graph.edges()
            if isinstance(edge, Inheritance)
        ]

    # %% fields of association classes read off the objects they extend

    def association_class_declaring(
        self, *, clazz: type, field_name: str
    ) -> type | None:
        """
        :param clazz: A class.
        :param field_name: The name of a field.
        :return: The association class whose field is read off an object of the class
            under that name; ``None`` if the class declares it itself, none declares it
            or the diagram does not hold the class.
        :raises DomainModellingSkillIssue: If the fields the association classes of the
            class declare conflict, see :meth:`refuse_conflicting_association_fields`.
        """
        if clazz not in self._cls_wrapped_cls_map:
            return None
        wrapped_class = self.get_wrapped_class(clazz=clazz)
        self.refuse_conflicting_association_fields(wrapped_class=wrapped_class)
        declarations = self.field_declarations_along(
            wrapped_class=wrapped_class, field_name=field_name
        )
        if not declarations or not declarations[0].is_declared_by_association:
            return None
        return declarations[0].association.source.clazz

    @memoize
    def refuse_conflicting_association_fields(
        self, *, wrapped_class: WrappedClass
    ) -> None:
        """
        Refuse the fields that the association classes of a class or of its ancestors
        declare in conflict with each other or with the members of those classes.

        :param wrapped_class: A class of the diagram.
        :raises SeveralAssociationsDeclareField: See :meth:`field_declarations_along`.
        :raises AssociationFieldNeverRead: See :meth:`field_declarations_along`.
        :raises AssociationFieldClashesWithMember: See :meth:`field_declarations_along`.
        :raises AssociationFieldNotSubstitutable: If a declaration of a field nearer to
            the class is not substitutable for the next one farther from it, and either
            of them is a field of an association class.
        :raises AssociationFieldNarrowedByRedeclaration: If both are fields of
            association classes of different types that no type parameter of a common
            class accounts for.
        """
        field_names = dict.fromkeys(
            field_name
            for ancestor in self.ancestors_nearest_first(wrapped_class=wrapped_class)
            for association in self.associations_extending(wrapped_class=ancestor)
            for field_name in self.association_field_names(association=association)
        )
        for field_name in field_names:
            declarations = self.field_declarations_along(
                wrapped_class=wrapped_class, field_name=field_name
            )
            for nearer, farther in pairwise(declarations):
                if not (
                    nearer.is_declared_by_association
                    or farther.is_declared_by_association
                ):
                    continue
                if not nearer.is_substitutable_for(other=farther):
                    raise AssociationFieldNotSubstitutable(
                        associated_class=wrapped_class.clazz,
                        nearer=nearer,
                        farther=farther,
                    )
                if (
                    nearer.is_declared_by_association
                    and farther.is_declared_by_association
                    and nearer.field_type != farther.field_type
                    and not self.share_a_type_parameter_declaring(
                        first=nearer, second=farther
                    )
                ):
                    raise AssociationFieldNarrowedByRedeclaration(
                        associated_class=wrapped_class.clazz,
                        nearer=nearer,
                        farther=farther,
                    )

    def share_a_type_parameter_declaring(
        self, *, first: FieldDeclaration, second: FieldDeclaration
    ) -> bool:
        """
        :param first: A declaration of a field.
        :param second: Another declaration of the same field.
        :return: Whether both declaring classes inherit the field from one class that
            types it by a type parameter, which each of them may bind differently.
        """
        return bool(
            self.classes_typing_field_by_type_parameter(
                wrapped_class=first.wrapped_field.clazz,
                field_name=first.wrapped_field.name,
            )
            & self.classes_typing_field_by_type_parameter(
                wrapped_class=second.wrapped_field.clazz,
                field_name=second.wrapped_field.name,
            )
        )

    @memoize
    def classes_typing_field_by_type_parameter(
        self, *, wrapped_class: WrappedClass, field_name: str
    ) -> frozenset[WrappedClass]:
        """
        :param wrapped_class: A class of the diagram.
        :param field_name: The name of one of its fields.
        :return: The class and those of its ancestors whose field of that name is typed
            by a type parameter.
        """
        return frozenset(
            ancestor
            for ancestor in self.ancestors_nearest_first(wrapped_class=wrapped_class)
            if any(
                wrapped_field.name == field_name
                and isinstance(wrapped_field.resolved_type, TypeVar)
                for wrapped_field in ancestor.fields
            )
        )

    @memoize
    def field_declarations_along(
        self, *, wrapped_class: WrappedClass, field_name: str
    ) -> tuple[FieldDeclaration, ...]:
        """
        :param wrapped_class: A class of the diagram.
        :param field_name: The name of a field.
        :return: For every class among the class and its ancestors that declares the
            field, nearest first, its own declaration or that of the most general of its
            association classes that declare it, up to the nearest class that declares
            the name as a member that is no field, such as a method.
        :raises SeveralAssociationsDeclareField: See
            :meth:`association_declaring_field`.
        :raises AssociationFieldNeverRead: See :meth:`association_declaring_field`.
        :raises AssociationFieldClashesWithMember: See
            :meth:`refuse_associations_hidden_by_member`.
        """
        declarations = []
        ancestors = self.ancestors_nearest_first(wrapped_class=wrapped_class)
        for position, ancestor in enumerate(ancestors):
            association = self.association_declaring_field(
                wrapped_class=ancestor, field_name=field_name
            )
            own_field = next(
                (
                    wrapped_field
                    for wrapped_field in ancestor.own_fields
                    if wrapped_field.name == field_name
                ),
                None,
            )
            if own_field is None and field_name in ancestor.own_member_names:
                self.refuse_associations_hidden_by_member(
                    wrapped_class=wrapped_class,
                    field_name=field_name,
                    member_class=ancestor,
                    nearer_declarations=declarations,
                    farther_ancestors=ancestors[position + 1 :],
                )
                break
            if own_field is not None:
                declarations.append(
                    FieldDeclaration(wrapped_field=own_field, association=None)
                )
            elif association is not None:
                declarations.append(
                    FieldDeclaration(
                        wrapped_field=association.source.get_field(name=field_name),
                        association=association,
                    )
                )
        return tuple(declarations)

    def association_declaring_field(
        self, *, wrapped_class: WrappedClass, field_name: str
    ) -> HasAssociatedObject | None:
        """
        :param wrapped_class: A class of the diagram.
        :param field_name: The name of a field.
        :return: The relation from the most general association class bound to exactly
            that class that declares the field; ``None`` if none declares it.
        :raises SeveralAssociationsDeclareField: If several unrelated association
            classes of the class declare the field.
        :raises AssociationFieldNeverRead: If the class declares a member of that name
            as well.
        """
        declaring = [
            association
            for association in self.associations_extending(wrapped_class=wrapped_class)
            if field_name in self.association_field_names(association=association)
        ]
        most_general = [
            association
            for association in declaring
            if not any(
                other.source.index
                in self.all_ancestors(node_index=association.source.index)
                for other in declaring
            )
        ]
        if not most_general:
            return None
        if len(most_general) > 1:
            raise SeveralAssociationsDeclareField(
                associated_class=wrapped_class.clazz,
                field_name=field_name,
                association_classes=tuple(
                    association.source.clazz for association in most_general
                ),
            )
        if field_name in wrapped_class.own_member_names:
            raise AssociationFieldNeverRead(
                associated_class=wrapped_class.clazz,
                field_name=field_name,
                association_class=most_general[0].source.clazz,
            )
        return most_general[0]

    def refuse_associations_hidden_by_member(
        self,
        *,
        wrapped_class: WrappedClass,
        field_name: str,
        member_class: WrappedClass,
        nearer_declarations: list[FieldDeclaration],
        farther_ancestors: tuple[WrappedClass, ...],
    ) -> None:
        """
        Refuse an association field that a member of the same name, which is no field,
        hides from a class, or that hides that member.

        :param wrapped_class: The class the field is read off.
        :param field_name: The name of the field and the member.
        :param member_class: The nearest ancestor of the class that declares the member.
        :param nearer_declarations: The declarations of the field between the class and
            that ancestor.
        :param farther_ancestors: The ancestors farther from the class than that
            ancestor, nearest first.
        :raises AssociationFieldClashesWithMember: If one of the nearer declarations or
            an association class of a farther ancestor declares the field.
        """
        hidden_associations = chain(
            (
                declaration.association
                for declaration in nearer_declarations
                if declaration.is_declared_by_association
            ),
            (
                association
                for ancestor in farther_ancestors
                if (
                    association := self.association_declaring_field(
                        wrapped_class=ancestor, field_name=field_name
                    )
                )
                is not None
            ),
        )
        hidden_association = next(hidden_associations, None)
        if hidden_association is not None:
            raise AssociationFieldClashesWithMember(
                associated_class=wrapped_class.clazz,
                field_name=field_name,
                association_class=hidden_association.source.clazz,
                member_class=member_class.clazz,
            )

    @memoize
    def ancestors_nearest_first(
        self, *, wrapped_class: WrappedClass
    ) -> tuple[WrappedClass, ...]:
        """
        :param wrapped_class: A class of the diagram.
        :return: The class and every class it inherits from, ordered by how many
            inheritance relations separate them from it.
        """
        ordered = [wrapped_class.index]
        for index in ordered:
            ordered.extend(
                parent
                for parent in sorted(self.parent_map.get(index, set()))
                if parent not in ordered
            )
        return tuple(self._dependency_graph[index] for index in ordered)

    @memoize
    def associations_extending(
        self, *, wrapped_class: WrappedClass
    ) -> tuple[HasAssociatedObject, ...]:
        """
        :param wrapped_class: A class of the diagram.
        :return: The relations from the association classes bound to exactly that class.
        """
        return tuple(
            edge
            for edge in self.get_in_edges(cls=wrapped_class)
            if isinstance(edge, HasAssociatedObject)
        )

    @memoize
    def association_field_names(
        self, *, association: HasAssociatedObject
    ) -> frozenset[str]:
        """
        :param association: The relation from an association class.
        :return: The names of the fields the association class adds to the objects it
            extends: those it or its ancestors that are association classes declare,
            other than the field that holds the object.
        """
        association_classes = [
            ancestor
            for ancestor in self.ancestors_nearest_first(
                wrapped_class=association.source
            )
            if isinstance(ancestor.clazz, type)
            and issubclass(ancestor.clazz, DataclassAssociationWithDelegation)
        ]
        return frozenset(
            wrapped_field.name
            for ancestor in association_classes
            for wrapped_field in ancestor.own_fields
            if wrapped_field.name != association.wrapped_field.name
        )

    def ensure_wrapped_class(self, *, clazz: type) -> WrappedClass:
        """
        Ensures that the provided class type has a corresponding WrappedClass instance.
        If the class type is already a WrappedClass, it is returned as is. Otherwise, a
        new WrappedClass instance is created and added to the internal mapping.

        :param clazz: The class type to ensure has a WrappedClass instance.
        :return: The associated WrappedClass instance.
        """
        try:
            return self.get_wrapped_class(clazz=clazz)
        except ClassIsUnMappedInClassDiagram:
            return WrappedClass(clazz=clazz)

    def find_field(self, *, clazz: type | None, name: str) -> WrappedField | None:
        """
        :param clazz: A class.
        :param name: The public name of one of its fields.
        :return: That field, as this diagram's introspector finds it on *clazz*, which
            need not be mapped in the diagram; ``None`` if *clazz* is no dataclass or
            has no field of that name.
        """
        if clazz is None or not is_dataclass(clazz):
            return None
        wrapped_class = self._cls_wrapped_cls_map.get(clazz)
        if wrapped_class is None:
            wrapped_class = WrappedClass(clazz=clazz)
            wrapped_class._class_diagram = self
        try:
            _ = wrapped_class.fields
            return wrapped_class._wrapped_field_name_map_.get(name)
        except ParseError:
            dataclass_field = next(
                (field_ for field_ in dataclasses.fields(clazz) if field_.name == name),
                None,
            )
            if dataclass_field is None:
                return None
            return WrappedField(clazz=wrapped_class, field=dataclass_field)

    def get_wrapped_class(self, *, clazz: type) -> WrappedClass:
        """
        Gets the wrapped class corresponding to the provided class type.

        If the class type is already a WrappedClass, it will be returned as is.
        Otherwise, the method checks if the class type has an associated WrappedClass in
        the internal mapping and returns it if found.

        :param clazz : The class type to check or retrieve the associated WrappedClass.
        :return: The associated WrappedClass if it exists, None otherwise.
        """
        if isinstance(clazz, WrappedClass):
            return clazz
        try:
            return self._cls_wrapped_cls_map[clazz]
        except KeyError:
            raise ClassIsUnMappedInClassDiagram(class_=clazz)

    def add_node(self, *, clazz: type | WrappedClass):
        """
        Adds a new node to the dependency graph for the specified wrapped class.

        The method sets the position of the given wrapped class in the dependency graph,
        links it with the current class diagram, and updates the mapping of the
        underlying class to the wrapped class.

        :param clazz: The wrapped class object to be added to the dependency graph.
        """
        try:
            clazz = self.get_wrapped_class(clazz=clazz)
        except ClassIsUnMappedInClassDiagram:
            clazz = WrappedClass(clazz=clazz)
        if clazz.index is not None:
            return
        clazz.index = self._dependency_graph.add_node(clazz)
        clazz._class_diagram = self
        self._cls_wrapped_cls_map[clazz.clazz] = clazz

    def _create_all_relations(self):
        self._create_inheritance_relations()
        self._create_association_relations()
        self._create_association_relations_inferred_from_role_takers()

    def _create_inheritance_relations(self):
        """
        Creates inheritance relations between wrapped classes.

        Every wrapped class inherits each of its wrapped base classes. A class that
        names a parametrized generic among its bases inherits the parametrization where
        the diagram holds it, and the generic class otherwise.
        """
        for clazz in self.wrapped_classes:
            # Handle GenericAlias which doesn't have __bases__
            origin = get_origin(clazz.clazz)
            if origin is not None and not inspect.isclass(clazz.clazz):
                bases = origin.__bases__
            elif inspect.isclass(clazz.clazz):
                bases = [
                    self._resolve_wrapped_base(base=base)
                    for base in get_original_bases(clazz.clazz)
                ]
            else:
                continue

            for superclass in bases:
                try:
                    source = self.get_wrapped_class(clazz=superclass)
                except ClassIsUnMappedInClassDiagram:
                    continue
                if source:
                    relation = Inheritance(
                        source=source,
                        target=clazz,
                    )
                    self.add_relation(relation=relation)

    def _resolve_wrapped_base(self, *, base: Any) -> Any:
        """
        :param base: A base as a class statement names it, possibly a parametrized
            generic.
        :return: The parametrization if the diagram holds it, and the class it
            parametrizes otherwise.
        """
        origin = get_origin(base)
        if origin is None or base in self._cls_wrapped_cls_map:
            return base
        return origin

    def _create_association_relations(self):
        """
        Creates association relations between wrapped classes and their fields.

        This method analyzes the fields of wrapped classes and establishes relationships
        based on their target types. It determines the appropriate type of association
        (e.g., `Association` or `HasRoleTaker`) and adds the determined relations to the
        internal collection. Relations are only created when the target class is found
        among the wrapped classes.

        Resolving a class's field types is the long part of building a diagram, so a
        class finished here is what progress is reported against.

        :raises: This method does not explicitly raise any exceptions.
        """
        report_wanted = is_progress_wanted()
        total_classes = len(self.wrapped_classes)
        for clazz in self.wrapped_classes:
            # Handle GenericAlias in issubclass
            origin = get_origin(clazz.clazz)
            actual_cls = (
                origin
                if (origin is not None and not isinstance(clazz.clazz, type))
                else clazz.clazz
            )
            for wrapped_field in clazz.fields:
                # The inherited field that holds the associated object is annotated with an unbound
                # ``TypeVar``, so its target comes from the class's generic argument instead.
                if wrapped_field.associated_object_type is not None:
                    target_type = wrapped_field.associated_object_type
                    association_type = HasAssociatedObject.handler_of_association_class(
                        association_class=actual_cls
                    )
                else:
                    target_type = wrapped_field.type_endpoint
                    association_type = Association
                try:
                    if isinstance(target_type, TypeVar):
                        target_type = target_type.__bound__
                    if target_type is None:
                        continue
                    wrapped_target_class = self.get_wrapped_class(clazz=target_type)
                except ClassIsUnMappedInClassDiagram:
                    continue

                relation = association_type(
                    wrapped_field=wrapped_field,
                    source=clazz,
                    target=wrapped_target_class,
                )
                self.add_relation(relation=relation)
            if report_wanted:
                report_progress(clazz.name, total_classes)

    def _create_association_relations_inferred_from_role_takers(self):
        """
        Create association relations in the roles for associations inferred from role
        takers.
        """
        wrapped_classes = (
            self.wrapped_classes_of_role_associations_subgraph_in_topological_order
        )
        for role_taker_clazz in reversed(wrapped_classes):
            role_taker_associations = self.get_outgoing_associations_with_condition(
                clazz=role_taker_clazz,
                condition=lambda rel: not isinstance(rel, HasRoleTaker),
            )
            for association in role_taker_associations:
                self._infer_role_associations_for_role_taker_association(
                    role_taker_assoc=association
                )

    def _infer_role_associations_for_role_taker_association(
        self, *, role_taker_assoc: Association
    ):
        """
        Infer role associations through their role taker association.

        :param role_taker_assoc: Association of the role taker.
        """
        role_taker_clazz = role_taker_assoc.source
        for role_clazz in role_taker_clazz.roles:
            self._add_association_through_role_taker(
                role_clazz=role_clazz, role_taker_assoc=role_taker_assoc
            )

    def _add_association_through_role_taker(
        self, *, role_clazz: WrappedClass, role_taker_assoc: Association
    ):
        """
        Adds an association through a role taker to the class diagram.

        It connects the role class with the role taker association target class through
        an AssociationThroughRoleTaker relation.

        :param role_clazz: Wrapped class of the role.
        :param role_taker_assoc: Association of the role taker.
        """
        role_taker_clazz = role_taker_assoc.source
        association_path = []
        role_association_chain = list(
            self.role_chain_starting_from_node(node=role_clazz)
        )
        for role_association in role_association_chain:
            association_path.append(role_association)
            if role_association.target is role_taker_clazz:
                break
        association_path.append(role_taker_assoc)
        self.add_relation(
            relation=AssociationThroughRoleTaker(
                association_path=association_path,
                source=role_clazz,
                target=role_taker_assoc.target,
            )
        )

    @cached_property
    def wrapped_classes_of_role_associations_subgraph_in_topological_order(
        self,
    ) -> list[WrappedClass]:
        """
        :return: List of all classes in the association subgraph in topological order.
        """
        return [
            self._dependency_graph[index]
            for index in rx.topological_sort(self.role_association_subgraph)
        ]

    @cached_property
    def wrapped_classes_of_inheritance_subgraph_in_topological_order(
        self,
    ) -> list[WrappedClass]:
        """
        :return: List of all classes in the inheritance subgraph in topological order.
        """
        return [
            self.inheritance_subgraph[index]
            for index in rx.topological_sort(self.inheritance_subgraph)
        ]

    @cached_property
    def inheritance_subgraph_without_unreachable_nodes(self):
        """
        :return: The subgraph containing only inheritance relations and their incident nodes.
        """
        return self._dependency_graph.edge_subgraph(
            [(r.source.index, r.target.index) for r in self.inheritance_relations]
        )

    @cached_property
    def inheritance_subgraph(self):
        """
        :return: The subgraph containing only inheritance relations and their incident nodes.
        """
        inheritance_graph = self._dependency_graph.subgraph(
            self._dependency_graph.node_indices()
        )
        inheritance_graph.remove_edges_from(
            [
                (e.source.index, e.target.index)
                for e in inheritance_graph.edges()
                if not isinstance(e, Inheritance)
            ]
        )
        return inheritance_graph

    @memoize
    def role_chain_starting_from_node(
        self, *, node: WrappedClass
    ) -> tuple[HasRoleTaker]:
        """
        :return: The role chain starting from the given node following HasRoleTaker edges.
        """
        chain = []
        current_node_idx = node.index
        while True:
            out_edges = self.role_association_subgraph.out_edges(current_node_idx)
            if not out_edges:
                break
            edge_data = out_edges[0]
            chain.append(edge_data[2])
            current_node_idx = edge_data[1]
        return tuple(chain)

    @cached_property
    def role_association_subgraph(self):
        """
        :return: The subgraph containing only association relations and their incident nodes.
        """
        return self._dependency_graph.edge_subgraph(
            [
                (r.source.index, r.target.index)
                for r in self.associations
                if isinstance(r, HasRoleTaker)
            ]
        )

    def add_relation(self, *, relation: ClassRelation):
        """
        Adds a relation to the internal dependency graph.

        The method establishes a directed edge in the graph between the source and
        target indices of the provided relation. This function is used to model
        dependencies among entities represented within the graph.

        :relation: The relation object that contains the source and target entities and
        encapsulates the relationship between them.
        """
        relation.index = self._dependency_graph.add_edge(
            relation.source.index, relation.target.index, relation
        )
        clear_memoization_cache(self)

    def remove_relation(self, *, relation: ClassRelation) -> None:
        """
        Removes a relation that :meth:`add_relation` added.

        :param relation: The relation to remove.
        """
        self._dependency_graph.remove_edge_from_index(relation.index)
        relation.index = None
        clear_memoization_cache(self)

    def to_dot(
        self,
        *,
        filepath: str,
        format_: str = "svg",
        graph: rx.PyDiGraph | None = None,
        without_inherited_associations: bool = True,
    ):
        """
        Convert the given graph or the current one if none is given to a dot file that
        can be converted to the given specified output format.

        :param filepath: Filepath to save the output file in.
        :param format_: Format of the output file.
        :param graph: Graph to save the output file to.
        :param without_inherited_associations: Whether to remove association relations
            that are inherited or not.
        """
        if graph is None:
            if without_inherited_associations:
                graph = self.to_subdiagram_without_inherited_associations()._dependency_graph
            else:
                graph = self._dependency_graph

        self.graph_to_dot(filepath=filepath, graph=graph, format_=format_)

    @staticmethod
    def graph_to_dot(*, filepath: str, graph: rx.PyDiGraph, format_: str = "dot"):
        """
        Convert the given graph to a dot file then output it in the given format.

        The format is `dot` by default which will output the raw dot file.

        :param filepath: Filepath to save the output file in.
        :param graph: Graph to save the output file to.
        :param format_: Format of the output file.
        """
        import pydot

        if not filepath.endswith(f".{format_}"):
            filepath += f".{format_}"

        # `raw` is the correct name to give to graphviz to tell it to output the dot file.
        format_ = "raw" if format_ == "dot" else format_

        dot_str = graph.to_dot(
            lambda node: dict(
                color="black",
                fillcolor="lightblue",
                style="filled",
                label=node.name,
            ),
            lambda edge: dict(color=edge.color, style="solid", label=str(edge)),
            dict(rankdir="LR"),
        )
        dot = pydot.graph_from_dot_data(dot_str)[0]
        try:
            dot.write(filepath, format=format_)
        except FileNotFoundError:
            tmp_filepath = filepath.replace(f".{format_}", ".dot")
            dot.write(tmp_filepath, format="raw")
            try:
                os.system(f"/usr/bin/dot -T{format_} {tmp_filepath} -o {filepath}")
                os.remove(tmp_filepath)
            except Exception as e:
                logger.error(e)

    def clear(self):
        self._dependency_graph.clear()
        # ``role_chain_starting_from_node`` and ``to_subdiagram_without_inherited_associations`` are
        # memoized on this instance, so clearing its cache invalidates them once the graph changes.
        # The per-association ``get_original_source_instance_...`` memo is scoped to each
        # association instance and is dropped with the graph, so it needs no explicit clearing.
        clear_memoization_cache(self)

    def __hash__(self):
        return hash(id(self))

    def __eq__(self, other):
        return self is other

    def _collect_specialized_generic_types(
        self, *, additional_classes: list | None = None
    ) -> set[type]:
        """
        Return the set of unique specialized generic types referenced by wrapped class
        fields.

        :param additional_classes: Extra types to include in the initial collection set.
        :return: A set of specialized generic type endpoints to be processed.
        """
        to_process = set()
        for wrapped_class in self.wrapped_classes:
            for wrapped_field in wrapped_class.fields:
                to_process.add(wrapped_field.type_endpoint)
        if additional_classes:
            to_process.update(additional_classes)
        return to_process

    def _create_nodes_for_specialized_generic_type_hints(
        self, *, additional_classes: list | None = None
    ):
        """
        Creates nodes for specialized generic type hints utilized in the wrapped
        classes.

        This process involves analyzing fields for references to specialized generic
        types, creating corresponding nodes, and establishing inheritance relations as
        appropriate. The method ensures that all unique specialized generics referenced
        are represented as nodes. This is similar to C++ template resolving.

        :raises ClassIsUnMappedInClassDiagram: If a class referenced by a field or
            origin type is not mapped in the class diagram, it will skip further
            processing for that type.
        """
        to_process = self._collect_specialized_generic_types(
            additional_classes=additional_classes
        )

        while to_process:
            next_type = to_process.pop()

            # skip existing nodes
            try:
                self.get_wrapped_class(clazz=next_type)
                continue
            except ClassIsUnMappedInClassDiagram:
                pass

            # skip non dataclass generics
            if not is_dataclass(get_origin(next_type)):
                continue

            origin = get_origin(next_type)
            if origin:
                if not next_type.__parameters__ or all(
                    isinstance(p, TypeVar) and p.__bound__ is not None
                    for p in next_type.__parameters__
                ):
                    bindings = [p.__bound__ for p in next_type.__parameters__]
                    if bindings:
                        next_type = next_type[*bindings]
                else:
                    continue

            node = WrappedSpecializedGeneric(clazz=next_type)
            self.add_node(clazz=node)

            # Add explicit inheritance from the origin class
            if origin:
                try:
                    source_node = self.get_wrapped_class(clazz=origin)
                    self.add_relation(
                        relation=Inheritance(source=source_node, target=node)
                    )
                except ClassIsUnMappedInClassDiagram:
                    pass

            # Check if the new node has fields that point to other specialized generics
            for wrapped_field in node.fields:
                if wrapped_field.is_instantiation_of_generic_class:
                    try:
                        self.get_wrapped_class(clazz=wrapped_field.type_endpoint)
                    except ClassIsUnMappedInClassDiagram:
                        to_process.add(wrapped_field.type_endpoint)


@memoize
def make_specialized_dataclass(alias: _GenericAlias) -> type:
    """
    Build a concrete dataclass for a fully specialized generic alias, e.g.,
    GenericClass[float].

    The resulting class is intended for internal use only and should never be used
    directly.

    :param alias: The fully specialized generic alias to build a dataclass for.
    :return: A concrete dataclass corresponding to the provided alias.
    """
    # get the template class
    template_class = get_origin(alias)
    if template_class is None:
        raise TypeError(f"{alias!r} is not a specialized generic alias")
    if not dataclasses.is_dataclass(template_class):
        raise TypeError(f"Origin {template_class!r} is not a dataclass")

    # Map TypeVar -> concrete argument
    args = get_args(alias)
    params: tuple[TypeVar, ...] = template_class.__parameters__
    substitution = dict(zip(params, args))

    # Preserve dataclass parameters
    params_obj = template_class.__dataclass_params__

    # Build field specs by copying defaults/metadata and substituting types
    new_fields = []
    # Use get_type_hints to resolve any postponed annotations (strings)
    # This is important for GenericClass[T] where fields might be strings.
    try:
        resolved_hints = get_type_hints_of_object(template_class)
    except Exception:
        resolved_hints = {f.name: f.type for f in dataclasses.fields(template_class)}

    for f in dataclasses.fields(template_class):
        # Use the resolved hint if available, else fallback to the raw field type
        raw_type = resolved_hints.get(f.name, f.type)
        type_resolution = resolve_type(raw_type, substitution)
        # Copy defaults and flags
        kwargs = dict(
            default=f.default,
            default_factory=f.default_factory,
            init=f.init,
            repr=f.repr,
            hash=f.hash,
            compare=f.compare,
            kw_only=getattr(f, "kw_only", False),
            metadata=(f.metadata or {}) | {"__origin_field__": f},
        )
        # Remove MISSING to satisfy make_dataclass
        if kwargs["default"] is dataclasses.MISSING:
            kwargs.pop("default")
        if kwargs["default_factory"] is dataclasses.MISSING:
            kwargs.pop("default_factory")
        new_fields.append((f.name, type_resolution.resolved_type, field(**kwargs)))

    # Name and namespace
    arg_names = [getattr(a, "__name__", repr(a)) for a in args]
    name = f"{template_class.__name__}_{'_'.join(arg_names)}"
    namespace = {
        "__origin__": template_class,
        "__args__": args,
        "__alias__": alias,
        "__module__": template_class.__module__,  # better pickling/story in repr
    }

    # create the specialized concrete class
    specialized_class = dataclasses.make_dataclass(
        name,
        fields=new_fields,
        bases=(template_class,),
        namespace=namespace,
        frozen=params_obj.frozen,
        eq=params_obj.eq,
        order=params_obj.order,
        unsafe_hash=params_obj.unsafe_hash,
        kw_only=params_obj.kw_only if hasattr(params_obj, "kw_only") else False,
        slots=getattr(template_class, "__slots__", None) is not None,
        module=getattr(template_class, "__module__", None),
    )

    return specialized_class
