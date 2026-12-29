"""
The Role design pattern: objects that extend another object for one context, and the
relations roles add to a class diagram.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import rustworkx as rx
from typing_extensions import Any, ClassVar, Iterator

from krrood.class_diagrams.class_diagram import (
    Association,
    ClassDiagram,
    HasAssociatedObject,
    InfersRelations,
    WrappedClass,
)
from krrood.class_diagrams.utils import T
from krrood.class_diagrams.wrapped_field import WrappedField
from krrood.patterns.caching import memoize
from krrood.patterns.classproperty import classproperty
from krrood.patterns.dataclass_association_with_delegation import (
    DataclassAssociationWithDelegation,
)
from krrood.patterns.role_registry import RoleRegistry
from krrood.symbol_graph.symbol_graph import Symbol


@dataclass(kw_only=True, eq=False)
class Role(Symbol, DataclassAssociationWithDelegation[T]):
    """
    Context-specific attributes and behaviour added to an existing object, the *role taker*,
    without changing the taker's identity: a role is never equal to its taker, and a
    taker may have many roles. Its associated object is the taker.

    >>> from dataclasses import dataclass
    >>> @dataclass(unsafe_hash=True)
    ... class Person:
    ...     name: str
    >>> @dataclass(eq=False)
    ... class Student(Role[Person]):
    ...     major: str = ""
    >>> person = Person(name="Alice")
    >>> student = Student(associated_object=person)
    >>> student.name is person.name
    True
    >>> person == student
    False
    >>> person is student
    False
    >>> len({person, student})
    2
    >>> Role.is_same_semantic_entity(first_entity=person, second_entity=student)
    True
    """

    _cache_instances_: ClassVar[bool] = False
    """
    Roles are not cached as instances in the :class:`SymbolGraph
    <krrood.symbol_graph.symbol_graph.SymbolGraph>`. Membership queries use
    :attr:`_role_registry` and persistence uses the role's own ORM mapping, so a role
    need not be a graph node. Role classes still take part in the class diagram and ORM
    through ``Symbol`` subclassing.

    A subclass that needs its instances enumerable through the SymbolGraph (for example
    to match an entity-query-language query) may override this to ``True`` for itself;
    the override applies to that subclass and its descendants and does not affect
    membership queries.
    """

    _role_registry: ClassVar[RoleRegistry] = RoleRegistry()
    """
    Inverse index from takers to roles, shared by all role types, that backs the
    membership queries (:meth:`has_role`, :meth:`roles_for`).

    Replace it with a fresh
    :class:`RoleRegistry <krrood.patterns.role_registry.RoleRegistry>` to isolate state.
    """

    @classproperty
    def has_one_per_associated_object(cls) -> bool:
        return False

    @classmethod
    def extended_class(cls) -> type | None:
        if cls is Role:
            return None
        return cls.get_role_taker_type()

    @classmethod
    def get_role_taker_type(cls) -> type[T]:
        """
        :return: The concrete type of this role's role taker.
        """
        return cls.associated_type()

    @classmethod
    @lru_cache
    def get_root_role_taker_type(cls) -> type[T]:
        """
        :return: The type of the non-role entity at the bottom of this role's taker chain.
        """
        current_cls = cls
        while issubclass(current_cls, Role):
            current_cls = current_cls.get_role_taker_type()
        return current_cls

    @classmethod
    def is_role_for(cls, *, taker_classes: tuple[type, ...]) -> bool:
        """
        :param taker_classes: The classes to check against.
        :return: Whether this role is a role for any of *taker_classes*: its role
            takers, or those of any role along its taker chain, are of a subclass of one.
        """
        taker_type = cls.get_role_taker_type()
        if issubclass(taker_type, taker_classes):
            return True
        return issubclass(taker_type, Role) and taker_type.is_role_for(
            taker_classes=taker_classes
        )

    @property
    def root_persistent_entity(self) -> Any:
        """
        :return: The non-role entity at the bottom of this role's taker chain.
        """
        current = self
        while isinstance(current, Role):
            current = current.associated_object
        return current

    def __post_init__(self):
        # ``object`` has no ``__post_init__``; a generic base (SubClassSafeGeneric) may. Guard the
        # call with ``hasattr`` so the chain runs only when a base actually defines it.
        if hasattr(super(), "__post_init__"):
            super().__post_init__()
        type(self)._role_registry.register(role=self)

    @classmethod
    def has_role(
        cls, *, role_taker: T, role_types: type[Role] | tuple[type[Role], ...]
    ) -> bool:
        """
        :param role_taker: The role taker instance to query.
        :param role_types: The type or tuple of types of roles to check for.
        :return: Whether the role taker has any of the given role type(s).
        """
        return any(
            cls.yield_taker_roles_of_type(role_taker=role_taker, role_types=role_types)
        )

    @classmethod
    def roles_for(
        cls, *, role_taker: T, role_type: type[Role] | None = None
    ) -> list[Role]:
        """
        :param role_taker: The role taker instance to query.
        :param role_type: The type of roles to check for.
        :return: All roles of the given type for the role taker instance.
        """
        role_type = role_type or Role
        return list(
            cls.yield_taker_roles_of_type(role_taker=role_taker, role_types=role_type)
        )

    @property
    def role_taker_roles(self) -> list[Role]:
        """
        :return: All roles of this role's role taker instance.
        """
        return self.get_taker_roles_of_type(
            role_taker=self.associated_object, role_type=Role
        )

    @classmethod
    def get_taker_roles_of_type(
        cls, *, role_taker: T, role_type: type[Role[T]]
    ) -> list[Role[T]]:
        """
        :param role_taker: The role taker instance to query.
        :param role_type: The type of roles to return.
        :return: All roles of the given type for the role taker instance.
        """
        return list(
            cls.yield_taker_roles_of_type(role_taker=role_taker, role_types=role_type)
        )

    @classmethod
    def yield_taker_roles_of_type(
        cls, *, role_taker: T, role_types: type[Role[T]] | tuple[type[Role[T]], ...]
    ) -> Iterator[Role[T]]:
        """
        :param role_taker: The role taker instance to query.
        :param role_types: The type or tuple of types of roles to yield.
        :return: All roles of the given type(s) for the role taker instance.
        """
        yield from (
            role
            for role in cls._role_registry.roles_of(role_taker=role_taker)
            if isinstance(role, role_types)
        )

    @staticmethod
    def is_same_semantic_entity(*, first_entity: Any, second_entity: Any) -> bool:
        """
        :param first_entity: A role or any other object.
        :param second_entity: A role or any other object.
        :return: Whether both resolve to the same object, a role resolving to its
            :attr:`root_persistent_entity` and any other object to itself.
        """
        first_root, second_root = (
            entity.root_persistent_entity if isinstance(entity, Role) else entity
            for entity in (first_entity, second_entity)
        )
        return first_root is second_root

    @property
    def all_role_takers(self) -> list[Any]:
        """
        :return: This role's taker and every transitive taker beneath it, ending at the root entity.
        """
        takers: list[Any] = []
        current = self.associated_object
        while True:
            takers.append(current)
            if not isinstance(current, Role):
                return takers
            current = current.associated_object

    def __eq__(self, other: Any) -> bool:
        """
        A role is equal only to itself (identity), never to its taker; "same underlying
        entity?" is answered by :meth:`is_same_semantic_entity` instead.
        """
        return self is other

    __hash__ = object.__hash__
    """
    ``__hash__`` is set explicitly because defining ``__eq__`` here, like the plain-
    dataclass base, would otherwise reset it to ``None`` (unhashable).
    """


# %% roles in class diagrams


@dataclass(kw_only=True, eq=False)
class HasRoleTaker(HasAssociatedObject[Role], InfersRelations):
    """
    An association between a role class and the class of its role taker, through the
    field that holds the role taker.
    """

    def __str__(self) -> str:
        """
        :return: The label of the relation, naming the field that holds the role taker.
        """
        return f"role-taker({self.wrapped_field.public_name})"

    @classmethod
    def add_inferred_relations(cls, *, class_diagram: ClassDiagram) -> None:
        AssociationsThroughRoleTakers(
            class_diagram=class_diagram
        ).add_to_class_diagram()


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

    def __post_init__(self) -> None:
        """
        Flatten the path, replacing each association through a role taker by its own
        path, and read the fields along it.
        """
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
    ) -> Any:
        """
        Resolve the role taker along the role-taker path on which the association to the
        target is declared.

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

    def __hash__(self) -> int:
        """
        :return: The hash of the source, the path and the target.
        """
        return hash(
            (
                self.__class__,
                self.source.index,
                tuple(self.association_path),
                self.target.index,
            )
        )

    def __eq__(self, other: Any) -> bool:
        """
        :return: Whether *other* has the same source, path and target.
        """
        return hash(self) == hash(other)


@dataclass(kw_only=True)
class AssociationsThroughRoleTakers:
    """
    The associations the roles of a class diagram have through their role takers: a role
    is associated with everything its role takers are associated with.
    """

    class_diagram: ClassDiagram
    """
    The class diagram whose roles the associations start from.
    """

    role_taker_graph: rx.PyDiGraph = field(init=False)
    """
    The :class:`HasRoleTaker` relations of the class diagram and the classes they
    connect.
    """

    def __post_init__(self) -> None:
        """
        Read the role taker relations off the class diagram.
        """
        self.role_taker_graph = self.class_diagram.relation_subgraph(
            relation_type=HasRoleTaker
        )

    def add_to_class_diagram(self) -> None:
        """
        Add an :class:`AssociationThroughRoleTaker` from every role to each target of
        its role taker's associations, a role taker before the roles it takes, so an
        association reaches every role along a chain of role takers.
        """
        for role_taker in reversed(self.classes_in_topological_order):
            for (
                association
            ) in self.class_diagram.get_outgoing_associations_with_condition(
                clazz=role_taker,
                condition=lambda relation: not isinstance(relation, HasRoleTaker),
            ):
                for role in self.roles_taken_by(role_taker=role_taker):
                    self.class_diagram.add_relation(
                        relation=self.association_through_role_taker(
                            role=role, role_taker_association=association
                        )
                    )

    @property
    def classes_in_topological_order(self) -> list[WrappedClass]:
        """
        The roles and role takers, each role before its role taker.
        """
        return [
            self.role_taker_graph[index]
            for index in rx.topological_sort(self.role_taker_graph)
        ]

    def roles_taken_by(self, *, role_taker: WrappedClass) -> tuple[WrappedClass, ...]:
        """
        :param role_taker: A class of the class diagram.
        :return: The role classes whose role taker is of that class.
        """
        return tuple(
            self.role_taker_graph[role_index]
            for role_index, _, _ in self.role_taker_graph.in_edges(role_taker.index)
        )

    def role_taker_chain(self, *, role: WrappedClass) -> tuple[HasRoleTaker, ...]:
        """
        :param role: A role class of the class diagram.
        :return: The role taker relations from the role to its role taker, from there
            to that role taker's own role taker, and so on.
        """
        chain = []
        current_index = role.index
        while out_edges := self.role_taker_graph.out_edges(current_index):
            _, current_index, role_taker_relation = out_edges[0]
            chain.append(role_taker_relation)
        return tuple(chain)

    def association_through_role_taker(
        self, *, role: WrappedClass, role_taker_association: Association
    ) -> AssociationThroughRoleTaker:
        """
        :param role: A role class of the class diagram.
        :param role_taker_association: An association of one of the role's role takers.
        :return: The association of the role along its role taker chain up to that
            role taker, then through the association.
        """
        association_path = []
        for role_taker_relation in self.role_taker_chain(role=role):
            association_path.append(role_taker_relation)
            if role_taker_relation.target is role_taker_association.source:
                break
        return AssociationThroughRoleTaker(
            association_path=[*association_path, role_taker_association],
            source=role,
            target=role_taker_association.target,
        )
