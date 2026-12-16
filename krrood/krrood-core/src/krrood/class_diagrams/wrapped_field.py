"""
The fields of the classes in a class diagram, with what their annotations declare.
"""

from __future__ import annotations

import enum
import inspect
import logging
import numbers
import re
import sys
from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, Field, MISSING, is_dataclass
from datetime import datetime
from functools import cached_property, lru_cache
from inspect import isclass
from types import NoneType, UnionType


# Only this class matches the aliases a ``type`` statement makes before Python 3.14.
from typing import TypeAliasType  # noqa: TID251
from typing_extensions import (
    Annotated,
    get_origin,
    get_args,
    Type,
    TYPE_CHECKING,
    Optional,
    TypeVar,
    Union,
    Generic,
    Any,
)


from krrood.class_diagrams.exceptions import MissingContainedTypeOfContainer
from krrood.class_diagrams.factory_parameter import FactoryParameter
from krrood.class_diagrams.utils import (
    behaves_like_a_built_in_type,
    common_base_class,
    get_type_hints_of_object,
    is_union_annotation,
)
from krrood.class_diagrams.collection_kind import CollectionKind, DeclaredValueKind
from krrood.patterns.classproperty import classproperty
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.utils import module_and_class_name, is_builtin_type

if TYPE_CHECKING:
    from krrood.class_diagrams.class_diagram import WrappedClass
    from krrood.ontomatic.property_descriptor.property_descriptor import (
        PropertyDescriptor,
    )


@dataclass(kw_only=True)
class TypeResolutionError(TypeError):
    """
    Error raised when a type cannot be resolved, even if searched for manually.
    """

    name: str

    def __post_init__(self):
        super().__init__(f"Could not resolve type for {self.name}")


FieldValue = TypeVar("FieldValue")


@dataclass(kw_only=True)
class WrappedField(FactoryParameter, Generic[FieldValue], SubClassSafeGeneric):
    """
    A class that wraps a field of dataclass and provides some utility functions; as a
    parameter of the dataclass's constructor, it is the parameter that sets the field.

    Its parameter is the type of the values the field holds.
    """

    clazz: WrappedClass
    """
    The wrapped class that the field was created from.
    """

    field: Field
    """
    The dataclass field object that is wrapped.
    """

    public_name: str | None = None
    """
    If the field is a relationship managed field, this is public name of the
    relationship that manages the field.
    """

    property_descriptor: PropertyDescriptor | None = None
    """
    The property descriptor instance that manages the field.
    """

    @classproperty
    def container_types(cls) -> tuple[type, ...]:
        """
        :return: The container types that are supported by the parser: the
            :attr:`~krrood.class_diagrams.collection_kind.CollectionKind.ELEMENT_SEQUENCE`
            collections, ``type`` for ``type[X]`` and ``Sequence`` for ``Sequence[X]``.
        """
        return *CollectionKind.ELEMENT_SEQUENCE.value, type, Sequence

    def __post_init__(self):
        self.public_name = self.public_name or self.field.name

    @cached_property
    def name(self):
        return self.public_name

    def __hash__(self):
        return hash((self.clazz.clazz, self.field))

    def __eq__(self, other):
        if not isinstance(other, WrappedField):
            return False
        return (self.clazz.clazz, self.field) == (
            other.clazz.clazz,
            other.field,
        )

    def __repr__(self):
        return f"{module_and_class_name(self.clazz.clazz)}.{self.field.name}"

    @cached_property
    def resolved_type(self) -> Any:
        """
        Resolve the type hint for this field.

        A field typed ``Annotated[T, ...]`` resolves to ``T``, and a field typed with a
        type alias, such as :data:`numpy.typing.NDArray`, to the type it stands for.

        :return: The resolved type hint.
        :raises CouldNotResolveType: If the type cannot be resolved.
        """
        type_hint = self.field.type
        # A string is a postponed annotation; anything else is already resolved, e.g. by
        # the specialized generic introspector.
        if isinstance(type_hint, str):
            type_hint = get_type_hints_of_object(
                self.clazz.class_to_introspect,
                namespace=tuple(self._build_initial_namespace().items()),
                wrapped_class=self.clazz,
            )[self.field.name]

        if get_origin(type_hint) is Annotated:
            type_hint = type_hint.__origin__
        while isinstance(get_origin(type_hint) or type_hint, TypeAliasType):
            if isinstance(type_hint, TypeAliasType):
                type_hint = type_hint.__value__
            else:
                type_hint = get_origin(type_hint).__value__[get_args(type_hint)]
        return type_hint

    def _build_initial_namespace(self) -> dict:
        """
        Build the fallback namespace for resolving the class's annotations.

        It holds the class diagram's classes whose names the declaring modules do not
        bind, such as names imported only for type checking, so that a module's own
        binding wins over a same-named class from another module.
        """
        class_diagram = self.clazz._class_diagram
        if class_diagram is None:
            return {}
        names_bound_by_declaring_modules = self._names_bound_by_declaring_modules_()
        namespace = {}
        for cls in class_diagram.wrapped_classes:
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
        for base in getattr(self.clazz.class_to_introspect, "__mro__", ()):
            module = sys.modules.get(base.__module__)
            if module is not None:
                names.update(vars(module))
        return names

    def _find_class_by_name(self, *, class_name: str) -> type:
        """
        Find a class by name in the class diagram or sys.modules.
        """
        class_diagram = self.clazz._class_diagram
        if class_diagram is not None:
            for wrapped_class in class_diagram.wrapped_classes:
                if wrapped_class.clazz.__name__ == class_name:
                    return wrapped_class.clazzs
        return manually_search_for_class_name(class_name)

    @cached_property
    def is_builtin_type(self) -> bool:
        return is_builtin_type(self.type_endpoint) or (
            self.type_endpoint in [datetime, NoneType]
        )

    @cached_property
    def is_container(self) -> bool:
        return get_origin(self.resolved_type) in self.container_types

    @cached_property
    def holds_collection(self) -> bool:
        """
        Whether the field's value is a collection of any
        :class:`~krrood.class_diagrams.collection_kind.CollectionKind`, or, for a union
        such as ``Optional``, whether any member of the union is.
        """
        return any(
            get_origin(annotation) in CollectionKind.all_classes()
            for annotation in self._union_members_
        )

    @cached_property
    def declared_value_kind(self) -> DeclaredValueKind:
        """
        Whether the field's annotation declares a collection, one value, or neither.

        Of a union's members other than ``None``, one that declares nothing makes the
        union declare nothing, and otherwise one collection makes it a collection.
        """
        kinds = {
            DeclaredValueKind.from_annotation(annotation=annotation)
            for annotation in self._union_members_
            if annotation is not NoneType
        }
        if not kinds or DeclaredValueKind.UNDECLARED in kinds:
            return DeclaredValueKind.UNDECLARED
        if DeclaredValueKind.COLLECTION in kinds:
            return DeclaredValueKind.COLLECTION
        return DeclaredValueKind.SINGLE_VALUE

    @cached_property
    def dataclass_type(self) -> type | None:
        """
        The dataclass the field's annotation names, alone or together with ``None``;
        ``None`` for any other annotation.
        """
        members = [
            annotation
            for annotation in self._union_members_
            if annotation is not NoneType
        ]
        if len(members) != 1 or not isclass(members[0]) or not is_dataclass(members[0]):
            return None
        return members[0]

    @cached_property
    def _union_members_(self) -> tuple[Any, ...]:
        """
        The members of the field's annotation when it is a union, else the annotation
        alone.
        """
        if is_union_annotation(self.resolved_type):
            return get_args(self.resolved_type)
        return (self.resolved_type,)

    def accepts_value(self, *, value: Any) -> bool:
        """
        :param value: A value the field may be given.
        :return: Whether *value* is an instance of a member of the field's annotation, any
            real number standing for a ``float`` and any integral number for an ``int``.
            A member no instance check can decide, such as a type variable or ``Any``,
            accepts every value.
        """
        return any(
            self._annotation_accepts_value_(annotation=annotation, value=value)
            for annotation in self._union_members_
        )

    def accepts_element(self, *, element: Any) -> bool:
        """
        :param element: A value that may be inserted into the collection the field holds.
        :return: Whether a member of the field's annotation is a collection whose
            declared element type admits *element*, as :meth:`accepts_value` decides it,
            or is a member no instance check can decide. A field that declares no
            collection admits no element.
        """
        return any(
            self._annotation_accepts_element_(annotation=annotation, element=element)
            for annotation in self._union_members_
        )

    @staticmethod
    def _is_undecidable_class_(*, annotated_class: Any) -> bool:
        """
        :param annotated_class: The class one member of a field's annotation names.
        :return: Whether no instance check can decide membership of *annotated_class*,
            as for ``Any`` or a type variable.
        """
        return annotated_class is Any or not isinstance(annotated_class, type)

    @staticmethod
    def _annotation_accepts_value_(*, annotation: Any, value: Any) -> bool:
        """
        :param annotation: One member of a field's annotation.
        :param value: A value the field may be given.
        :return: Whether *value* is an instance of the class *annotation* names, or
            ``True`` when it names none.
        """
        annotated_class = get_origin(annotation) or annotation
        if WrappedField._is_undecidable_class_(annotated_class=annotated_class):
            return True
        if annotated_class is float:
            return isinstance(value, numbers.Real)
        if annotated_class is int:
            return isinstance(value, numbers.Integral)
        return isinstance(value, annotated_class)

    @staticmethod
    def _annotation_accepts_element_(*, annotation: Any, element: Any) -> bool:
        """
        :param annotation: One member of a field's annotation.
        :param element: A value that may be inserted into the collection the field holds.
        :return: Whether *annotation* is a collection whose declared element type admits
            *element*, or names no class an instance check can decide.
        """
        annotated_class = get_origin(annotation) or annotation
        if WrappedField._is_undecidable_class_(annotated_class=annotated_class):
            return True
        if annotated_class not in CollectionKind.all_classes():
            return False
        if not get_args(annotation):
            return True
        return WrappedField._annotation_accepts_value_(
            annotation=CollectionKind.declared_element_type(annotation=annotation),
            value=element,
        )

    @cached_property
    def container_type(self) -> type | None:
        if not self.is_container:
            return None
        return get_origin(self.resolved_type)

    @cached_property
    def is_collection_of_builtins(self):
        return self.is_container and all(
            behaves_like_a_built_in_type(field_type)
            for field_type in get_args(self.resolved_type)
        )

    @cached_property
    def is_collection_of_types(self) -> bool:
        """
        :return: Whether the field holds a collection of classes, such as
            ``list[type[X]]``.
        """
        return self.is_container and all(
            field_type in (type, Type) or get_origin(field_type) is type
            for field_type in get_args(self.resolved_type)
        )

    @cached_property
    def is_optional(self):
        """
        :return: Whether the field holds an optional value.

        ``Optional[X]`` and the PEP 604 spelling ``X | None`` denote the same type but
        report different origins, so both are recognised here.
        """
        origin = get_origin(self.resolved_type)
        if origin not in [Union, Optional, UnionType]:
            return False
        if origin in [Union, UnionType]:
            args = get_args(self.resolved_type)
            return len(args) == 2 and NoneType in args
        return True

    @cached_property
    def contained_type(self):
        if not self.is_container and not self.is_optional:
            raise ValueError("Field is not a container")
        if self.is_optional:
            return get_args(self.resolved_type)[0]
        else:
            try:
                args = get_args(self.resolved_type)
                if len(args) > 1:
                    # TypeVarTuple expansion produces list[A, B, ...] — use the LCA
                    lowest_common_base_class = common_base_class(list(args))
                    if lowest_common_base_class is not None:
                        return lowest_common_base_class
                arg = args[0]
                # Explicit Union contained type e.g. list[Union[A, B]] — resolve to LCA
                if get_origin(arg) is Union:
                    non_none = [t for t in get_args(arg) if t is not NoneType]
                    lowest_common_base_class = common_base_class(non_none)
                    if lowest_common_base_class is not None:
                        return lowest_common_base_class
                return arg
            except IndexError:
                if self.resolved_type is Type:
                    return self.resolved_type
                else:
                    raise MissingContainedTypeOfContainer(
                        class_=self.clazz.clazz,
                        field_name=self.name,
                        container_type=self.container_type,
                    )

    @cached_property
    def is_type_type(self) -> bool:
        """
        ``True`` for both the parametrized form (``Type[X]``, whose origin is ``type``)
        and the bare ``type`` / ``typing.Type`` annotation, which has no origin at all.
        """
        return (
            self.resolved_type in (type, Type) or get_origin(self.resolved_type) is type
        )

    @cached_property
    def is_enum(self) -> bool:
        return issubclass(self.type_endpoint, enum.Enum)

    @cached_property
    def is_many_to_one_relationship(self) -> bool:
        """
        ..note:: One-to-one relationships are not possible as its not enforceable that nobody references to the other side.
        See `one-to-one relationships <https://docs.sqlalchemy.org/en/21/orm/basic_relationships.html#one-to-one>`_
        """
        return not self.is_container and not self.is_builtin_type

    @cached_property
    def is_many_to_many_relationship(self) -> bool:
        """
        ..note:: One-to-many relationships are not possible as its not enforceable that nobody references to the other side.
        """
        return self.is_container and not self.is_builtin_type and not self.is_optional

    @cached_property
    def is_iterable(self):
        return self.is_many_to_many_relationship and hasattr(
            self.container_type, "__iter__"
        )

    @cached_property
    def type_endpoint(self) -> type:
        """
        The concrete type this field ultimately points to, ready to be used directly.

        A bounded ``TypeVar`` is reduced to its bound, since the field is specified to
        that bound; an unbounded ``TypeVar`` is returned unchanged. Predicates that must
        reason about the type variable itself use :attr:`_unresolved_type_endpoint`.
        """
        endpoint = self._unresolved_type_endpoint
        if isinstance(endpoint, TypeVar) and endpoint.__bound__ is not None:
            return endpoint.__bound__
        return endpoint

    @cached_property
    def _unresolved_type_endpoint(self) -> type:
        """
        The type this field points to before a bounded ``TypeVar`` is reduced to its
        bound: the contained type for containers and optionals, the lowest common
        ancestor for unions, otherwise the resolved type.

        May be a ``TypeVar``.
        """
        if self.is_container or self.is_optional:
            return self.contained_type
        resolved = self.resolved_type
        if get_origin(resolved) is Union:
            non_none = [arg for arg in get_args(resolved) if arg is not NoneType]
            lowest_common_ancestor = common_base_class(non_none)
            if lowest_common_ancestor is not None:
                return lowest_common_ancestor
        return resolved

    @cached_property
    def is_role_taker(self) -> bool:
        # Imported lazily: Role lives in patterns, and importing it at module level would close an
        # import cycle through symbol_graph -> class_diagram -> wrapped_field.
        from krrood.patterns.role import Role

        owner = self.clazz.clazz
        origin = get_origin(owner)
        if origin is not None and not isinstance(owner, type):
            owner = origin
        # The base ``Role`` declares ``role_taker`` as an abstract, unbound-generic slot; only a
        # concrete role subclass binds it to a real taker type.
        if not (
            isinstance(owner, type) and issubclass(owner, Role) and owner is not Role
        ):
            return False
        return self.field.name == Role.role_taker_field_name()

    @property
    def type_name(self) -> str:
        """
        Return the string representation of the field's type.
        """
        if self.resolved_type is NoneType:
            return "None"

        # For generic types like List[Person], str() often includes the full path of the generic arguments.
        # We use a regex to strip module paths and keep only the class names.
        if get_origin(self.resolved_type) is not None:
            res = str(self.resolved_type)
            # Strip prefixes like 'typing.', 'test.pkg.', etc.
            return re.sub(r"(\w+\.)+(\w+)", r"\2", res)

        if hasattr(self.resolved_type, "__name__"):
            return self.resolved_type.__name__
        return re.sub(r"(\w+\.)+(\w+)", r"\2", str(self.resolved_type))

    @property
    def is_required(self) -> bool:
        """
        Check if the field is required (has no default or default_factory).
        """
        return self.field.default is MISSING and self.field.default_factory is MISSING

    @property
    def owner_type(self) -> type:
        return self.clazz.clazz

    @property
    def unset_value(self) -> Any:
        if self.field.default is not MISSING:
            return self.field.default
        if self.field.default_factory is not MISSING:
            return self.field.default_factory()
        return None

    @cached_property
    def is_instantiation_of_generic_class(self) -> bool:
        """
        Check if a type hint is a full parameterization of a generic class.

        For example, `GenericClass[int]` is a full parameterization, but `GenericClass`
        is not.

        :return: True if the type hint is a full parameterization of a generic class.
        """
        origin = get_origin(self.type_endpoint)
        if origin is None:
            return False
        if not isclass(origin) or not issubclass(origin, Generic):
            return False
        return (
            len(get_args(self.type_endpoint)) > 0
            and len(self.type_endpoint.__parameters__) == 0
        )

    @cached_property
    def is_underspecified_generic(self) -> bool:
        """
        Check if a type hint is an underspecified generic class.

        For example, `GenericClass` is underspecified, but `GenericClass[int]` is not.

        :return: True if the type hint is an underspecified generic class.
        """
        # A bounded type variable is specified to its bound, so it is not underspecified even when
        # that bound is a generic class with free parameters. An unbounded type variable specifies
        # nothing and is therefore underspecified.
        endpoint = self._unresolved_type_endpoint
        if isinstance(endpoint, TypeVar):
            return endpoint.__bound__ is None

        # A class is underspecified only if it still has free TypeVar parameters.
        # Concrete subclasses of generic parents (e.g. HSRBMobileBase(MobileBase, HasTorso[HSRBTorso]))
        # are subclasses of Generic but have __parameters__ == (), so they must not be skipped.
        if inspect.isclass(self.type_endpoint) and issubclass(
            self.type_endpoint, Generic
        ):
            return len(getattr(self.type_endpoint, "__parameters__", ())) > 0

        # Also check if it's a GenericAlias with empty args (though usually origin is used then)
        origin = get_origin(self.type_endpoint)

        if origin is None or not isclass(origin):
            return False

        return issubclass(origin, Generic) and len(get_args(self.type_endpoint)) == 0


@lru_cache(maxsize=None)
def manually_search_for_class_name(target_class_name: str) -> type:
    """
    Searches for a class with the specified name in the current module's `globals()`
    dictionary and all loaded modules present in `sys.modules`. This function attempts
    to find and resolve the first class that matches the given name. If multiple classes
    are found with the same name, a warning is logged, and the first one is returned. If
    no matching class is found, an exception is raised.

    :param target_class_name: Name of the class to search for.
    :return: The resolved class with the matching name.
    :raises ValueError: Raised when no class with the specified name can be found.
    """
    found_classes = search_class_in_globals(target_class_name)
    found_classes += search_class_in_sys_modules(target_class_name)

    if len(found_classes) == 0:
        raise TypeResolutionError(name=target_class_name)
    elif len(found_classes) == 1:
        resolved_class = found_classes[0]
    else:
        logging.warning(
            f"Found multiple classes with name {target_class_name}. Found classes: {found_classes} "
        )
        resolved_class = found_classes[0]

    return resolved_class


def search_class_in_globals(target_class_name: str) -> list[type]:
    """
    Searches for a class with the given name in the current module's globals.

    :param target_class_name: The name of the class to search for.
    :return: The resolved classes with the matching name.
    """
    return [
        value
        for name, value in globals().items()
        if inspect.isclass(value) and value.__name__ == target_class_name
    ]


def search_class_in_sys_modules(target_class_name: str) -> list[type]:
    """
    Searches for a class with the given name in all loaded modules (via sys.modules).
    """
    found_classes = []
    for module_name, module in copy(sys.modules).items():
        if module is None or not hasattr(module, "__dict__"):
            continue  # Skip built-in modules or modules without a __dict__

        for name, obj in module.__dict__.items():
            if inspect.isclass(obj) and obj.__name__ == target_class_name:
                # Avoid duplicates if a class is imported into multiple namespaces
                if obj not in found_classes:
                    found_classes.append(obj)
    return found_classes
