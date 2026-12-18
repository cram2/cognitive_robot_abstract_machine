"""
Objects associated with one other object, which add data or behaviour to it without
changing it and read every attribute they do not declare from it.
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from functools import cached_property, lru_cache
from inspect import isclass
from itertools import pairwise

from typing_extensions import Any, Callable, Generic, Self, TypeVar

from krrood.class_diagrams.method_classifier import is_factory_method
from krrood.class_diagrams.utils import T, get_type_hints_of_object
from krrood.patterns.classproperty import classproperty
from krrood.patterns.exceptions import (
    AssociationFieldNeverRead,
    AssociationFieldNotDeclaredError,
    AssociationFieldNotSubstitutable,
    DelegatedFactoryMethodError,
    SeveralAssociationsDeclareField,
    TypeVariableWithoutBound,
)
from krrood.patterns.one_class_per_domain_class import OneClassPerDomainClass
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.utils import get_generic_type_parameters, recursive_subclasses

# %% association with delegation


@dataclass(kw_only=True, eq=False)
class DataclassAssociationWithDelegation(Generic[T], SubClassSafeGeneric, ABC):
    """
    A dataclass associated with one object of the type it binds, the *associated
    object*.

    An attribute it does not declare is read from the associated object, and
    assigning one raises :class:`~krrood.patterns.exceptions.AssociationFieldNotDeclaredError`.
    """

    @classmethod
    @abstractmethod
    def associated_object_field_name(cls) -> str:
        """
        :return: The name of the field that holds the associated object.
        """

    @classproperty
    @abstractmethod
    def has_one_per_associated_object(cls) -> bool:
        """
        Whether an associated object has exactly one association of this class, rather
        than any number of them.
        """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Forget what was found about the association classes, which a new class may
        change.
        """
        super().__init_subclass__(**kwargs)
        DataclassAssociationWithDelegation._association_classes_bound_to.cache_clear()
        DataclassAssociationWithDelegation._field_declarations_along.cache_clear()
        DataclassAssociationWithDelegation._refuse_conflicting_fields.cache_clear()

    @classmethod
    def association_class_declaring(
        cls, *, associated_class: type, field_name: str
    ) -> type[Self] | None:
        """
        :param associated_class: A class of associated objects.
        :param field_name: The name of a field.
        :return: The class of associations among the subclasses of this class whose
            field is read off an object of the class under that name; ``None`` if the
            class declares it itself or none declares it.
        :raises SeveralAssociationsDeclareField: See :meth:`_field_declarations_along`.
        :raises AssociationFieldNeverRead: See :meth:`_field_declarations_along`.
        :raises AssociationFieldNotSubstitutable: See :meth:`_refuse_conflicting_fields`.
        """
        cls._refuse_conflicting_fields(associated_class=associated_class)
        declarations = cls._field_declarations_along(
            associated_class=associated_class, field_name=field_name
        )
        if not declarations or not declarations[0].is_declared_by_association:
            return None
        return declarations[0].declaring_class

    @classmethod
    @lru_cache(maxsize=None)
    def _association_classes_bound_to(
        cls, *, associated_class: type
    ) -> tuple[type[Self], ...]:
        """
        :param associated_class: A class of associated objects.
        :return: The subclasses of this class associated with exactly that class.
        """
        return tuple(
            association_class
            for association_class in dict.fromkeys(recursive_subclasses(cls))
            if association_class.binds_generic_parameter(parameter=T)
            and association_class.get_type_of_generic_parameter(parameter=T)
            is associated_class
        )

    @classmethod
    def _association_field_names(cls) -> tuple[str, ...]:
        """
        :return: The names of the fields this class adds to its associated object: those
            declared by association classes along its method resolution order, not by
            other bases such as :class:`~krrood.symbol_graph.symbol_graph.Symbol`.
        """
        declared_by_associations = {
            name
            for ancestor in cls.__mro__
            if issubclass(ancestor, DataclassAssociationWithDelegation)
            for name in vars(ancestor).get("__annotations__", {})
        }
        return tuple(
            name
            for name in cls._declared_field_names()
            if name in declared_by_associations
            and name != cls.associated_object_field_name()
        )

    @classmethod
    @lru_cache(maxsize=None)
    def _field_declarations_along(
        cls, *, associated_class: type, field_name: str
    ) -> tuple[FieldDeclaration, ...]:
        """
        :param associated_class: A class of associated objects.
        :param field_name: The name of a field.
        :return: For every class along the method resolution order of the class that
            declares the field, nearest first, its own declaration or that of the most
            general of its association classes that declare it.
        :raises SeveralAssociationsDeclareField: If several unrelated association
            classes of one of those classes declare the field.
        :raises AssociationFieldNeverRead: If one of those classes and one of its
            association classes both declare it.
        """
        declarations = []
        for ancestor in associated_class.__mro__:
            declaring_classes = [
                association_class
                for association_class in cls._association_classes_bound_to(
                    associated_class=ancestor
                )
                if field_name in association_class._association_field_names()
            ]
            most_general = [
                association_class
                for association_class in declaring_classes
                if not any(
                    other is not association_class
                    and issubclass(association_class, other)
                    for other in declaring_classes
                )
            ]
            if len(most_general) > 1:
                raise SeveralAssociationsDeclareField(
                    associated_class=ancestor,
                    field_name=field_name,
                    association_classes=tuple(most_general),
                )
            declares_itself = field_name in vars(ancestor) or field_name in vars(
                ancestor
            ).get("__annotations__", {})
            if declares_itself and most_general:
                raise AssociationFieldNeverRead(
                    associated_class=ancestor,
                    field_name=field_name,
                    association_class=most_general[0],
                )
            if declares_itself:
                declarations.append(
                    FieldDeclaration(
                        declaring_class=ancestor,
                        field_name=field_name,
                        is_declared_by_association=False,
                        has_one_value=True,
                    )
                )
            elif most_general:
                declarations.append(
                    FieldDeclaration(
                        declaring_class=most_general[0],
                        field_name=field_name,
                        is_declared_by_association=True,
                        has_one_value=most_general[0].has_one_per_associated_object,
                    )
                )
        return tuple(declarations)

    @classmethod
    @lru_cache(maxsize=None)
    def _refuse_conflicting_fields(cls, *, associated_class: type) -> None:
        """
        Refuse the fields that the association classes of a class or of its ancestors
        declare in conflict with each other or with the attributes of those classes.

        :param associated_class: A class of associated objects.
        :raises SeveralAssociationsDeclareField: See :meth:`_field_declarations_along`.
        :raises AssociationFieldNeverRead: See :meth:`_field_declarations_along`.
        :raises AssociationFieldNotSubstitutable: If a declaration of a field nearer to
            the class is not substitutable for the next one farther from it, and either
            of them is a field of an association class.
        """
        field_names = dict.fromkeys(
            field_name
            for ancestor in associated_class.__mro__
            for association_class in cls._association_classes_bound_to(
                associated_class=ancestor
            )
            for field_name in association_class._association_field_names()
        )
        for field_name in field_names:
            declarations = cls._field_declarations_along(
                associated_class=associated_class, field_name=field_name
            )
            for nearer, farther in pairwise(declarations):
                if not (
                    nearer.is_declared_by_association
                    or farther.is_declared_by_association
                ):
                    continue
                if not nearer.is_substitutable_for(other=farther):
                    raise AssociationFieldNotSubstitutable(
                        associated_class=associated_class,
                        nearer=nearer,
                        farther=farther,
                    )

    @classmethod
    def associated_type(cls) -> type[T]:
        """
        :return: The type of the associated object; the bound of the type variable for
            a class that leaves it unbound.
        :raises TypeVariableWithoutBound: If the type variable it leaves unbound has no
            bound.
        """
        type_ = get_generic_type_parameters(cls, DataclassAssociationWithDelegation)[0]
        if isinstance(type_, str):
            module_namespace = sys.modules[cls.__module__].__dict__
            if type_ in module_namespace:
                type_ = module_namespace[type_]
            else:
                type_ = eval(type_, module_namespace)
        if isinstance(type_, TypeVar):
            if type_.__bound__ is None:
                raise TypeVariableWithoutBound(type_variable=type_)
            type_ = type_.__bound__
        return type_

    @property
    def associated_object(self) -> T:
        """
        The object this association adds to.
        """
        return object.__getattribute__(self, type(self).associated_object_field_name())

    def __getattr__(self, item: str) -> Any:
        """
        Delegate attribute reads that are not native to the association to the
        associated object.

        ``__getattr__`` only runs when normal attribute lookup fails, so native
        attributes never reach here.

        :param item: The attribute name being read.
        :return: The attribute value taken from the associated object.
        """
        associated_object_field_name = type(self).associated_object_field_name()
        if item == associated_object_field_name:
            raise AttributeError(item)
        try:
            associated_object = object.__getattribute__(
                self, associated_object_field_name
            )
        except AttributeError:
            raise AttributeError(item)
        if not isinstance(
            associated_object, DataclassAssociationWithDelegation
        ) and is_factory_method(type(associated_object), item):
            return self._delegated_factory_guard(
                associated_object=associated_object, item=item
            )
        return getattr(associated_object, item)

    def _delegated_factory_guard(
        self, *, associated_object: T, item: str
    ) -> Callable[..., Any]:
        """
        Build a callable that refuses to run a factory method of the associated object
        delegated through this association.

        :param associated_object: The associated object that declares the factory
            method.
        :param item: The name of the factory method.
        :return: A callable that raises :class:`DelegatedFactoryMethodError` when
            invoked.
        """

        def guard(*args: Any, **kwargs: Any) -> Any:
            """
            :raises DelegatedFactoryMethodError: Always.
            """
            raise DelegatedFactoryMethodError(
                association_type=type(self),
                associated_type=type(associated_object),
                method_name=item,
            )

        guard.__name__ = item
        return guard

    @classmethod
    @lru_cache
    def _declared_field_names(cls) -> tuple[str, ...]:
        """
        :return: The names of the dataclass fields declared on the association class.
        """
        return tuple(declared_field.name for declared_field in fields(cls))

    def __setattr__(self, key: str, value: Any) -> None:
        """
        Set an attribute on the association itself; assignment never modifies the
        associated object.

        Only the association's own declared fields and private (underscore-prefixed)
        attributes may be assigned.

        :param key: The attribute name being set.
        :param value: The value to set.
        :raises AssociationFieldNotDeclaredError: If *key* is neither a declared field
            nor private.
        """
        if key.startswith("_") or key in type(self)._declared_field_names():
            super().__setattr__(key, value)
            return
        raise AssociationFieldNotDeclaredError(
            association_type=type(self), attribute_name=key
        )


# %% fields read off associated objects


@dataclass(kw_only=True, frozen=True)
class FieldDeclaration:
    """
    One declaration of a field read off the objects of a class: a declaration of the
    class itself or of one of its association classes.
    """

    declaring_class: type
    """
    The class whose annotation or attribute declares the field.
    """

    field_name: str
    """
    The name of the field.
    """

    is_declared_by_association: bool
    """
    Whether the declaring class is an association class, whose field is read off the
    associations of an object.
    """

    has_one_value: bool
    """
    Whether reading the field off one object gives exactly one value, rather than one
    per association of the object.
    """

    @cached_property
    def field_type(self) -> Any:
        """
        The type the declaring class annotates the field with; ``None`` for an attribute
        without an annotation, such as a method.
        """
        return get_type_hints_of_object(self.declaring_class).get(self.field_name)

    def is_substitutable_for(self, *, other: FieldDeclaration) -> bool:
        """
        :param other: A declaration of the same field farther up the class hierarchy.
        :return: Whether reading this declaration gives what reading *other* promises:
            as many values, each of its type or a subtype.
        """
        if self.has_one_value != other.has_one_value:
            return False
        if self.field_type is not None and self.field_type == other.field_type:
            return True
        return (
            isclass(self.field_type)
            and isclass(other.field_type)
            and issubclass(self.field_type, other.field_type)
        )


# %% associations derived from their associated object


@dataclass(kw_only=True, eq=False)
class DerivedAssociation(
    DataclassAssociationWithDelegation[T], OneClassPerDomainClass, ABC
):
    """
    An association whose own fields are derived from its associated object, so it can be
    built from that object alone; a class of associated objects has at most one class of
    each family of them.
    """

    @classproperty
    def has_one_per_associated_object(cls) -> bool:
        return True

    @classmethod
    @abstractmethod
    def from_instance(cls, *, instance: T) -> Self:
        """
        :param instance: An object of the associated type.
        :return: The association of the object.
        """

    @classmethod
    def family_root(cls) -> type[OneClassPerDomainClass] | None:
        """
        :return: ``None``, since derived associations form one family per class that
            overrides this method to return itself.
        """
        return None

    @classmethod
    def bound_domain_class(cls) -> type | None:
        if not cls.binds_generic_parameter(parameter=T):
            return None
        return cls.get_type_of_generic_parameter(parameter=T)
