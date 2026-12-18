"""
Objects associated with one other object, which add data or behaviour to it without
changing it and read every attribute they do not declare from it.
"""

from __future__ import annotations

import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from functools import lru_cache

from typing_extensions import Any, Callable, Generic, Self, TypeVar

from krrood.class_diagrams.method_classifier import is_factory_method
from krrood.class_diagrams.utils import T
from krrood.patterns.exceptions import (
    AssociationFieldNotDeclaredError,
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

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Forget the association classes found to declare a field, which a new class may
        change.
        """
        super().__init_subclass__(**kwargs)
        DataclassAssociationWithDelegation.association_class_declaring.cache_clear()

    @classmethod
    @lru_cache(maxsize=None)
    def association_class_declaring(
        cls, *, associated_class: type, field_name: str
    ) -> type[Self] | None:
        """
        :param associated_class: A class of associated objects.
        :param field_name: The name of a field.
        :return: The most general class of associations among the subclasses of this
            class that declares the field and is associated with the class or its
            nearest ancestor that has one; ``None`` if there is none.
        :raises SeveralAssociationsDeclareField: If several unrelated classes associated
            with that class declare the field.
        """
        for ancestor in associated_class.__mro__:
            declaring_classes = [
                association_class
                for association_class in dict.fromkeys(recursive_subclasses(cls))
                if association_class.binds_generic_parameter(parameter=T)
                and association_class.get_type_of_generic_parameter(parameter=T)
                is ancestor
                and field_name in association_class._declared_field_names()
                and field_name != association_class.associated_object_field_name()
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
            if most_general:
                return most_general[0]
        return None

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
