"""
Classes that declare what their subclasses provide without providing it.
"""

from __future__ import annotations

import inspect
from abc import ABC, update_abstractmethods

from typing_extensions import Any, Self

from krrood.patterns.exceptions import (
    InterfaceInstantiationError,
    MissingInterfaceAttributesError,
)

# %% interfaces


class Interface(ABC):
    """
    Declares the typed attributes and methods its subclasses provide, each subclass
    storing an attribute as a field or a property. It cannot be instantiated; a class
    implementing its abstract methods declares every attribute its interfaces declare.

    .. note::
        Never make an interface a dataclass. Only a class naming :class:`Interface`
        among its own bases is an interface.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        """
        :raises InterfaceInstantiationError: If ``cls`` is an interface.
        """
        if Interface.is_interface(class_=cls):
            raise InterfaceInstantiationError(interface=cls)
        return super().__new__(cls)

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        :raises MissingInterfaceAttributesError: If a class implementing every abstract
            method lacks an attribute one of its interfaces declares.
        """
        super().__init_subclass__(**kwargs)
        if Interface.is_interface(class_=cls) or Interface.is_abstract(class_=cls):
            return
        missing_attributes = Interface.missing_attributes(class_=cls)
        if missing_attributes:
            raise MissingInterfaceAttributesError(
                implementation=cls, attributes=missing_attributes
            )

    @staticmethod
    def is_interface(*, class_: type) -> bool:
        """
        :param class_: The class to check.
        :return: Whether the class names :class:`Interface` among its own bases.
        """
        return Interface in class_.__bases__

    @staticmethod
    def is_abstract(*, class_: type) -> bool:
        """
        :param class_: A class that is being created.
        :return: Whether the class leaves an abstract method unimplemented.
        """
        # abc finds the abstract methods only once the class is created, and
        # update_abstractmethods only updates a class that already has them
        class_.__abstractmethods__ = frozenset()
        update_abstractmethods(class_)
        return inspect.isabstract(class_)

    @staticmethod
    def missing_attributes(*, class_: type) -> tuple[str, ...]:
        """
        :param class_: A class implementing interfaces.
        :return: The attributes the interfaces of the class declare that neither the
            class nor any of its other bases declares or defines, in name order.
        """
        implementations = [
            base for base in class_.__mro__ if not Interface.is_interface(class_=base)
        ]
        declared_attributes = {
            name
            for base in class_.__mro__
            if Interface.is_interface(class_=base)
            for name in inspect.get_annotations(base)
        }
        return tuple(
            sorted(
                name
                for name in declared_attributes
                if not any(
                    name in vars(base) or name in inspect.get_annotations(base)
                    for base in implementations
                )
            )
        )
