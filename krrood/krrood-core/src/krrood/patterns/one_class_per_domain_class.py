"""
Families of classes in which every class is bound to one domain class, and a domain
class has at most one class of the family.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from functools import lru_cache

from typing_extensions import Any, Generic, Self, TypeVar

from krrood.patterns.exceptions import SeveralClassesForOneDomainClass
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.utils import recursive_subclasses

# %% one class per domain class

TDomainClass = TypeVar("TDomainClass")
"""
The domain class a :class:`OneClassPerDomainClass` is bound to.
"""


class OneClassPerDomainClass(Generic[TDomainClass], SubClassSafeGeneric, ABC):
    """
    A family of classes, each bound to the domain class it describes by binding its type
    parameter, of which a domain class has at most one; the family is the class the
    lookups are called on.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Refuse a new class bound to a domain class that its family already binds, and
        forget the classes found so far, which an accepted class may change.

        :raises SeveralClassesForOneDomainClass: If another class of the family is bound
            to the same domain class.
        """
        super().__init_subclass__(**kwargs)
        domain_class = cls.bound_domain_class()
        family = None if domain_class is None else cls.family_root()
        if family is not None:
            family._single_claimant(
                domain_class=domain_class,
                claimants=OneClassPerDomainClass._find_classes_bound_to(
                    family=family, domain_class=domain_class
                ),
            )
        OneClassPerDomainClass._classes_bound_to.cache_clear()

    @classmethod
    @abstractmethod
    def family_root(cls) -> type[OneClassPerDomainClass] | None:
        """
        :return: The class whose subclasses form the family this class belongs to, in
            which a domain class has at most one class; ``None`` for a class that
            belongs to no family yet, such as a base of several families.
        """

    @classmethod
    def bound_domain_class(cls) -> type | None:
        """
        :return: The domain class this class is bound to; ``None`` for a class of the
            family that binds none, such as an abstract intermediate class.
        """
        if not cls.binds_generic_parameter(parameter=TDomainClass):
            return None
        return cls.get_type_of_generic_parameter(parameter=TDomainClass)

    @classmethod
    def class_bound_to(cls, *, domain_class: type) -> type[Self] | None:
        """
        :param domain_class: A domain class.
        :return: The class of this family bound to exactly that class; ``None`` if
            there is none.
        :raises SeveralClassesForOneDomainClass: If several classes of this family are
            bound to it.
        """
        return cls._single_claimant(
            domain_class=domain_class,
            claimants=OneClassPerDomainClass._classes_bound_to(
                family=cls, domain_class=domain_class
            ),
        )

    @classmethod
    def _single_claimant(
        cls, *, domain_class: type, claimants: tuple[type[Self], ...]
    ) -> type[Self] | None:
        """
        :param domain_class: A domain class.
        :param claimants: The classes of this family bound to it.
        :return: The one claimant; ``None`` if there is none.
        :raises SeveralClassesForOneDomainClass: If there are several.
        """
        if len(claimants) > 1:
            raise SeveralClassesForOneDomainClass(
                family=cls, domain_class=domain_class, claimants=claimants
            )
        return claimants[0] if claimants else None

    @classmethod
    def nearest_bound_class(cls, *, domain_class: type) -> type[Self] | None:
        """
        :param domain_class: A domain class.
        :return: The class of this family bound to the class or to its nearest
            ancestor; ``None`` if there is none.
        :raises SeveralClassesForOneDomainClass: If several classes of this family are
            bound to that class or ancestor.
        """
        for ancestor in domain_class.__mro__:
            bound_class = cls.class_bound_to(domain_class=ancestor)
            if bound_class is not None:
                return bound_class
        return None

    @staticmethod
    @lru_cache(maxsize=None)
    def _classes_bound_to(
        *, family: type[OneClassPerDomainClass], domain_class: type
    ) -> tuple[type[OneClassPerDomainClass], ...]:
        """
        :return: What :meth:`_find_classes_bound_to` finds, kept until a class joins a
            family.
        """
        return OneClassPerDomainClass._find_classes_bound_to(
            family=family, domain_class=domain_class
        )

    @staticmethod
    def _find_classes_bound_to(
        *, family: type[OneClassPerDomainClass], domain_class: type
    ) -> tuple[type[OneClassPerDomainClass], ...]:
        """
        :param family: The family to look in.
        :param domain_class: A domain class.
        :return: The classes of the family bound to exactly that class, each once, also
            when it inherits the family along several paths.
        """
        return tuple(
            subclass
            for subclass in dict.fromkeys(recursive_subclasses(family))
            if OneClassPerDomainClass.is_same_domain_class(
                candidate=subclass.bound_domain_class(), domain_class=domain_class
            )
        )

    @staticmethod
    def is_same_domain_class(*, candidate: type | None, domain_class: type) -> bool:
        """
        Whether *candidate* is *domain_class*, also when one of them was defined by a
        module run as a process's entry point (``__main__``, or ``__mp_main__`` in a
        worker of multiprocessing), which is matched by defining file and qualified
        name.

        :param candidate: A class, or ``None`` for no class.
        :param domain_class: The domain class being resolved.
        :return: Whether they are the same domain class.
        """
        if candidate is None:
            return False
        if candidate == domain_class:
            return True
        if not {"__main__", "__mp_main__"} & {
            candidate.__module__,
            domain_class.__module__,
        }:
            return False
        if candidate.__qualname__ != domain_class.__qualname__:
            return False
        return inspect.getfile(candidate) == inspect.getfile(domain_class)
