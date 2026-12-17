"""
Families of classes in which every class is bound to one domain class, and a domain
class has at most one class of the family.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from functools import lru_cache

from typing_extensions import Any, Self

from krrood.patterns.exceptions import SeveralClassesForOneDomainClass
from krrood.utils import recursive_subclasses

# %% one class per domain class


class OneClassPerDomainClass(ABC):
    """
    A family of classes, each bound to the domain class it describes, of which a domain
    class has at most one; the family is the class the lookups are called on.
    """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Forget the classes found so far, which a new class of a family may change.
        """
        super().__init_subclass__(**kwargs)
        OneClassPerDomainClass._classes_bound_to.cache_clear()

    @classmethod
    @abstractmethod
    def bound_domain_class(cls) -> type | None:
        """
        :return: The domain class this class is bound to; ``None`` for a class of the
            family that binds none, such as an abstract intermediate class.
        """

    @classmethod
    def class_bound_to(cls, *, domain_class: type) -> type[Self] | None:
        """
        :param domain_class: A domain class.
        :return: The class of this family bound to exactly that class; ``None`` if
            there is none.
        :raises SeveralClassesForOneDomainClass: If several classes of this family are
            bound to it.
        """
        claimants = OneClassPerDomainClass._classes_bound_to(
            family=cls, domain_class=domain_class
        )
        if len(claimants) > 1:
            raise SeveralClassesForOneDomainClass(
                family=cls, domain_class=domain_class, claimants=claimants
            )
        return claimants[0] if claimants else None

    @classmethod
    def class_for(cls, *, domain_class: type) -> type[Self] | None:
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
