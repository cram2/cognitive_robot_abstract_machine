"""
Looks up the data access object class and alternative mapping of a class.
"""

from __future__ import annotations

import inspect
from functools import lru_cache
from typing_extensions import get_origin, Any, TYPE_CHECKING


from krrood.ormatic.exceptions import NoDAOFoundError
from krrood.patterns.exceptions import NoGenericError
from krrood.patterns.one_class_per_domain_class import OneClassPerDomainClass
from krrood.utils import recursive_subclasses

if TYPE_CHECKING:
    from krrood.patterns.dataclass_association_with_delegation import (
        DerivedAssociation,
    )
    from krrood.ormatic.data_access_objects.alternative_mappings import (
        AlternativeMapping,
    )
    from krrood.ormatic.data_access_objects.dao import DataAccessObject
    from krrood.ormatic.data_access_objects.to_dao import ToDataAccessObjectState


@lru_cache(maxsize=None)
def _get_clazz_by_original_clazz(
    base_clazz: type, original_clazz: type, excluded_clazz: type | None = None
) -> type | None:
    """
    Find a subclass that maps to a specific domain class.

    :param base_clazz: The base class to search from.
    :param original_clazz: The domain class to match.
    :param excluded_clazz: A subclass of *base_clazz* whose subclasses never match.
    :return: The matching subclass or None.
    """
    for subclass in recursive_subclasses(base_clazz):
        if excluded_clazz is not None and issubclass(subclass, excluded_clazz):
            continue
        try:
            if OneClassPerDomainClass.is_same_domain_class(
                candidate=subclass.original_class(), domain_class=original_clazz
            ):
                return subclass
        except (AttributeError, TypeError, NoGenericError):
            continue
    return None


def _maps_parametrization_of(dao_clazz: type, generic_clazz: type) -> bool:
    """
    Check whether a DAO class maps a parametrization of a bare generic class.

    :param dao_clazz: The candidate DAO class.
    :param generic_clazz: The bare generic domain class.
    :return: True if the DAO maps a parametrization (e.g. ``C[float]``) of
        ``generic_clazz``.
    """
    try:
        mapped_class = dao_clazz.original_class()
    except (AttributeError, TypeError, NoGenericError):
        return False
    return get_origin(mapped_class) is generic_clazz


@lru_cache(maxsize=None)
def _get_concrete_generic_subclass(
    base_dao: type[DataAccessObject], original_clazz: type
) -> type[DataAccessObject] | None:
    """
    Find the unique concrete DAO subclass for a bare generic domain class.

    A bare generic domain class (for example ``DerivativeMap``) maps to an empty
    polymorphic base DAO, while its parametrizations (for example
    ``DerivativeMap[float]``) map to concrete data-bearing leaf DAOs. A runtime instance
    of the bare generic carries no type argument, so it must be persisted through such a
    concrete leaf.

    :param base_dao: The DAO resolved for the bare generic class.
    :param original_clazz: The bare generic domain class.
    :return: The unique concrete leaf subclass DAO, or None when ``original_clazz`` is
        not a bare generic, ``base_dao`` already maps a parametrization, or the leaf is
        ambiguous.
    """
    if not getattr(original_clazz, "__parameters__", ()):
        return None
    if get_origin(base_dao.original_class()) is not None:
        return None

    parametrized_subclasses = [
        subclass
        for subclass in recursive_subclasses(base_dao)
        if _maps_parametrization_of(subclass, original_clazz)
    ]
    leaf_subclasses = [
        subclass
        for subclass in parametrized_subclasses
        if not any(
            other is not subclass and issubclass(other, subclass)
            for other in parametrized_subclasses
        )
    ]
    if len(leaf_subclasses) == 1:
        return leaf_subclasses[0]
    return None


@lru_cache(maxsize=None)
def get_mapping_data_access_object_class(
    original_clazz: type,
) -> type[DataAccessObject] | None:
    """
    Retrieve the DAO class that maps a domain class itself.

    Its table holds the rows of the objects of the domain class and of all its mapped
    subclasses, so a query for the domain class selects from it.

    :param original_clazz: The domain class.
    :return: The DAO class mapping the domain class, or None.
    """
    from krrood.ormatic.data_access_objects.dao import (
        DataAccessObject,
        PartDataAccessObject,
    )

    if issubclass(original_clazz, DataAccessObject):
        return original_clazz
    return _get_clazz_by_original_clazz(
        DataAccessObject,
        _resolve_alternative_mapping(original_clazz),
        PartDataAccessObject,
    )


def _resolve_alternative_mapping(original_clazz: type) -> type:
    """
    :param original_clazz: A domain class.
    :return: The alternative mapping that stores the domain class, if one does, and the
        domain class otherwise.
    """
    alternative_mapping = get_alternative_mapping(original_clazz)
    if alternative_mapping is None:
        return original_clazz
    return alternative_mapping


@lru_cache(maxsize=None)
def get_data_access_object_class(
    original_clazz: type, expected_type: type | None = None
) -> type[DataAccessObject] | None:
    """
    Retrieve the DAO class for a domain class.

    :param original_clazz: The domain class.
    :param expected_type: The expected domain type (from relationship).
    :return: The corresponding DAO class or None.
    """
    from krrood.ormatic.data_access_objects.dao import (
        DataAccessObject,
        PartDataAccessObject,
    )

    mapping_dao = get_mapping_data_access_object_class(original_clazz)
    if mapping_dao is original_clazz:
        return mapping_dao
    mapped_clazz = _resolve_alternative_mapping(original_clazz)
    expected_dao = (
        None
        if expected_type is None
        else _get_clazz_by_original_clazz(
            DataAccessObject, expected_type, PartDataAccessObject
        )
    )

    # If the actual class is the same as the origin of the expected type,
    # the expected type is more specific (likely a parametrized generic)
    # and we should prefer it.
    if expected_dao is not None and mapped_clazz == get_origin(expected_type):
        return expected_dao

    # Try the actual class first.
    # This is important for polymorphic inheritance to get the most specific DAO.
    if mapping_dao is not None:
        concrete_dao = _get_concrete_generic_subclass(mapping_dao, mapped_clazz)
        return concrete_dao if concrete_dao is not None else mapping_dao

    # Fallback to the expected type if provided.
    return expected_dao


@lru_cache(maxsize=None)
def get_part_class(original_clazz: type) -> type | None:
    """
    :param original_clazz: A domain class.
    :return: The part class holding rows of the domain class's table for objects of
        other classes, which only an open class has; None for a closed class.
    """
    from krrood.ormatic.data_access_objects.dao import PartDataAccessObject

    return _get_clazz_by_original_clazz(PartDataAccessObject, original_clazz)


def clear_dao_lookup_caches() -> None:
    """
    Clear all caches that map domain classes to DAO classes.

    This has to be called whenever a new DataAccessObject or AlternativeMapping subclass
    is created, since previously failed lookups (cached as None) would otherwise stay
    stale forever.
    """
    _get_clazz_by_original_clazz.cache_clear()
    _get_concrete_generic_subclass.cache_clear()
    get_mapping_data_access_object_class.cache_clear()
    get_data_access_object_class.cache_clear()
    get_alternative_mapping.cache_clear()
    get_part_class.cache_clear()


@lru_cache(maxsize=None)
def get_alternative_mapping(
    original_clazz: type,
) -> type[AlternativeMapping] | None:
    """
    Retrieve the alternative mapping for a domain class.

    :param original_clazz: The domain class.
    :return: The corresponding alternative mapping or None.
    """
    from krrood.ormatic.data_access_objects.alternative_mappings import (
        AlternativeMapping,
    )

    return AlternativeMapping.class_bound_to(domain_class=original_clazz)


def to_data_access_object(
    *,
    source_object: Any,
    state: ToDataAccessObjectState | None = None,
    stored_alongside: tuple[type[DerivedAssociation], ...] = (),
) -> DataAccessObject:
    """
    Convert an object to its corresponding DAO.

    :param source_object: The object to convert.
    :param state: The conversion state.
    :param stored_alongside: The families of derived associations whose class of each
        converted object is built from that object and stored with it; ignored when a
        state is given, which carries its own.
    :return: The converted DAO instance.
    :raises NoDAOFoundError: If no DAO maps the class of the object.
    """
    from krrood.ormatic.data_access_objects.to_dao import ToDataAccessObjectState

    data_access_object_class = get_data_access_object_class(type(source_object))
    if data_access_object_class is None:
        raise NoDAOFoundError(obj=source_object)
    state = state or ToDataAccessObjectState(stored_alongside=stored_alongside)
    return data_access_object_class.to_data_access_object(
        source_object=source_object, state=state
    )
