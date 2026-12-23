"""
Lookups of a class's wrapped fields and their types in the symbol graph's class diagram.
"""

import inspect
from types import NoneType

from typing_extensions import TypeVar

import logging

logger = logging.getLogger(__name__)

try:
    from krrood.symbolic_math.symbolic_math import Scalar as SymbolicScalar
except ImportError as e:
    # This was added because casadi (used by symbolic_math) has no distribution for Windows platform.
    SymbolicScalar = NoneType
    logger.debug(f"SymbolicScalar is not available, importing it raised an error : {e}")

from krrood.class_diagrams.exceptions import (
    CouldNotResolveType,
)
from krrood.class_diagrams.utils import get_type_hints_of_object
from krrood.symbol_graph.symbol_graph import SymbolGraph


def get_method_return_type(owner_class: type, method_name: str) -> type | None:
    """
    :param owner_class: The class that owns the method.
    :param method_name: The name of the method.
    :return: The type the method is annotated to return, or ``None`` when *owner_class* has
        no such method, the method carries no return annotation, or that annotation cannot
        be resolved.
    """
    if owner_class is None:
        return None
    method = inspect.getattr_static(owner_class, method_name, None)
    if not inspect.isfunction(method):
        return None
    try:
        return get_type_hints_of_object(method).get("return")
    except CouldNotResolveType:
        return None


def get_field_type_endpoint(owner_class: type, field_name: str) -> type | None:
    """
    :param owner_class: The class of that owns the field.
    :param field_name: The name of the field.
    :return: The type of the field from the class diagram; ``type[X]`` for a field
        holding a class.
    """
    if owner_class is None:
        return None
    if isinstance(owner_class, TypeVar):
        owner_class = owner_class.__bound__
        if owner_class is None:
            return None
    wrapped_field = SymbolGraph().class_diagram.find_field(
        clazz=owner_class, name=field_name
    )
    if wrapped_field is None:
        # Static (non-triggering) lookup across the MRO, so a property inherited from a
        # base class resolves the same as one declared directly on ``owner_class``.
        try:
            prop = inspect.getattr_static(owner_class, field_name)
        except AttributeError:
            prop = None
        if not isinstance(prop, property) or prop.fget is None:
            return None
        try:
            return_type = get_type_hints_of_object(prop.fget).get("return")
        except CouldNotResolveType:
            return None
        if return_type is None:
            return None

        # TODO: Why do we have a special handling for this?
        if (SymbolicScalar is not NoneType and return_type is SymbolicScalar) or (
            isinstance(return_type, type) and issubclass(return_type, SymbolicScalar)
        ):
            return float
        return return_type
    if wrapped_field.is_type_type:
        return wrapped_field.resolved_type
    try:
        return wrapped_field.type_endpoint
    except (AttributeError, RuntimeError):
        return None
