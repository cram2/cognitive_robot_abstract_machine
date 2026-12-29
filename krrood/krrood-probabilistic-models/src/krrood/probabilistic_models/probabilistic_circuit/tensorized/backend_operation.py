"""
Operations that the Python Array API standard does not define, implemented once per
array backend that needs its own.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass
from types import ModuleType

from array_api_compat import array_namespace
from typing_extensions import Any, Collection, Self

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
)

# %% backend operation


@dataclass(kw_only=True)
class BackendOperation:
    """
    An operation whose direct subclasses implement it for the backends they support, and
    which itself implements it for every other backend.
    """

    namespace: ModuleType
    """
    The Array API namespace of the backend.
    """

    @classmethod
    def from_arrays(cls, *, arrays: Collection[BackendArray], **fields: Any) -> Self:
        """
        :param arrays: Arrays of one backend.
        :param fields: The fields the operation has besides its namespace.
        :return: The operation of the direct subclass that supports that backend, this
            class if none does.
        """
        namespace = array_namespace(*arrays)
        for subclass in cls.__subclasses__():
            if subclass.supports(namespace=namespace):
                return subclass(namespace=namespace, **fields)
        return cls(namespace=namespace, **fields)

    @classmethod
    def supports(cls, *, namespace: ModuleType) -> bool:
        """
        :param namespace: An Array API namespace.
        :return: Whether this class implements the operation for that backend.
        """
        return False
