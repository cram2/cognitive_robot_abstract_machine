"""
Adding the values of columns up in groups of columns that lie anywhere, for every array
backend; the Python Array API standard does not define it.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass
from types import ModuleType

import array_api_compat
import numpy as np
from array_api_compat import is_jax_namespace, is_torch_namespace

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.backend_operation import (
    BackendOperation,
)

# %% scatter addition


@dataclass(kw_only=True)
class ScatterAddition(BackendOperation):
    """
    Adds every column of an array to the column of the result it belongs to.
    """

    @property
    def is_faster_than_gathering(self) -> bool:
        """
        :return: Whether this backend adds scattered columns up faster than it gathers
            the columns of every group and sums them.
        """
        return False

    def sums_of_groups(
        self, *, values: BackendArray, groups: BackendArray, number_of_groups: int
    ) -> BackendArray:
        """
        :param values: The values to add up, the columns in the last axis.
        :param groups: The group of every column, on the device of the values.
        :param number_of_groups: The number of groups.
        :return: The sum of every group in the last axis, zero for a group without
            columns.
        """
        sums = self.zeros_of_groups(values=values, number_of_groups=number_of_groups)
        np.add.at(sums, (..., groups), values)
        return sums

    def zeros_of_groups(
        self, *, values: BackendArray, number_of_groups: int
    ) -> BackendArray:
        """
        :param values: The values to add up, the columns in the last axis.
        :param number_of_groups: The number of groups.
        :return: A zero for every group, of the type and on the device of the values.
        """
        return self.namespace.zeros(
            tuple(values.shape[:-1]) + (number_of_groups,),
            dtype=values.dtype,
            device=array_api_compat.device(values),
        )


# %% backends


@dataclass(kw_only=True)
class JaxScatterAddition(ScatterAddition):
    """
    The scatter addition of jax arrays.
    """

    @classmethod
    def supports(cls, *, namespace: ModuleType) -> bool:
        """
        :meth:`BackendOperation.supports` for jax.
        """
        return is_jax_namespace(namespace)

    @property
    def is_faster_than_gathering(self) -> bool:
        """
        :attr:`ScatterAddition.is_faster_than_gathering` for jax, which is with
        gradients on every device.
        """
        return True

    def sums_of_groups(
        self, *, values: BackendArray, groups: BackendArray, number_of_groups: int
    ) -> BackendArray:
        """
        :meth:`ScatterAddition.sums_of_groups` for jax arrays.
        """
        sums = self.zeros_of_groups(values=values, number_of_groups=number_of_groups)
        return sums.at[..., groups].add(values)


@dataclass(kw_only=True)
class TorchScatterAddition(ScatterAddition):
    """
    The scatter addition of torch tensors.
    """

    @classmethod
    def supports(cls, *, namespace: ModuleType) -> bool:
        """
        :meth:`BackendOperation.supports` for torch.
        """
        return is_torch_namespace(namespace)

    @property
    def is_faster_than_gathering(self) -> bool:
        """
        :attr:`ScatterAddition.is_faster_than_gathering` for torch, which is.
        """
        return True

    def sums_of_groups(
        self, *, values: BackendArray, groups: BackendArray, number_of_groups: int
    ) -> BackendArray:
        """
        :meth:`ScatterAddition.sums_of_groups` for torch tensors.
        """
        sums = self.zeros_of_groups(values=values, number_of_groups=number_of_groups)
        return sums.scatter_add(-1, groups.expand(values.shape), values)
