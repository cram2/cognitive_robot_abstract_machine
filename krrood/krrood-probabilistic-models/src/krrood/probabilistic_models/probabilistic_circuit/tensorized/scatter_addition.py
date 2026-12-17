"""
Adding up columns that lie scattered over an array and belong to one sum each, the way
every array backend does it fastest; the Python Array API standard only gathers them.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass
from types import ModuleType

import array_api_compat
from array_api_compat import is_jax_namespace, is_torch_namespace
from typing_extensions import Callable

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
    NodeIndices,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.backend_operation import (
    BackendOperation,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.structure_array_copies import (
    StructureArrayCopies,
)

# %% scatter addition


@dataclass(kw_only=True)
class ScatterAddition(BackendOperation):
    """
    Adds every column of an array to the one sum it belongs to, for a backend that is
    fastest at gathering the columns of every sum first.
    """

    groups: NodeIndices
    """
    The sum every column belongs to.
    """

    number_of_groups: int
    """
    The number of sums.
    """

    structure_array_copies: StructureArrayCopies
    """
    The copies of :attr:`groups` on the devices of the values.
    """

    def sums_of_groups(
        self,
        *,
        values: BackendArray,
        gathered_sums: Callable[[BackendArray], BackendArray],
    ) -> BackendArray:
        """
        :param values: The values to add up, the columns in the last axis.
        :param gathered_sums: Computes the result from the values by gathering.
        :return: The sums in the last axis, zero for one without columns.
        """
        return gathered_sums(values)

    def zeros_of_groups(self, *, values: BackendArray) -> BackendArray:
        """
        :param values: The values to add up, the columns in the last axis.
        :return: A zero for every sum, of the type and on the device of the values.
        """
        return self.namespace.zeros(
            tuple(values.shape[:-1]) + (self.number_of_groups,),
            dtype=values.dtype,
            device=array_api_compat.device(values),
        )


# %% backends


@dataclass(kw_only=True)
class JaxScatterAddition(ScatterAddition):
    """
    The scatter addition of jax arrays, which gathers where no gradient is taken.
    """

    @classmethod
    def supports(cls, *, namespace: ModuleType) -> bool:
        """
        :meth:`BackendOperation.supports` for jax.
        """
        return is_jax_namespace(namespace)

    def sums_of_groups(
        self,
        *,
        values: BackendArray,
        gathered_sums: Callable[[BackendArray], BackendArray],
    ) -> BackendArray:
        """
        :meth:`ScatterAddition.sums_of_groups` for jax arrays, differentiable in reverse
        mode only.
        """
        # jax is optional, see the core boundary in pyproject.toml
        import jax

        sums = jax.custom_vjp(gathered_sums)
        sums.defvjp(
            lambda columns: (
                self.zeros_of_groups(values=columns).at[..., self.groups].add(columns),
                None,
            ),
            lambda _, gradient: (gradient[..., self.groups],),
        )
        return sums(values)


@dataclass(kw_only=True)
class TorchScatterAddition(ScatterAddition):
    """
    The scatter addition of torch tensors, which never gathers.
    """

    @classmethod
    def supports(cls, *, namespace: ModuleType) -> bool:
        """
        :meth:`BackendOperation.supports` for torch.
        """
        return is_torch_namespace(namespace)

    def sums_of_groups(
        self,
        *,
        values: BackendArray,
        gathered_sums: Callable[[BackendArray], BackendArray],
    ) -> BackendArray:
        """
        :meth:`ScatterAddition.sums_of_groups` for torch tensors.
        """
        groups = self.structure_array_copies.placed(array=self.groups, values=values)
        return self.zeros_of_groups(values=values).scatter_add(
            -1, groups.expand(values.shape), values
        )
