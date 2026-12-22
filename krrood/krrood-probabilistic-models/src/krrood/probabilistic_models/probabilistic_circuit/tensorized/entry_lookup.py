"""
Reading one entry per column of a matrix in every row of a result, for every array
backend; what the Python Array API standard defines for it guards against negative
positions, at the size of the result.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass
from types import ModuleType

from array_api_compat import is_torch_namespace

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.backend_operation import (
    BackendOperation,
)

# %% entry lookup


@dataclass(kw_only=True)
class EntryLookup(BackendOperation):
    """
    Reads entries of a matrix at one row per column, as the Array API does.
    """

    def entries_at_rows(
        self, *, matrix: BackendArray, rows: BackendArray
    ) -> BackendArray:
        """
        :param matrix: The matrix to read from, shape (#rows, #columns).
        :param rows: The row to read in every column, shape (#results, #columns), none
            of them negative.
        :return: The entries, the shape of ``rows``.
        """
        return self.namespace.take_along_axis(matrix, rows, axis=0)


# %% backends


@dataclass(kw_only=True)
class TorchEntryLookup(EntryLookup):
    """
    The entry lookup of torch tensors.
    """

    @classmethod
    def supports(cls, *, namespace: ModuleType) -> bool:
        """
        :meth:`BackendOperation.supports` for torch.
        """
        return is_torch_namespace(namespace)

    def entries_at_rows(
        self, *, matrix: BackendArray, rows: BackendArray
    ) -> BackendArray:
        """
        :meth:`EntryLookup.entries_at_rows` for torch tensors, without guards.
        """
        return matrix.gather(0, rows)
