"""
The matrix product in the full precision of its floating point type, which some array
backends lower on graphics processors unless asked not to.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass
from types import ModuleType

from array_api_compat import is_jax_namespace

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.backend_operation import (
    BackendOperation,
)

# %% matrix product


@dataclass(kw_only=True)
class FullPrecisionMatrixProduct(BackendOperation):
    """
    Multiplies matrices as the Array API does, for a backend whose matrix product keeps
    the full precision of the floating point type.
    """

    def matrix_product(
        self, *, first: BackendArray, second: BackendArray
    ) -> BackendArray:
        """
        :param first: The left factor, shape (..., #rows, #inner).
        :param second: The right factor, shape (..., #inner, #columns).
        :return: Their matrix product, every term in the precision of the factors.
        """
        return self.namespace.matmul(first, second)


# %% backends


@dataclass(kw_only=True)
class JaxFullPrecisionMatrixProduct(FullPrecisionMatrixProduct):
    """
    The matrix product of jax arrays, which jax computes in a lower precision on recent
    graphics processors by default.
    """

    @classmethod
    def supports(cls, *, namespace: ModuleType) -> bool:
        """
        :meth:`BackendOperation.supports` for jax.
        """
        return is_jax_namespace(namespace)

    def matrix_product(
        self, *, first: BackendArray, second: BackendArray
    ) -> BackendArray:
        """
        :meth:`FullPrecisionMatrixProduct.matrix_product` for jax arrays, at the highest
        precision jax offers.
        """
        return self.namespace.matmul(first, second, precision="highest")
