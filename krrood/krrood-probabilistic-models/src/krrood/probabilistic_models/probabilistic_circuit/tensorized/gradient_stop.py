"""
Keeping values out of the gradient, for every array backend that differentiates
automatically; the Python Array API standard does not define it.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass
from types import ModuleType

from array_api_compat import is_jax_namespace, is_torch_namespace

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.backend_operation import (
    BackendOperation,
)

# %% gradient stop


@dataclass(kw_only=True)
class GradientStop(BackendOperation):
    """
    Treats values as constants of automatic differentiation, for a backend that does
    not differentiate: the values stay as they are.
    """

    def stop_gradient(self, *, values: BackendArray) -> BackendArray:
        """
        :param values: Arrays of the backend.
        :return: The same values, which automatic differentiation treats as constants.
        """
        return values


# %% backends


@dataclass(kw_only=True)
class JaxGradientStop(GradientStop):
    """
    The gradient stop of jax arrays.
    """

    @classmethod
    def supports(cls, *, namespace: ModuleType) -> bool:
        """
        :meth:`BackendOperation.supports` for jax.
        """
        return is_jax_namespace(namespace)

    def stop_gradient(self, *, values: BackendArray) -> BackendArray:
        """
        :meth:`GradientStop.stop_gradient` for jax arrays.
        """
        # jax is optional, see the core boundary in pyproject.toml
        import jax

        return jax.lax.stop_gradient(values)


@dataclass(kw_only=True)
class TorchGradientStop(GradientStop):
    """
    The gradient stop of torch tensors.
    """

    @classmethod
    def supports(cls, *, namespace: ModuleType) -> bool:
        """
        :meth:`BackendOperation.supports` for torch.
        """
        return is_torch_namespace(namespace)

    def stop_gradient(self, *, values: BackendArray) -> BackendArray:
        """
        :meth:`GradientStop.stop_gradient` for torch tensors, detached from their graph.
        """
        return values.detach()
