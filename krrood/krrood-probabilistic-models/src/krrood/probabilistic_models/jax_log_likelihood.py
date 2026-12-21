"""
The log-likelihood of a layered circuit with jax parameters, compiled by :func:`jax.jit`
into one program for every shape of events.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass
from functools import cached_property

import jax
from typing_extensions import Callable

from krrood.probabilistic_models.probabilistic_circuit.tensorized.layered_probabilistic_circuit import (
    LayeredProbabilisticCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.query_cache import (
    ReleasingQueryCache,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    SampleArray,
)

# %% compiled log-likelihood


@dataclass(kw_only=True)
class CompiledLogLikelihood:
    """
    :meth:`LayeredProbabilisticCircuit.log_likelihood` of a circuit with jax parameters,
    compiled once for every shape of events and reused for every later call.
    """

    circuit: LayeredProbabilisticCircuit
    """
    The circuit, with jax parameters.
    """

    @cached_property
    def compiled(self) -> Callable[..., jax.Array]:
        """
        :meth:`log_likelihood_under_parameters`, compiled.
        """
        return jax.jit(self.log_likelihood_under_parameters)

    def log_likelihood_under_parameters(
        self, *, parameters: list[jax.Array], events: jax.Array
    ) -> jax.Array:
        """
        :param parameters: Arrays in the order and with the shapes of the circuit's
            :attr:`~krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base.Layer.circuit_parameters`.
        :param events: Events as the circuit reads them.
        :return: The log-likelihood of every event under the circuit with these
            parameters.
        """
        root = self.circuit.root.copy_with_circuit_parameters(parameters=parameters)
        return root.log_likelihood_of_nodes(
            events=events, cache=ReleasingQueryCache.from_root(root=root)
        )[:, 0]

    def log_likelihood(self, *, events: SampleArray) -> jax.Array:
        """
        :param events: Events as the circuit reads them.
        :return: The log-likelihood of every event under the circuit.
        """
        return self.compiled(
            parameters=self.circuit.root.circuit_parameters,
            events=events,
        )
