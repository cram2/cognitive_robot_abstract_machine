"""
Repeating a step a fixed number of times, for every array backend, so that a compiling
backend compiles the step once rather than once per repetition; the Python Array API
standard does not define it.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass
from types import ModuleType

from array_api_compat import is_jax_namespace
from typing_extensions import Callable, TypeVar

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.backend_operation import (
    BackendOperation,
)

# %% step repetition

State = TypeVar("State")
"""
The arrays a step reads and returns.
"""


@dataclass(kw_only=True)
class StepRepetition(BackendOperation):
    """
    Repeats a step in a Python loop, for a backend that runs every operation as it is
    called.
    """

    def repeated(
        self, *, step: Callable[[State], State], times: int, start: State
    ) -> State:
        """
        :param step: A function from a state to the next, which keeps the shapes and the
            types of the arrays of the state.
        :param times: The number of steps.
        :param start: The state before the first step.
        :return: The state after the steps.
        """
        state = start
        for _ in range(times):
            state = step(state)
        return state


# %% backends


@dataclass(kw_only=True)
class JaxStepRepetition(StepRepetition):
    """
    The step repetition of jax arrays, one loop of the compiled program.
    """

    @classmethod
    def supports(cls, *, namespace: ModuleType) -> bool:
        """
        :meth:`BackendOperation.supports` for jax.
        """
        return is_jax_namespace(namespace)

    def repeated(
        self, *, step: Callable[[State], State], times: int, start: State
    ) -> State:
        """
        :meth:`StepRepetition.repeated` as a :func:`jax.lax.fori_loop`, which compiles
        the step once.
        """
        # jax is optional, see the core boundary in pyproject.toml
        import jax

        return jax.lax.fori_loop(0, times, lambda _, state: step(state), start)
