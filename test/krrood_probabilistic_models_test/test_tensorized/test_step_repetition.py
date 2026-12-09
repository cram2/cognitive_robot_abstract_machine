"""
Tests of repeating a step a fixed number of times on every array backend.
"""

from __future__ import annotations

# %% imports
import jax
import jax.numpy as jnp
import numpy as np

from krrood.probabilistic_models.probabilistic_circuit.tensorized.step_repetition import (
    JaxStepRepetition,
    StepRepetition,
)

# %% repetition


def test_repeating_a_step_applies_it_the_given_number_of_times(array_backend):
    """
    Every backend returns the state after the steps, in arrays of its own.
    """
    start = (array_backend.asarray([1.0, 2.0]), array_backend.asarray([0.0, 0.0]))
    halved, counted = StepRepetition.from_arrays(arrays=list(start)).repeated(
        step=lambda state: (state[0] / 2, state[1] + 1),
        times=3,
        start=start,
    )
    np.testing.assert_allclose(np.asarray(halved), [0.125, 0.25])
    np.testing.assert_allclose(np.asarray(counted), [3.0, 3.0])


def test_jax_repeats_a_step_inside_a_compiled_function():
    """
    Jax repeats a step as one loop, which a compiled function traces once.
    """
    repetition = StepRepetition.from_arrays(arrays=[jnp.zeros(1)])
    assert type(repetition) is JaxStepRepetition
    compiled = jax.jit(
        lambda start: repetition.repeated(
            step=lambda state: state * 2, times=10, start=start
        )
    )
    np.testing.assert_allclose(np.asarray(compiled(jnp.ones(2))), [1024.0, 1024.0])
