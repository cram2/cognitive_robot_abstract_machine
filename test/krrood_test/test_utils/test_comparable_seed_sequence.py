"""
Tests of the seed sequence that compares by value.
"""

from __future__ import annotations

# %% imports
import numpy as np

from krrood.adapters.seed_sequence import ComparableSeedSequence


# %% equality


def test_seed_sequences_of_the_same_entropy_and_spawn_key_are_equal():
    """
    Equal seed sequences generate the same numbers, so they compare and hash alike.
    """
    first = ComparableSeedSequence([1, 2], spawn_key=(3,))
    second = ComparableSeedSequence([1, 2], spawn_key=(3,))

    assert first == second
    assert hash(first) == hash(second)
    np.testing.assert_array_equal(first.generate_state(4), second.generate_state(4))


def test_seed_sequences_of_another_spawn_key_differ():
    """
    A child of a seed sequence generates other numbers than its parent, so it differs.
    """
    assert ComparableSeedSequence(1) != ComparableSeedSequence(1, spawn_key=(0,))


def test_a_comparable_seed_sequence_equals_a_numpy_one_of_the_same_state():
    """
    The comparison reads the state of any numpy seed sequence.
    """
    assert ComparableSeedSequence(1) == np.random.SeedSequence(1)
