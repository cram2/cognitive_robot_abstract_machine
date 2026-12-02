"""
Tests of the random numbers a seeded object derives from its seed sequence.
"""

from __future__ import annotations

# %% imports
import numpy as np

from krrood.adapters.seed_sequence import ComparableSeedSequence
from krrood.probabilistic_models.depends_on_seed_sequence import DependsOnSeedSequence


# %% generators


def test_every_generator_starts_at_the_same_numbers():
    """
    A new generator repeats the numbers of the one before it.
    """
    seeded = DependsOnSeedSequence(seed_sequence=ComparableSeedSequence(3))

    np.testing.assert_array_equal(
        seeded.random_number_generator().random(4),
        seeded.random_number_generator().random(4),
    )


# %% children


def test_the_children_are_the_same_on_every_call_and_leave_the_parent_unchanged():
    """
    Deriving children neither spawns from nor changes the seed sequence.
    """
    seeded = DependsOnSeedSequence(seed_sequence=ComparableSeedSequence(3))

    first = seeded.child_seed_sequences(number=2)
    second = seeded.child_seed_sequences(number=2)

    assert first == second
    assert seeded.seed_sequence.n_children_spawned == 0
    assert seeded.seed_sequence == ComparableSeedSequence(3)


def test_the_children_are_the_ones_numpy_spawns():
    """
    The children generate the numbers of the children numpy spawns from the sequence.
    """
    seeded = DependsOnSeedSequence(seed_sequence=ComparableSeedSequence(3))

    assert seeded.child_seed_sequences(number=2) == np.random.SeedSequence(3).spawn(2)


def test_the_children_generate_other_numbers_than_each_other():
    """
    Every child is an independent stream.
    """
    [first, second] = DependsOnSeedSequence(
        seed_sequence=ComparableSeedSequence(3)
    ).child_seed_sequences(number=2)

    assert not np.array_equal(first.generate_state(4), second.generate_state(4))
