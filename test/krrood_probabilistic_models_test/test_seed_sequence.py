"""
Tests of the seed sequence that is a value.
"""

from __future__ import annotations

# %% imports
import numpy as np

from krrood.adapters.json_serializer import from_json, to_json
from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence


# %% equality


def test_equal_seed_sequences_generate_the_same_numbers():
    """
    Equal seed sequences compare and hash alike and start the same numbers.
    """
    first = ComparableSeedSequence(entropy=(1, 2), spawn_key=(3,))
    second = ComparableSeedSequence(entropy=(1, 2), spawn_key=(3,))

    assert first == second
    assert hash(first) == hash(second)
    np.testing.assert_array_equal(
        first.random_number_generator().random(4),
        second.random_number_generator().random(4),
    )


# %% numpy


def test_the_numpy_seed_sequence_generates_the_numbers_numpy_does():
    """
    The state is the one numpy reads, so the numbers are numpy's for the same arguments.
    """
    seed_sequence = ComparableSeedSequence(entropy=(1, 2), spawn_key=(3,), pool_size=8)

    np.testing.assert_array_equal(
        seed_sequence.numpy_seed_sequence().generate_state(4),
        np.random.SeedSequence([1, 2], spawn_key=(3,), pool_size=8).generate_state(4),
    )


def test_every_generator_starts_at_the_same_numbers():
    """
    A new generator repeats the numbers of the one before it.
    """
    seed_sequence = ComparableSeedSequence(entropy=(3,))

    np.testing.assert_array_equal(
        seed_sequence.random_number_generator().random(4),
        seed_sequence.random_number_generator().random(4),
    )


# %% children


def test_the_children_are_the_ones_numpy_spawns_first():
    """
    The children generate the numbers of the first children numpy spawns.
    """
    children = ComparableSeedSequence(entropy=(3,)).children(number=2)
    spawned = np.random.SeedSequence(3).spawn(2)

    for child, numpy_child in zip(children, spawned, strict=True):
        np.testing.assert_array_equal(
            child.numpy_seed_sequence().generate_state(4), numpy_child.generate_state(4)
        )


def test_the_children_are_the_same_on_every_call():
    """
    Deriving children leaves nothing behind that changes the next call.
    """
    seed_sequence = ComparableSeedSequence(entropy=(3,))

    assert seed_sequence.children(number=2) == seed_sequence.children(number=2)


def test_the_children_generate_other_numbers_than_each_other():
    """
    Every child is an independent stream.
    """
    [first, second] = ComparableSeedSequence(entropy=(3,)).children(number=2)

    assert first.integer_seed() != second.integer_seed()


# %% serialization


def test_a_seed_sequence_is_read_back_from_its_json():
    """
    The JSON of a seed sequence reads back as an equal one, its tuples kept tuples.
    """
    seed_sequence = ComparableSeedSequence(entropy=(1, 2), spawn_key=(3,))

    assert from_json(to_json(seed_sequence)) == seed_sequence
