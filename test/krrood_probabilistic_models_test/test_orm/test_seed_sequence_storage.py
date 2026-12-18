"""
Tests that a seed sequence stored in a database is loaded back equal to the original.
"""

from __future__ import annotations

# %% imports
import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from krrood.ormatic.data_access_objects.helper import to_data_access_object
from krrood.probabilistic_models.learning.parameters.training_schedule import (
    MiniBatches,
)
from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence

# %% seed sequences


@pytest.mark.parametrize(
    "seed_sequence",
    [
        ComparableSeedSequence(entropy=(69,)),
        ComparableSeedSequence(entropy=(1, 2, 3), spawn_key=(4, 5), pool_size=8),
    ],
    ids=["one word of entropy", "entropy words, spawn key and pool size"],
)
def test_the_seed_sequence_of_mini_batches_is_loaded_equal(
    session: Session, seed_sequence: ComparableSeedSequence
) -> None:
    """
    The seed sequence of stored mini-batches is loaded back equal, its entropy and spawn
    key as tuples.
    """
    from krrood.probabilistic_models.orm.ormatic_interface import MiniBatchesDAO

    mini_batches = MiniBatches(batch_size=16, seed_sequence=seed_sequence)

    session.add(to_data_access_object(source_object=mini_batches))
    session.commit()
    loaded = session.scalars(select(MiniBatchesDAO)).one().from_data_access_object()

    assert loaded.seed_sequence == seed_sequence
