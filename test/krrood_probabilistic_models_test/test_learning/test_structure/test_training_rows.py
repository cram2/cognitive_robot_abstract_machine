"""
Tests of the training rows of a top down structure learner and of samples of rows.
"""

from __future__ import annotations

# %% imports
import numpy as np
from krrood.random_events.variable import Continuous, Integer
from sortedcontainers import SortedSet

from krrood.probabilistic_models.learning.structure.training_rows import (
    RowSample,
    TrainingRows,
)

# %% training rows


def test_training_rows_hold_the_range_and_the_integer_values_of_every_variable():
    """
    The range covers every column; candidates are kept for integer columns only.
    """
    data = np.array([[3.0, 0.5], [1.0, -2.0], [3.0, 4.0]])
    training_rows = TrainingRows(
        data=data,
        variables=SortedSet([Integer(name="a"), Continuous(name="b")]),
    )

    np.testing.assert_array_equal(training_rows.smallest_values, data.min(axis=0))
    np.testing.assert_array_equal(training_rows.largest_values, data.max(axis=0))
    assert list(training_rows.integer_candidates) == [0]
    np.testing.assert_array_equal(training_rows.integer_candidates[0], [1.0, 3.0])


# %% samples of rows


def test_row_sample_keeps_rows_that_are_not_more_than_its_most_rows():
    """
    Rows that fit the sample are kept as they are.
    """
    rows = np.array([4, 7, 9])

    drawn = RowSample(most_rows=3).drawn(
        rows=rows, random_number_generator=np.random.default_rng(0)
    )

    np.testing.assert_array_equal(drawn, rows)


def test_row_sample_draws_its_most_rows_distinct_and_sorted():
    """
    More rows than fit are reduced to distinct rows among them, in ascending order.
    """
    rows = np.arange(100, 200)
    sample = RowSample(most_rows=10)

    drawn = sample.drawn(rows=rows, random_number_generator=np.random.default_rng(0))

    assert len(np.unique(drawn)) == sample.most_rows
    assert np.isin(drawn, rows).all()
    np.testing.assert_array_equal(drawn, np.sort(drawn))
