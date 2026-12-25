"""
Tests of the counts of rows that the sum units of structured deterministic circuits send
to their children, and the weights they give.
"""

from __future__ import annotations

# %% imports
import math

import pytest

from krrood.probabilistic_models.learning.structure.structured_deterministic_circuit import (
    ChildCounts,
)


# %% weights


def test_log_weights_are_the_smoothed_frequencies_of_the_children():
    """
    Every child weighs its count with the pseudocount added, over the sum of those.
    """
    counts = ChildCounts(number_of_rows=[3, 0, 1])

    log_weights = counts.log_weights(pseudocount=1.0)

    assert [math.exp(log_weight) for log_weight in log_weights] == pytest.approx(
        [4 / 7, 1 / 7, 2 / 7]
    )


def test_log_weights_without_rows_or_pseudocount_are_uniform():
    """
    A sum unit no row flows through, without a pseudocount, weighs its children equally.
    """
    counts = ChildCounts(number_of_rows=[0, 0])

    assert counts.log_weights(pseudocount=0.0) == [-math.log(2)] * 2


def test_log_weights_of_children_without_rows_or_pseudocount_are_impossible():
    """
    Without a pseudocount a child no row flows through gets weight zero.
    """
    counts = ChildCounts(number_of_rows=[2, 0])

    assert counts.log_weights(pseudocount=0.0) == [0.0, -math.inf]


# %% log-likelihood


def test_log_likelihood_counts_every_row_by_the_weight_of_its_child():
    """
    The log-likelihood of the rows is the count of every child times its log weight.
    """
    counts = ChildCounts(number_of_rows=[3, 0, 1])

    log_likelihood = counts.log_likelihood(pseudocount=1.0)

    assert log_likelihood == pytest.approx(3 * math.log(4 / 7) + math.log(2 / 7))


def test_counts_of_further_rows_add_up_per_child():
    """
    Adding the counts of further rows adds them child by child.
    """
    total = ChildCounts(number_of_rows=[1, 2]) + ChildCounts(number_of_rows=[3, 4])

    assert total.number_of_rows == [4, 6]
    assert total.total == 10
