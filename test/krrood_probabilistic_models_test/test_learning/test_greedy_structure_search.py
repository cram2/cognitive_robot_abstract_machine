"""
Tests of the history greedy structure searches record.
"""

from __future__ import annotations

# %% imports
from krrood.probabilistic_models.learning.structure.greedy_structure_search import (
    SearchHistory,
)


# %% best operations


def test_best_operations_end_with_the_best_validation_log_likelihood():
    """
    The best operations are those up to the one after which the validation log-
    likelihood was highest.
    """
    history = SearchHistory(
        operations=["first", "second", "third"],
        mean_validation_log_likelihoods=[-3.0, -2.0, -1.0, -1.5],
    )

    assert history.best_operations() == ["first", "second"]


def test_no_operation_is_best_when_the_first_did_not_improve():
    """
    When the validation log-likelihood was highest before the first operation, no
    operation is kept.
    """
    history = SearchHistory(
        operations=["first"], mean_validation_log_likelihoods=[-1.0, -2.0]
    )

    assert history.best_operations() == []
