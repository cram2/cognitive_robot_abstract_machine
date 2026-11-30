"""
Tests for the errors of :mod:`robokudo.utils.exceptions`, which keep the built-in
exception types the tree execution raised before.
"""

from __future__ import annotations

# %% Imports

import pytest

from robokudo.utils.exceptions import (
    ExpectedSuccessCountNotReached,
    NegativeExpectedSuccessCount,
)

# %% built-in exception types


def test_a_negative_expected_success_count_is_a_value_error() -> None:
    with pytest.raises(ValueError):
        raise NegativeExpectedSuccessCount(expected_count=-1)


def test_an_expected_success_count_not_reached_is_a_timeout_error() -> None:
    with pytest.raises(TimeoutError):
        raise ExpectedSuccessCountNotReached(
            expected_count=2, reached_count=1, tick_count=500
        )
