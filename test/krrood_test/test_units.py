"""
Tests for :mod:`krrood.units`: amounts kept apart by their unit, and how fast they flow.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta

import pytest

from krrood.exceptions import MathOperationOnDifferentQuantityTypes
from krrood.units import BitRate, DataSize, Quantity

# %% a quantity counted in fractions


@dataclass(kw_only=True, order=True)
class FractionalQuantity(Quantity[float]):
    """
    A quantity counted in fractions of its unit, standing in for any such quantity.
    """


@pytest.fixture
def ten_seconds() -> timedelta:
    return timedelta(seconds=10)


# %% amounts of data


def test_a_byte_is_eight_bits() -> None:
    assert DataSize.from_bytes(count=3) == DataSize(
        magnitude=3 * DataSize.bits_per_byte
    )
    assert DataSize(magnitude=3 * DataSize.bits_per_byte).whole_bytes == 3


def test_an_amount_of_data_counts_only_whole_bytes() -> None:
    assert DataSize(magnitude=DataSize.bits_per_byte + 1).whole_bytes == 1


def test_amounts_of_data_add_subtract_and_compare() -> None:
    small, large = DataSize(magnitude=100), DataSize(magnitude=250)
    assert small + large == DataSize(magnitude=350)
    assert large - small == DataSize(magnitude=150)
    assert small < large


def test_an_amount_of_data_scales_to_the_nearest_bit() -> None:
    assert DataSize(magnitude=10).scaled(factor=0.25) == DataSize(magnitude=2)


def test_dividing_an_amount_by_another_gives_how_often_it_fits() -> None:
    assert DataSize(magnitude=300) / DataSize(magnitude=100) == 3.0


# %% quantities counted in fractions


def test_a_fractional_quantity_scales_without_rounding() -> None:
    assert FractionalQuantity(magnitude=1.0).scaled(factor=0.25) == FractionalQuantity(
        magnitude=0.25
    )


def test_amounts_of_different_quantities_do_not_add() -> None:
    with pytest.raises(MathOperationOnDifferentQuantityTypes):
        DataSize(magnitude=1) + FractionalQuantity(magnitude=1.0)


def test_amounts_of_different_quantities_do_not_subtract() -> None:
    with pytest.raises(MathOperationOnDifferentQuantityTypes):
        DataSize(magnitude=1) - FractionalQuantity(magnitude=1.0)


def test_amounts_of_different_quantities_do_not_divide() -> None:
    with pytest.raises(MathOperationOnDifferentQuantityTypes):
        DataSize(magnitude=1) / FractionalQuantity(magnitude=1.0)


def test_amounts_of_different_quantities_are_not_equal() -> None:
    assert DataSize(magnitude=1) != FractionalQuantity(magnitude=1.0)


# %% rates


def test_a_bit_rate_over_a_duration_accumulates_the_data_that_flows_in_it(
    ten_seconds: timedelta,
) -> None:
    rate = BitRate(amount_per_second=DataSize(magnitude=8_000))
    assert rate.accumulated_amount(duration=ten_seconds) == DataSize(magnitude=80_000)


def test_the_rate_filling_an_amount_in_a_duration_flows_that_amount_in_it(
    ten_seconds: timedelta,
) -> None:
    amount = DataSize.from_bytes(count=1_000)
    rate = BitRate.filling(amount=amount, duration=ten_seconds)
    assert rate.accumulated_amount(duration=ten_seconds) == amount


def test_a_scaled_rate_is_still_a_bit_rate() -> None:
    scaled = BitRate(amount_per_second=DataSize(magnitude=1_000)).scaled(factor=1.5)
    assert scaled == BitRate(amount_per_second=DataSize(magnitude=1_500))
    assert isinstance(scaled, BitRate)
