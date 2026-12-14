from dataclasses import dataclass, fields

import pytest

from krrood.bounds import Bounds, BoundsInterface
from krrood.patterns.exceptions import InterfaceInstantiationError

# %% the corners of an axis-aligned region


def test_the_bounds_interface_itself_cannot_be_instantiated():
    with pytest.raises(InterfaceInstantiationError):
        BoundsInterface()


def test_bounds_stored_as_their_corners_implement_the_bounds_interface():
    assert isinstance(Bounds(lower=0.0, upper=1.0), BoundsInterface)


def test_bounds_bound_to_a_type_store_corners_of_that_type():
    @dataclass(kw_only=True)
    class IntegerBounds(Bounds[int]): ...

    lower_field, upper_field = fields(IntegerBounds)
    assert (lower_field.type, upper_field.type) == (int, int)


# %% normalized values


def test_denormalizing_gives_the_value_that_far_from_the_lower_bound():
    assert Bounds(lower=2.0, upper=6.0).denormalize(normalized_value=0.25) == 3.0


def test_normalizing_gives_how_far_a_value_is_from_the_lower_bound():
    assert Bounds(lower=2.0, upper=6.0).normalize(value=3.0) == 0.25


def test_normalizing_inverts_denormalizing():
    bounds = Bounds(lower=-1.5, upper=0.5)
    assert bounds.normalize(
        value=bounds.denormalize(normalized_value=0.7)
    ) == pytest.approx(0.7)
