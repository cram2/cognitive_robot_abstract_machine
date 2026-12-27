"""
Conditions on a part that an object lacks, which are neither true nor false.
"""

from __future__ import annotations

import pytest

from krrood.entity_query_language.factories import (
    and_,
    entity,
    implies,
    not_,
    or_,
    type_,
    variable,
)

from ...dataset.ordered_and_unordered_parts import Dessert, MainCourse, Menu, Starter

# %% fixtures


@pytest.fixture
def menu_of_one_course() -> Menu:
    return Menu(price=10.0, courses=[MainCourse(calories=700.0, portion=1.0)])


@pytest.fixture
def menu_of_two_courses() -> Menu:
    return Menu(
        price=20.0,
        courses=[
            MainCourse(calories=700.0, portion=1.0),
            MainCourse(calories=700.0, portion=1.0),
        ],
    )


# %% the other objects of the domain


@pytest.mark.parametrize(
    "condition",
    [
        lambda menu: not_(
            or_(type_(menu.courses[1]) == Dessert, type_(menu.courses[0]) == Starter)
        ),
        lambda menu: not_(
            and_(type_(menu.courses[1]) == Dessert, type_(menu.courses[0]) == Starter)
        ),
        lambda menu: not_(
            implies(
                type_(menu.courses[1]) == Dessert, type_(menu.courses[0]) == Starter
            )
        ),
        lambda menu: or_(
            not_(and_(type_(menu.courses[1]) == Dessert, menu.price > 0.0)),
            menu.price < 0.0,
        ),
    ],
)
def test_an_undecided_left_operand_leaves_the_condition_undecided(
    menu_of_one_course, menu_of_two_courses, condition
):
    for domain in (
        [menu_of_one_course],
        [menu_of_one_course, menu_of_two_courses],
    ):
        menu = variable(Menu, domain)
        selected = list(entity(menu).where(condition(menu)).evaluate())
        assert menu_of_one_course not in selected
