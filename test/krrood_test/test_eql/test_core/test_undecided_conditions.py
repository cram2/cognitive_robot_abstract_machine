"""
Conditions on a value that an object does not have, which are neither true nor false.
"""

from __future__ import annotations

import pytest

from krrood.entity_query_language.factories import (
    alternative,
    an,
    and_,
    concatenation,
    count,
    deduced_variable,
    entity,
    exists,
    implies,
    inference,
    not_,
    or_,
    refinement,
    type_,
    variable,
)
from krrood.entity_query_language.predicate import symbolic_function
from krrood.entity_query_language.rules.conclusion import Add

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
            and_(
                type_(menu.courses[1]) == Dessert, type_(menu.courses[0]) == MainCourse
            )
        ),
        lambda menu: not_(
            implies(
                type_(menu.courses[1]) == MainCourse, type_(menu.courses[0]) == Starter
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
    """
    The condition is true for a menu that has the second course, and undecided for the
    other one, whether or not both are in the domain.
    """
    for domain in (
        [menu_of_one_course],
        [menu_of_one_course, menu_of_two_courses],
    ):
        menu = variable(Menu, domain)
        selected = list(entity(menu).where(condition(menu)).evaluate())
        assert selected == domain[1:]


# %% the order of the operands


@pytest.mark.parametrize("has_other_menu", [False, True])
@pytest.mark.parametrize("is_undecided_operand_first", [False, True])
@pytest.mark.parametrize(
    "connect, is_other_operand_true, is_selected, is_selected_if_negated",
    [
        (or_, True, True, False),
        (or_, False, False, False),
        (and_, True, False, False),
        (and_, False, False, True),
    ],
)
def test_the_order_of_the_operands_does_not_matter(
    menu_of_one_course,
    menu_of_two_courses,
    has_other_menu,
    is_undecided_operand_first,
    connect,
    is_other_operand_true,
    is_selected,
    is_selected_if_negated,
):
    domain = [menu_of_one_course] + [menu_of_two_courses] * has_other_menu
    menu = variable(Menu, domain)

    def connected_operands():
        operands = [
            type_(menu.courses[1]) == Dessert,
            menu.price > 0.0 if is_other_operand_true else menu.price < 0.0,
        ]
        return connect(
            *(operands if is_undecided_operand_first else reversed(operands))
        )

    selected = list(entity(menu).where(connected_operands()).evaluate())
    selected_if_negated = list(
        entity(menu).where(not_(connected_operands())).evaluate()
    )

    assert selected.count(menu_of_one_course) == is_selected
    assert selected_if_negated.count(menu_of_one_course) == is_selected_if_negated


@pytest.mark.parametrize("position", [0, 1, 2])
def test_one_true_alternative_among_several_suffices(
    menu_of_one_course, menu_of_two_courses, position
):
    menu = variable(Menu, [menu_of_one_course, menu_of_two_courses])
    alternatives = [
        type_(menu.courses[1]) == Dessert,
        and_(menu.price > 0.0, type_(menu.courses[1]) == Dessert),
    ]
    alternatives.insert(position, menu.price > 0.0)

    selected = list(entity(menu).where(or_(*alternatives)).evaluate())

    assert selected == [menu_of_one_course, menu_of_two_courses]


def test_a_true_consequent_suffices_for_an_undecided_antecedent(
    menu_of_one_course, menu_of_two_courses
):
    menu = variable(Menu, [menu_of_one_course, menu_of_two_courses])
    condition = implies(type_(menu.courses[1]) == Dessert, menu.price > 0.0)

    selected = list(entity(menu).where(condition).evaluate())

    assert selected == [menu_of_one_course, menu_of_two_courses]


# %% values that are missing outside of conditions


def test_a_missing_value_is_not_selected(menu_of_one_course, menu_of_two_courses):
    menu = variable(Menu, [menu_of_one_course, menu_of_two_courses])

    assert list(menu.courses[1].evaluate()) == [menu_of_two_courses.courses[1]]
    assert list(entity(menu.courses[1]).evaluate()) == [menu_of_two_courses.courses[1]]


def test_a_missing_value_is_not_counted(menu_of_one_course, menu_of_two_courses):
    menu = variable(Menu, [menu_of_one_course, menu_of_two_courses])

    assert list(count(menu.courses[1]).evaluate()) == [1]


def test_a_missing_value_is_left_out_of_a_concatenation(menu_of_one_course):
    menu = variable(Menu, [menu_of_one_course])
    courses = concatenation(menu.courses[1], menu.courses[0])

    assert list(courses.evaluate()) == menu_of_one_course.courses


def test_a_variable_over_a_missing_value_has_no_values(
    menu_of_one_course, menu_of_two_courses
):
    menu = variable(Menu, [menu_of_one_course, menu_of_two_courses])
    second_course = variable(MainCourse, menu.courses[1])

    assert list(second_course.evaluate()) == [menu_of_two_courses.courses[1]]


# %% calls that return none


@symbolic_function
def absent_course(menu: Menu) -> MainCourse | None:
    return None


def test_a_function_that_returns_none_has_a_value(menu_of_one_course):
    menu = variable(Menu, [menu_of_one_course])

    assert list(entity(absent_course(menu)).evaluate()) == [None]
    assert list(entity(menu).where(not_(absent_course(menu))).evaluate()) == [
        menu_of_one_course
    ]


def test_a_method_that_returns_none_has_a_value():
    price_by_name = variable(dict, [{"soup": 5.0}])
    name = variable(str, ["soup", "cake"])

    assert list(entity(price_by_name.get(name)).evaluate()) == [5.0, None]


# %% conditions that are never undecided


def test_a_quantifier_over_undecided_conditions_is_decided(
    menu_of_one_course, menu_of_two_courses
):
    """
    No menu has a dessert as its second course, so the quantifier is false and its
    negation true, although its condition is undecided for one of the menus.
    """
    menu = variable(Menu, [menu_of_one_course, menu_of_two_courses])
    other_menu = variable(Menu, [menu_of_one_course, menu_of_two_courses])
    condition = not_(exists(other_menu, type_(other_menu.courses[1]) == Dessert))

    selected = list(entity(menu).where(condition).evaluate())

    assert selected == [menu_of_one_course, menu_of_two_courses]


@pytest.mark.parametrize("has_other_menu", [False, True])
def test_a_quantifier_about_a_missing_value_of_the_query_is_undecided(
    menu_of_one_course, menu_of_two_courses, has_other_menu
):
    """
    The second course also occurs outside of the quantifier, so the quantifier is about
    the one the menu of the query has.
    """
    menu = variable(Menu, [menu_of_one_course] + [menu_of_two_courses] * has_other_menu)
    course = variable(MainCourse, menu_of_two_courses.courses)
    second_course = menu.courses[1]
    condition = or_(
        exists(course, course == second_course),
        type_(second_course) == Dessert,
        menu.price > 0.0,
    )

    selected = list(entity(menu).where(condition).evaluate())

    assert selected.count(menu_of_one_course) == 1


# %% rules


@pytest.mark.parametrize("is_refining_condition_undecided", [False, True])
def test_a_refinement_that_does_not_hold_leaves_the_conclusion_of_its_rule(
    menu_of_one_course, is_refining_condition_undecided
):
    menu = variable(Menu, [menu_of_one_course])
    concluded_course = deduced_variable(MainCourse)
    query = an(entity(concluded_course).where(menu.price > 0.0))
    refining_condition = (
        type_(menu.courses[1]) == MainCourse
        if is_refining_condition_undecided
        else menu.price < 0.0
    )
    with query:
        Add(
            left=concluded_course,
            right=inference(MainCourse)(calories=1.0, portion=1.0),
        )
        with refinement(refining_condition):
            Add(
                left=concluded_course,
                right=inference(MainCourse)(calories=2.0, portion=1.0),
            )

    assert [course.calories for course in query.evaluate()] == [1.0]


def test_an_undecided_refinement_does_not_repeat_the_refined_object(menu_of_one_course):
    menu = variable(Menu, [menu_of_one_course])
    concluded_course = deduced_variable(MainCourse)
    query = an(entity(menu).where(menu.price > 0.0))
    with query:
        Add(
            left=concluded_course,
            right=inference(MainCourse)(calories=1.0, portion=1.0),
        )
        with refinement(type_(menu.courses[1]) == MainCourse):
            Add(
                left=concluded_course,
                right=inference(MainCourse)(calories=2.0, portion=1.0),
            )

    assert list(query.evaluate()) == [menu_of_one_course]


@pytest.mark.parametrize("has_other_menu", [False, True])
def test_an_alternative_concludes_where_a_refined_condition_is_undecided(
    menu_of_one_course, menu_of_two_courses, has_other_menu
):
    menu = variable(Menu, [menu_of_one_course] + [menu_of_two_courses] * has_other_menu)
    concluded_course = deduced_variable(MainCourse)
    query = an(entity(concluded_course).where(type_(menu.courses[1]) == MainCourse))
    with query:
        Add(
            left=concluded_course,
            right=inference(MainCourse)(calories=1.0, portion=1.0),
        )
        with refinement(menu.price < 0.0):
            Add(
                left=concluded_course,
                right=inference(MainCourse)(calories=3.0, portion=1.0),
            )
        with alternative(menu.price > 0.0):
            Add(
                left=concluded_course,
                right=inference(MainCourse)(calories=2.0, portion=1.0),
            )

    concluded_calories = [course.calories for course in query.evaluate()]

    assert concluded_calories == [2.0] + [1.0] * has_other_menu


@pytest.mark.parametrize("has_other_menu", [False, True])
def test_an_alternative_concludes_where_the_condition_before_it_is_undecided(
    menu_of_one_course, menu_of_two_courses, has_other_menu
):
    domain = [menu_of_one_course] + [menu_of_two_courses] * has_other_menu
    menu = variable(Menu, domain)
    concluded_course = deduced_variable(MainCourse)
    query = an(entity(concluded_course).where(type_(menu.courses[1]) == MainCourse))
    with query:
        Add(
            left=concluded_course,
            right=inference(MainCourse)(calories=1.0, portion=1.0),
        )
        with alternative(menu.price > 0.0):
            Add(
                left=concluded_course,
                right=inference(MainCourse)(calories=2.0, portion=1.0),
            )

    concluded_calories = [course.calories for course in query.evaluate()]

    assert concluded_calories == [2.0] + [1.0] * has_other_menu


# %% the work done for an undecided conjunction


def test_a_conjunction_that_cannot_hold_does_not_evaluate_its_other_operand(
    menu_of_one_course,
):
    """
    Whether the conjunction is false or undecided makes no difference to a query that
    does not negate it.
    """
    evaluated_menus = []

    @symbolic_function
    def is_evaluated(evaluated_menu: Menu) -> bool:
        evaluated_menus.append(evaluated_menu)
        return True

    menu = variable(Menu, [menu_of_one_course])
    condition = and_(type_(menu.courses[1]) == Dessert, is_evaluated(menu))

    assert list(entity(menu).where(condition).evaluate()) == []
    assert evaluated_menus == []
