"""
Tests of the entity query language's aggregations: counting, summing, averaging,
extremes and grouping.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from types import NoneType

import pytest
from typing_extensions import Any

import krrood.entity_query_language.factories as eql
import logging
from krrood.entity_query_language.exceptions import (
    NonAggregatedSelectedVariablesError,
    AggregatorInWhereConditionsError,
    NestedAggregationError,
    UnsupportedAggregationOfAGroupedByVariable,
)
from krrood.entity_query_language.factories import (
    entity,
    set_of,
    variable,
    distinct,
    contains,
    an,
    a,
    flat_variable,
)
from krrood.inheritance_path_length import inheritance_path_length

logger = logging.getLogger(__name__)

try:
    from krrood.random_events.interval import SimpleInterval, Bound
except ImportError as e:
    logger.debug(f"Could not import randome_events: {e}")
    SimpleInterval = NoneType
    Bound = NoneType
from ...dataset.example_classes import KRROODVectorsWithProperty
from krrood.entity_query_language.predicate import length, symbolic_function
from krrood.entity_query_language.query.operations import GroupedBy
from ...dataset.department_and_employee import Department, Employee
from ...dataset.example_classes import NamedNumbers
from ...dataset.semantic_world_like_classes import Cabinet, Body, Container, Drawer


def test_count(handles_and_containers_world):
    world = handles_and_containers_world
    body = variable(type_=Body, domain=world.bodies)
    query = entity(eql.count(body)).where(
        contains(body.name, "Handle"),
    )
    assert query.tolist()[0] == len([b for b in world.bodies if "Handle" in b.name])


def test_sum(handles_and_containers_world):
    heights = [1, 2, 3, 4, 5]
    heights_var = variable(int, domain=heights)
    query = an(entity(eql.sum(heights_var)))
    assert query.tolist()[0] == sum(heights)
    assert eql.sum(heights_var).tolist()[0] == sum(heights)


def test_aggregate_distinct(handles_and_containers_world):
    heights = [1, 2, 3, 4, 4, 5, 5]
    heights_var = variable(int, domain=heights)
    assert eql.sum(heights_var, distinct=True).tolist()[0] == sum(set(heights))
    assert eql.count(heights_var, distinct=True).tolist()[0] == len(set(heights))
    assert eql.average(heights_var, distinct=True).tolist()[0] == sum(
        set(heights)
    ) / len(set(heights))
    assert eql.max(heights_var, distinct=True).tolist()[0] == max(set(heights))


@pytest.fixture
def test_numbers():
    test_numbers = [
        NamedNumbers(name="A", numbers=[1, 2, 3]),
        NamedNumbers(name="B", numbers=[4, 2]),
        NamedNumbers(name="C", numbers=[5]),
    ]
    return test_numbers


def test_grouping_already_grouped_by_object_attribute(test_numbers):
    test_numbers_var = variable(NamedNumbers, domain=test_numbers)

    assert eql.sum(test_numbers_var.numbers).grouped_by(test_numbers_var).tolist() == [
        6,
        6,
        5,
    ]


def test_distinct_sum(test_numbers):
    test_numbers_var = variable(NamedNumbers, domain=test_numbers)

    assert distinct(
        eql.sum(test_numbers_var.numbers).grouped_by(test_numbers_var)
    ).tolist() == [6, 5]


def test_average(handles_and_containers_world):
    heights = [1, 2, 3, 4, 5]
    heights_var = variable(int, domain=heights)
    query = an(entity(eql.average(heights_var)))
    assert list(query.evaluate())[0] == sum(heights) / len(heights)
    assert eql.average(heights_var).tolist()[0] == sum(heights) / len(heights)


def test_sum_on_empty_list(handles_and_containers_world):
    empty_var = variable(int, domain=[])
    query = an(entity(eql.sum(empty_var)))
    assert query.tolist()[0] is None
    assert eql.sum(empty_var).tolist()[0] is None
    assert eql.sum(empty_var, default=0).tolist()[0] == 0


def test_max_on_empty_list(handles_and_containers_world):
    empty_var = variable(int, domain=[])
    query = an(entity(eql.max(empty_var)))
    assert query.tolist()[0] is None
    assert eql.max(empty_var).tolist()[0] is None
    assert eql.max(empty_var, default=0).tolist()[0] == 0


def test_non_aggregated_selectables_with_aggregated_ones(handles_and_containers_world):
    world = handles_and_containers_world
    cabinet = variable(Cabinet, domain=world.views)
    drawer = flat_variable(cabinet.drawers)
    with pytest.raises(NonAggregatedSelectedVariablesError):
        query = a(
            set_of(drawer, eql.max(drawer))
            .where(drawer.handle.name.startswith("H"))
            .grouped_by(cabinet)
        )
        _ = list(query.evaluate())


def test_non_aggregated_selectables_without_aggregation_and_with_grouped_by(
    handles_and_containers_world,
):
    world = handles_and_containers_world
    cabinet = variable(Cabinet, domain=world.views)
    drawer = flat_variable(cabinet.drawers)
    results = a(
        set_of(cabinet, drawer)
        .where(drawer.handle.name.startswith("H"))
        .grouped_by(cabinet)
    ).tolist()
    assert len(results) == 2
    assert all(isinstance(r[cabinet], Cabinet) for r in results)
    assert all(isinstance(r[drawer], list) and len(r[drawer]) > 0 for r in results)
    assert all(isinstance(d, Drawer) for r in results for d in r[drawer])
    assert all(r[drawer] == r[cabinet].drawers for r in results)


def test_non_aggregated_conditions_with_aggregated_ones(handles_and_containers_world):
    world = handles_and_containers_world
    cabinet = variable(Cabinet, domain=world.views)
    drawer = flat_variable(cabinet.drawers)
    query = a(
        set_of(cabinet, eql.max(drawer.handle.name))
        .where(cabinet.container.name.startswith("C"))
        .grouped_by(cabinet)
    )
    _ = list(query.evaluate())
    with pytest.raises(AggregatorInWhereConditionsError):
        query = a(
            set_of(cabinet, max_handle_name := eql.max(drawer.handle.name))
            .where(max_handle_name.startswith("H"))
            .grouped_by(cabinet)
        )
        _ = list(query.evaluate())


def test_max_grouped_by(handles_and_containers_world):
    world = handles_and_containers_world
    cabinet = variable(Cabinet, domain=world.views)
    drawer = flat_variable(cabinet.drawers)

    # We want to find the drawer with the "largest" handle name (alphabetically) per cabinet.
    query = a(
        set_of(
            cabinet, max_drawer := eql.max(drawer, key=lambda d: d.handle.name)
        ).grouped_by(cabinet)
    )
    results = list(query.evaluate())

    # expected: for each cabinet, one result which is the drawer with max handle name
    expected_cabinets = [c for c in world.views if isinstance(c, Cabinet)]
    assert len(results) == len(expected_cabinets)

    for res in results:
        # res should have cabinet and the drawer in bindings
        c = res[cabinet]
        d = res[max_drawer]
        assert d in c.drawers
        assert (
            d.handle.name
            == max((cd for cd in c.drawers), key=lambda d: d.handle.name).handle.name
        )


def test_having_with_max(handles_and_containers_world):
    world = handles_and_containers_world
    cabinet = variable(Cabinet, domain=world.views)
    drawer = flat_variable(cabinet.drawers)

    query = a(
        set_of(
            cabinet,
            drawer_count := eql.count(drawer),
            eql.max(drawer, key=lambda d: d.handle.name),
        )
        .grouped_by(cabinet)
        .having(drawer_count > 1)
    )
    results = list(query.evaluate())
    assert len(results) == 1


def test_multiple_grouped_variables(handles_and_containers_world):
    world = handles_and_containers_world
    cabinet = variable(Cabinet, domain=world.views)
    drawer = flat_variable(cabinet.drawers)

    # Group by both cabinet and drawer (silly, but tests multiple variables)
    query = a(
        set_of(cabinet, count := eql.count(drawer), drawer).grouped_by(cabinet, drawer)
    )
    results = list(query.evaluate())

    # Each result should have count=1 because each (cabinet, drawer) pair is unique here
    for res in results:
        assert res[count] == 1
        assert res[cabinet] is not None
        assert res[drawer] is not None


def test_sum_grouped_by(handles_and_containers_world):
    world = handles_and_containers_world
    cabinet = variable(Cabinet, domain=world.views)
    drawer = flat_variable(cabinet.drawers)
    # Give drawers a numeric property to sum. They don't have one, but we can use a key func.
    # Let's sum the length of handle names per cabinet.

    query = a(
        set_of(
            total_characters := eql.sum(length(iterable=drawer.handle.name)),
            cabinet,
        ).grouped_by(cabinet)
    )
    results = list(query.evaluate())

    expected_cabinets = [c for c in world.views if isinstance(c, Cabinet)]
    assert len(results) == len(expected_cabinets)

    for res in results:
        c = res[cabinet]
        s = res[total_characters]
        assert s == sum(len(d.handle.name) for d in c.drawers)


def test_count_grouped_by(handles_and_containers_world):
    world = handles_and_containers_world
    cabinet = variable(Cabinet, domain=world.views)
    cabinet_drawers = flat_variable(cabinet.drawers)
    query = an(entity(eql.count(cabinet_drawers)).grouped_by(cabinet))
    result = list(query.evaluate())
    expected = [len(c.drawers) for c in world.views if isinstance(c, Cabinet)]
    assert result == expected

    # without grouped_by should be all drawers of all cabinets
    query_all = an(entity(eql.count(cabinet_drawers)))
    results = list(query_all.evaluate())
    assert len(results) == 1
    result_all = results[0]
    expected_all = sum(len(c.drawers) for c in world.views if isinstance(c, Cabinet))
    assert result_all == expected_all


def test_count_all_or_without_a_specific_child(handles_and_containers_world):
    world = handles_and_containers_world
    cabinet = variable(Cabinet, domain=world.views)
    query = a(set_of(count := eql.count_all(), cabinet).grouped_by(cabinet))
    results = list(query.evaluate())
    expected = defaultdict(lambda: 0)
    for c in world.views:
        if isinstance(c, Cabinet):
            expected[c] += 1
    for result in results:
        assert result[count] == expected[result[cabinet]]


def test_count_variable_in_grouped_by_variables(handles_and_containers_world):
    world = handles_and_containers_world
    cabinet = variable(Cabinet, domain=world.views)
    query = set_of(count := eql.count(cabinet), cabinet).grouped_by(cabinet)
    results = query.tolist()
    expected = defaultdict(lambda: 0)
    for c in world.views:
        if isinstance(c, Cabinet):
            expected[c] += 1
    for result in results:
        assert result[count] == expected[result[cabinet]]


def test_non_count_aggregation_of_variable_in_grouped_by_variables(
    handles_and_containers_world,
):
    world = handles_and_containers_world
    cabinet = variable(Cabinet, domain=world.views)
    query = set_of(avg := eql.average(cabinet), cabinet).grouped_by(cabinet)
    with pytest.raises(UnsupportedAggregationOfAGroupedByVariable):
        results = query.tolist()


def test_count_variable_in_grouped_by_variables_selectnig_only_the_count(
    handles_and_containers_world,
):
    world = handles_and_containers_world
    cabinet = variable(Cabinet, domain=world.views)
    query = eql.count(cabinet).grouped_by(cabinet)
    results = query.tolist()
    expected = defaultdict(lambda: 0)
    for c in world.views:
        if isinstance(c, Cabinet):
            expected[c] += 1
    assert results == list(expected.values())


def test_count_with_duplicates(handles_and_containers_world):
    world = handles_and_containers_world
    cabinet_with_duplicate_drawers = Cabinet(
        container=next(b for b in world.bodies if isinstance(b, Container)),
        drawers=[
            next(d for d in world.views if isinstance(d, Drawer)),
            next(d for d in world.views if isinstance(d, Drawer)),
        ],
        world=world,
    )
    world.views.append(cabinet_with_duplicate_drawers)
    cabinet = variable(Cabinet, domain=world.views)
    cabinet_drawer = flat_variable(cabinet.drawers)
    query = a(
        set_of(count := eql.count_all(), cabinet, cabinet_drawer).grouped_by(
            cabinet, cabinet_drawer
        )
    )
    results = list(query.evaluate())
    expected = defaultdict(lambda: 0)
    for c in world.views:
        if isinstance(c, Cabinet):
            for d in c.drawers:
                expected[(c, d)] += 1
    for result in results:
        print(result)
        assert result[count] == expected[(result[cabinet], result[cabinet_drawer])]


def test_max_count_grouped_by(handles_and_containers_world):
    world = handles_and_containers_world
    cabinet = variable(Cabinet, domain=world.views)
    cabinet_drawers = flat_variable(cabinet.drawers)
    query = eql.max(entity(eql.count(cabinet_drawers)).grouped_by(cabinet))
    result = query.tolist()
    assert len(result) == 1
    result_max = result[0]
    expected = 0
    for c in world.views:
        if isinstance(c, Cabinet) and len(c.drawers) > expected:
            expected = len(c.drawers)
    assert result_max == expected


def test_max_count_grouped_by_without_explicit_entity(handles_and_containers_world):
    world = handles_and_containers_world
    cabinet = variable(Cabinet, domain=world.views)
    cabinet_drawers = flat_variable(cabinet.drawers)
    query = eql.max(eql.count(cabinet_drawers).grouped_by(cabinet))
    result = query.tolist()
    assert len(result) == 1
    result_max = result[0]
    expected = 0
    for c in world.views:
        if isinstance(c, Cabinet) and len(c.drawers) > expected:
            expected = len(c.drawers)
    assert result_max == expected


def test_max_count_grouped_by_wrong(handles_and_containers_world):
    world = handles_and_containers_world
    cabinet = variable(Cabinet, domain=world.views)
    cabinet_drawers = flat_variable(cabinet.drawers)
    with pytest.raises(NestedAggregationError):
        query = eql.max(eql.count(cabinet_drawers))


def test_max_min_on_entity():
    values = [2, 1, 3, 5, 4]
    value = variable(int, domain=values)

    max_query = eql.max(entity(value))
    assert max_query.tolist()[0] == max(values)

    min_query = eql.min(entity(value))
    assert min_query.tolist()[0] == min(values)


def test_max_min_without_entity():
    values = [2, 1, 3, 5, 4]
    value = variable(int, domain=values)

    max_query = eql.max(value)
    assert max_query.tolist()[0] == max(values)

    min_query = eql.min(value)
    assert min_query.tolist()[0] == min(values)


@pytest.fixture
def departments_and_employees():
    d1 = Department(name="HR")
    d2 = Department(name="IT")
    d3 = Department(name="Finance")

    e1 = Employee(name="John", department=d1, salary=10000)
    e2 = Employee(name="Anna", department=d1, salary=20000)

    e3 = Employee(name="Anna", department=d2, salary=20000, starting_salary=20000)
    e4 = Employee(name="Mary", department=d2, salary=30000, starting_salary=30000)

    e5 = Employee(name="Peter", department=d3, salary=30000)
    e6 = Employee(name="Paul", department=d3, salary=40000)

    departments = [d1, d2, d3]
    employees = [e1, e2, e3, e4, e5, e6]
    return departments, employees


def test_average_with_condition(departments_and_employees):
    departments, employees = departments_and_employees

    emp = variable(Employee, domain=None)

    department = emp.department
    query = a(
        set_of(department, avg_salary := eql.average(emp.salary))
        .where(department.name.startswith("F"))
        .grouped_by(department)
        .having(avg_salary > 20000)
    )
    results = list(query.evaluate())
    assert len(results) == 1
    assert results[0][department] == next(
        d for d in departments if d.name.startswith("F")
    )


def test_multiple_aggregations_per_group_on_different_variables(
    departments_and_employees,
):
    departments, employees = departments_and_employees

    emp = variable(Employee, domain=None)
    department = emp.department
    avg_salary = eql.average(emp.salary)
    avg_starting_salary = eql.average(emp.starting_salary)
    query = a(
        set_of(avg_salary, avg_starting_salary, department)
        .grouped_by(department)
        .having(avg_salary == avg_starting_salary)
    )
    results = list(query.evaluate())
    assert len(results) == 1
    assert results[0][department] == next(
        d for d in departments if d.name.startswith("I")
    )


def test_multiple_aggregations_per_group_on_same_variable(departments_and_employees):
    departments, employees = departments_and_employees

    emp = variable(Employee, domain=None)
    department = emp.department
    avg_salary = eql.average(emp.salary)
    max_salary = eql.max(emp.salary)
    query = a(
        set_of(avg_salary, max_salary, department)
        .grouped_by(department)
        .having(max_salary > 25000)
    )
    results = list(query.evaluate())
    assert_correct_results_for_complex_aggregation_query(
        results, 2, 25000, max_salary, department, avg_salary, employees, departments
    )


def test_property_selection():
    """
    Test that properties can be selected from entities in a query.
    """
    v = variable(KRROODVectorsWithProperty, None)
    q = an(entity(v).where(v.vectors[0].x == 1))


def test_having_node_hierarchy(departments_and_employees):

    emp = variable(Employee, domain=None)
    department = emp.department
    avg_salary = eql.average(emp.salary)

    query = a(
        set_of(department, avg_salary).grouped_by(department).having(avg_salary > 20000)
    ).build()

    # Graph hierarchy check: the having node is wired into the compiled product the query delegates to.
    product = query._expression_
    assert product._having_expression_._parent_ is product
    assert isinstance(product._having_expression_.grouped_by, GroupedBy)
    assert query._conditions_root_._name_ == ">"


def test_complex_having_success(departments_and_employees):
    departments, employees = departments_and_employees
    emp = variable(Employee, domain=None)
    department = emp.department
    avg_salary = eql.average(emp.salary)

    query = a(
        set_of(department, avg_salary).grouped_by(department).having(avg_salary > 30000)
    )

    results = list(query.evaluate())
    # Should only return Finance department (avg 35000)
    assert len(results) == 1
    assert results[0][department].name == "Finance"


def test_recalling_having(departments_and_employees):
    departments, employees = departments_and_employees

    emp = variable(Employee, domain=None)
    department = emp.department
    avg_salary = eql.average(emp.salary)
    max_salary = eql.max(emp.salary)
    query = a(
        set_of(avg_salary, max_salary, department)
        .grouped_by(department)
        .having(max_salary > 25000)
    )
    query.having(max_salary > 30000)
    results = list(query.evaluate())
    assert_correct_results_for_complex_aggregation_query(
        results, 1, 30000, max_salary, department, avg_salary, employees, departments
    )


def assert_correct_results_for_complex_aggregation_query(
    results,
    num_results_expected,
    max_salary_condition,
    max_salary,
    department,
    avg_salary,
    employees,
    departments,
):
    result_tuples = []
    assert len(results) == num_results_expected
    for result in results:
        result_tuples.append(
            (result[department], result[avg_salary], result[max_salary])
        )
    salary_per_department = defaultdict(list)
    for emp in employees:
        salary_per_department[emp.department].append(emp.salary)
    expected_result_tuples = [
        (
            d,
            sum(salary_per_department[d]) / len(salary_per_department[d]),
            max(salary_per_department[d]),
        )
        for d in departments
        if max(salary_per_department[d]) > max_salary_condition
    ]
    for result_tuple, expected_result_tuple in zip(
        result_tuples, expected_result_tuples
    ):
        assert result_tuple == expected_result_tuple


def test_order_by_aggregation(handles_and_containers_world):
    world = handles_and_containers_world
    cabinet = variable(Cabinet, domain=world.views)
    drawer = flat_variable(cabinet.drawers)
    query = an(
        entity(cabinet)
        .grouped_by(cabinet)
        .ordered_by(variable=eql.count(drawer), descending=True)
    )
    assert query.tolist() == sorted(
        cabinet.tolist(), key=lambda c: len(c.drawers), reverse=True
    )


def test_where_with_aggregation_subquery_on_different_variable():
    var1 = variable(int, domain=[1, 2, 3])
    var2 = variable(int, domain=[1, 2, 3])
    query = entity(var1).where(var1 == entity(eql.max(var2)))
    assert query.tolist() == [3]


def test_where_with_aggregation_subquery_on_same_variable():
    var1 = variable(int, domain=[1, 2, 3])
    query = entity(var1).where(var1 == entity(eql.max(var1)))
    assert query.tolist() == [3]


@pytest.fixture
def number_variable_with_repeated_values():
    domain = [1, 2, 3, 2, 2, 1, 3]
    var = variable(int, domain=domain)
    assert var.tolist() == domain
    return var


@pytest.fixture
def set_of_query_of_number_variable_with_repeated_values(
    number_variable_with_repeated_values,
):
    var = number_variable_with_repeated_values
    var_count = set_of(var, c := eql.count_all()).grouped_by(var)
    return var_count, var, c


def test_count_all_with_set_of(set_of_query_of_number_variable_with_repeated_values):
    var_count, var, c = set_of_query_of_number_variable_with_repeated_values
    assert [(val[var], val[c]) for val in var_count.evaluate()] == [
        (1, 2),
        (2, 3),
        (3, 2),
    ]


def test_reusing_set_of_query_by_selecting_the_count_from_the_selected_variables(
    set_of_query_of_number_variable_with_repeated_values,
):
    var_count, var, c = set_of_query_of_number_variable_with_repeated_values
    max_count_from_sub_query = eql.max(var_count[c])
    assert max_count_from_sub_query.tolist() == [3]


def test_max_count_all(number_variable_with_repeated_values):
    var = number_variable_with_repeated_values
    # one-line query without using a previous set_of query
    max_count = eql.max(eql.count_all().grouped_by(var))
    assert max_count.tolist() == [3]


def test_reusing_set_of_query_by_selecting_the_count_from_the_selected_variables_as_key_for_max(
    set_of_query_of_number_variable_with_repeated_values,
):
    var_count, var, c = set_of_query_of_number_variable_with_repeated_values
    var_max_count = eql.max(
        set_of(var, c := eql.count_all()).grouped_by(var), key=lambda x: x[c]
    )
    results = var_max_count.tolist()
    assert len(results) == 1
    assert results[0][var] == 2
    assert results[0][c] == 3


@pytest.fixture
def number_variable_with_repeated_values_for_more_than_one_number():
    domain = [1, 2, 3, 2, 2, 1, 3, 3]
    var2 = variable(int, domain=domain)
    assert var2.tolist() == domain
    return var2


def test_independent_subquery_that_calculates_the_max_on_var_with_one_mode(
    number_variable_with_repeated_values,
):
    var = number_variable_with_repeated_values
    query = independent_max_count_subquery(var)
    assert query.tolist() == [2]


def test_independent_subquery_that_calculates_the_max_on_var_with_multiple_mode(
    number_variable_with_repeated_values_for_more_than_one_number,
):
    var = number_variable_with_repeated_values_for_more_than_one_number
    query = independent_max_count_subquery(var)
    assert query.tolist() == [2, 3]


def independent_max_count_subquery(var):
    max_count = entity(eql.max(eql.count(var).grouped_by(var)))
    return entity(var).having(eql.count_all() == max_count).grouped_by(var)


def test_mode_and_multi_mode(
    number_variable_with_repeated_values,
    number_variable_with_repeated_values_for_more_than_one_number,
):
    var = number_variable_with_repeated_values

    assert eql.mode(var).tolist() == [2]
    assert eql.multimode(var).tolist() == [2]

    var2 = number_variable_with_repeated_values_for_more_than_one_number
    assert eql.mode(var2).tolist() == [2]
    assert eql.multimode(var2).tolist() == [2, 3]


def test_nearest_object_type():
    @dataclass(kw_only=True)
    class BaseObject: ...

    @dataclass(kw_only=True)
    class Object1(BaseObject): ...

    @dataclass(kw_only=True)
    class Object2(BaseObject): ...

    @dataclass(kw_only=True)
    class Level2Object(Object1): ...

    @symbolic_function
    def symbolic_distance(type1: type, type2: type) -> int | None:
        return inheritance_path_length(child_class=type1, parent_class=type2)

    @symbolic_function
    def eql_mro(object_: Any) -> tuple[type]:
        return object_.__class__.__mro__

    objects = [BaseObject(), Object1(), Object2()]
    object_of_interest = Level2Object()
    object_var = eql.variable_from(objects)
    object_super_class = flat_variable(eql_mro(object_var))
    distance = symbolic_distance(type(object_of_interest), object_super_class)
    object_distances = (
        set_of(object_var, min_distance := eql.min(distance))
        .where(distance != None)
        .grouped_by(object_var)
    )
    best_object_and_distance = eql.min(
        object_distances, key=lambda x: x[min_distance]
    ).first()
    assert best_object_and_distance[object_var] == objects[1]
    assert best_object_and_distance[min_distance] == 1


@pytest.mark.skipif(SimpleInterval is NoneType, reason="Could not import random events")
def test_count_range():
    domain = ["chair", "chair", ..., ..., ..., "table"]
    type_var = variable(object, domain=domain)
    result = an(entity(eql.count_range(type_var)).where(type_var == "chair")).tolist()
    assert len(result) == 1
    interval: SimpleInterval = result[0]
    assert isinstance(interval, SimpleInterval)
    assert interval.lower == 2
    assert interval.upper == 5
    assert interval.left == Bound.CLOSED
    assert interval.right == Bound.CLOSED


def test_count_range_no_unknowns():
    domain = ["chair", "chair", "table"]
    type_var = variable(object, domain=domain)
    result = an(entity(eql.count_range(type_var)).where(type_var == "chair")).tolist()
    assert len(result) == 1
    assert result[0] == 2


@pytest.mark.skipif(SimpleInterval is NoneType, reason="Could not import random events")
def test_count_range_all_unknowns():
    domain = [..., ..., ...]
    type_var = variable(object, domain=domain)
    result = an(entity(eql.count_range(type_var)).where(type_var == ...)).tolist()
    assert len(result) == 1
    interval: SimpleInterval = result[0]
    assert interval.lower == 0
    assert interval.upper == 3
