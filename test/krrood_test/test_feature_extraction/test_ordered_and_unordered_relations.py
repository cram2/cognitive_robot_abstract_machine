"""
The declared collection type of a relation decides whether the order of its parts is
learned: a list or a tuple is ordered, a set is not; the class circuit learns the class
of the part at every position.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pytest
from sqlalchemy import select

from krrood.adapters.json_serializer import from_json, to_json
from krrood.class_diagrams.class_diagram import ClassDiagram
from krrood.entity_query_language.factories import a, variable
from krrood.ormatic.data_access_objects.helper import to_data_access_object
from krrood.parametrization.feature_extraction.collection_association import (
    EmptyPosition,
)
from krrood.probabilistic_models.causal_structure.learning import (
    RelationalCausalStructureLearner,
)
from krrood.probabilistic_models.probabilistic_circuit.relational import (
    exchangeable_grounding,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
    CollectionDistributionTemplate,
    RelationalProbabilisticCircuit,
)
from krrood.parametrization.parameterizer import UnderspecifiedParameters
from krrood.random_events.product_algebra import SimpleEvent

from .class_circuit_structures import ClassCircuitStructures
from .test_relational_structure_learning import EveryPairJoinedLearner

from ..dataset.ordered_and_unordered_parts import (
    Banquet,
    Dessert,
    Dish,
    Flower,
    Herb,
    Kitchen,
    MainCourse,
    Menu,
    Plate,
    Restaurant,
    Starter,
)

# %% fixtures


@pytest.fixture
def kitchen() -> Kitchen:
    return Kitchen()


@pytest.fixture
def menus(kitchen: Kitchen) -> list[Menu]:
    return kitchen.menus(count=40, seed=0)


@pytest.fixture
def menu_circuit(menus: list[Menu]) -> RelationalProbabilisticCircuit:
    return RelationalProbabilisticCircuit().fit(instances=menus)


@pytest.fixture
def plate_circuit(kitchen: Kitchen) -> RelationalProbabilisticCircuit:
    return RelationalProbabilisticCircuit().fit(
        instances=kitchen.plates(count=30, seed=0)
    )


@pytest.fixture
def courses_template(menu_circuit) -> CollectionDistributionTemplate:
    return menu_circuit.collection_distribution_templates["courses"]


# %% which relations are ordered


def test_a_list_relation_is_ordered(courses_template):
    assert courses_template.relation.is_ordered


def test_a_set_relation_is_unordered(plate_circuit):
    template = plate_circuit.collection_distribution_templates["garnishes"]
    assert not template.relation.is_ordered


def test_the_parts_of_a_set_relation_get_a_template_per_class(plate_circuit):
    template = plate_circuit.collection_distribution_templates["garnishes"]
    assert {
        part_class_template.class_
        for part_class_template in template.part_class_templates
    } == {Herb, Flower}


# %% the class of the part at every position


def test_the_class_circuit_has_a_position_more_than_the_most_parts_seen(
    menu_circuit, courses_template, menus
):
    names = {
        variable.name for variable in menu_circuit.class_probabilistic_circuit.variables
    }
    assert courses_template.maximum_number_of_parts == max(
        len(menu.courses) for menu in menus
    )
    assert (
        len(courses_template.position_variables)
        == courses_template.maximum_number_of_parts + 1
    )
    assert {variable.name for variable in courses_template.position_variables} <= names


def test_the_last_position_is_always_empty(menu_circuit, courses_template):
    last = courses_template.position_variables[-1]
    empty = SimpleEvent.from_data(
        {last: last.make_value(value=[EmptyPosition.PAST_THE_LAST_PART])}
    ).as_composite_set()
    assert menu_circuit.class_probabilistic_circuit.probability(
        event=empty
    ) == pytest.approx(1.0)


def test_the_class_circuit_has_the_positions_of_a_set_relation(plate_circuit):
    template = plate_circuit.collection_distribution_templates["garnishes"]
    names = {
        variable.name
        for variable in plate_circuit.class_probabilistic_circuit.variables
    }
    assert {variable.name for variable in template.position_variables} <= names


def test_the_positions_of_a_set_relation_hold_its_parts_in_the_order_of_their_classes(
    plate_circuit,
):
    template = plate_circuit.collection_distribution_templates["garnishes"]
    values = list(template.position_values(part_classes=[Herb, Flower, Herb]).values())
    number_of_empty_positions = len(template.position_variables) - 3
    assert template.relation.part_classes == (Flower, Herb)
    assert values == [
        Flower,
        Herb,
        Herb,
        *[EmptyPosition.PAST_THE_LAST_PART] * number_of_empty_positions,
    ]


def test_the_positions_of_a_list_relation_hold_its_parts_in_their_own_order(
    courses_template,
):
    values = list(
        courses_template.position_values(part_classes=[Starter, MainCourse]).values()
    )
    number_of_empty_positions = len(courses_template.position_variables) - 2
    assert values == [
        Starter,
        MainCourse,
        *[EmptyPosition.PAST_THE_LAST_PART] * number_of_empty_positions,
    ]


def test_a_position_is_named_like_the_element_in_a_query(courses_template):
    courses = variable(Menu, []).courses
    assert [
        position_variable.name
        for position_variable in courses_template.position_variables
    ] == [
        courses[index]._name_
        for index in range(courses_template.maximum_number_of_parts + 1)
    ]


# %% the successions of part classes


def test_the_class_circuit_counts_the_successions_of_an_ordered_relation(
    menu_circuit, courses_template
):
    names = {
        variable.name for variable in menu_circuit.class_probabilistic_circuit.variables
    }
    relation = courses_template.relation
    assert set(relation.part_classes) == {Starter, MainCourse, Dessert}
    assert len(relation.succession_count_names) == len(relation.part_classes) ** 2
    assert set(relation.succession_count_names) <= names


def test_an_unordered_relation_counts_no_successions(plate_circuit):
    relation = plate_circuit.collection_distribution_templates["garnishes"].relation
    assert relation.succession_count_names == []


def test_a_succession_count_counts_how_often_one_class_follows_another(
    courses_template, kitchen
):
    relation = courses_template.relation
    menu = kitchen.menu(
        number_of_starters=1,
        serves_dessert=True,
        generator=np.random.default_rng(0),
    )
    counts = relation.succession_counts_in(instance=menu)
    followed = {name for name, count in counts.items() if count == 1}
    assert followed == {
        relation.succession_count_name(
            predecessor_class=Starter, successor_class=MainCourse
        ),
        relation.succession_count_name(
            predecessor_class=MainCourse, successor_class=Dessert
        ),
    }
    assert set(counts.values()) == {0, 1}


# %% grounding


def test_an_ordered_relation_grounds_a_template_per_part(menu_circuit):
    query = a(Menu)(
        courses=[
            a(Starter)(),
            a(MainCourse)(),
        ]
    )
    query.resolve()
    np.random.seed(0)
    grounded = menu_circuit.ground(query=query)
    names = {variable.name for variable in grounded.variables}
    assert grounded.is_valid()
    assert {
        "Menu.courses[0].calories",
        "Menu.courses[1].calories",
        "Menu.courses[1].portion",
    } <= names
    assert "Menu.courses[0].portion" not in names


def test_grounding_conditions_on_the_successions_of_the_query(menu_circuit):
    relation = menu_circuit.collection_distribution_templates["courses"].relation
    query = a(Menu)(courses=[a(Starter)(), a(MainCourse)()])
    query.resolve()
    np.random.seed(0)
    grounded = menu_circuit.ground(query=query)
    variable_of_name = {variable.name: variable for variable in grounded.variables}
    succession = variable_of_name[
        relation.succession_count_name(
            predecessor_class=Starter, successor_class=MainCourse
        )
    ]
    samples = grounded.marginal(variables=[succession]).sample(amount=50)
    assert set(samples[:, 0]) == {1}


def test_grounding_conditions_on_the_positions_of_the_query(menu_circuit):
    courses = [Starter, MainCourse]
    query = a(Menu)(courses=[a(part_class)() for part_class in courses])
    query.resolve()
    np.random.seed(0)
    grounded = menu_circuit.ground(query=query)
    cheap = a(Menu)(courses=[a(MainCourse)()])
    cheap.where(cheap.price < 20.5)
    cheap_event = UnderspecifiedParameters(
        statement=cheap
    ).truncation_assignments_from_where_conditions
    class_circuit = menu_circuit.class_probabilistic_circuit
    structure = ClassCircuitStructures(circuit=menu_circuit).structure_event(
        structure={"courses": courses}
    )
    expected = class_circuit.probability(
        event=structure & cheap_event
    ) / class_circuit.probability(event=structure)
    assert 0.0 < expected < 1.0
    assert grounded.probability(event=cheap_event) == pytest.approx(expected)


def test_an_unseen_order_in_one_relation_keeps_the_others_conditioned(kitchen):
    circuit = RelationalProbabilisticCircuit().fit(
        instances=kitchen.banquets(count=40, seed=0)
    )
    query = a(Banquet)(
        lunch_courses=[a(Starter)(), a(MainCourse)()],
        dinner_courses=[a(MainCourse)(), a(Starter)()],
    )
    query.resolve()
    grounded = circuit.ground(query=query)
    first_course = circuit.collection_distribution_templates[
        "lunch_courses"
    ].position_variables[0]
    starter_first = SimpleEvent.from_data(
        {first_course: first_course.make_value(value=[Starter])}
    ).as_composite_set()
    assert grounded.probability(event=starter_first) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "courses",
    [[MainCourse, Starter], [Starter, Starter, MainCourse, Dessert]],
    ids=["unseen order", "more parts than seen"],
)
def test_grounding_warns_about_a_structure_the_circuit_rules_out(
    menu_circuit, courses_template, courses, caplog
):
    query = a(Menu)(courses=[a(part_class)() for part_class in courses])
    query.resolve()
    with caplog.at_level(logging.WARNING, logger=exchangeable_grounding.__name__):
        menu_circuit.ground(query=query)
    [record] = [
        record
        for record in caplog.records
        if record.name == exchangeable_grounding.__name__
    ]
    assert courses_template.relation.qualified_field_name in record.getMessage()


def test_grounding_warns_about_more_parts_of_a_set_relation_than_seen(
    plate_circuit, caplog
):
    template = plate_circuit.collection_distribution_templates["garnishes"]
    query = a(Plate)(
        garnishes={a(Herb)() for _ in range(template.maximum_number_of_parts + 1)}
    )
    query.resolve()
    with caplog.at_level(logging.WARNING, logger=exchangeable_grounding.__name__):
        plate_circuit.ground(query=query)
    [record] = [
        record
        for record in caplog.records
        if record.name == exchangeable_grounding.__name__
    ]
    assert template.relation.qualified_field_name in record.getMessage()


def test_grounding_does_not_warn_about_a_structure_seen_in_training(
    menu_circuit, caplog
):
    query = a(Menu)(courses=[a(Starter)(), a(MainCourse)()])
    query.resolve()
    with caplog.at_level(logging.WARNING, logger=exchangeable_grounding.__name__):
        menu_circuit.ground(query=query)
    assert exchangeable_grounding.__name__ not in {
        record.name for record in caplog.records
    }


def test_a_nested_ordered_relation_grounds_with_its_successions(kitchen):
    circuit = RelationalProbabilisticCircuit().fit(
        instances=kitchen.restaurants(count=30, seed=0)
    )
    courses_relation = (
        circuit.collection_distribution_templates["menus"]
        .template_of_part_class(part_class=Menu)
        .collection_distribution_templates["courses"]
        .relation
    )
    query = a(Restaurant)(
        menus=[
            a(Menu)(
                courses=[
                    a(Starter)(),
                    a(MainCourse)(),
                ]
            )
        ]
    )
    query.resolve()
    np.random.seed(0)
    grounded = circuit.ground(query=query)
    names = {variable.name for variable in grounded.variables}
    assert set(courses_relation.part_classes) == {Starter, MainCourse, Dessert}
    assert grounded.is_valid()
    assert {
        f"Restaurant.menus[0].{name}"
        for name in courses_relation.succession_count_names
    } <= names


# %% learning the causal structure


def test_the_successions_of_a_nested_relation_are_ends_of_causal_relations(kitchen):
    restaurants = kitchen.restaurants(count=30, seed=0)
    circuit = RelationalProbabilisticCircuit().fit(instances=restaurants)
    courses_relation = (
        circuit.collection_distribution_templates["menus"]
        .template_of_part_class(part_class=Menu)
        .collection_distribution_templates["courses"]
        .relation
    )
    structure = RelationalCausalStructureLearner(
        class_diagram=ClassDiagram(
            classes=[Restaurant, Menu, Dish, Starter, MainCourse, Dessert]
        ),
        learner=EveryPairJoinedLearner(),
    ).learn(circuit=circuit, instances=restaurants)
    endpoint_names = {
        endpoint.name
        for relation in structure.relations.relations
        for endpoint in (relation.first, relation.second)
    }
    assert set(courses_relation.part_classes) == {Starter, MainCourse, Dessert}
    assert {
        f"Restaurant.menus.{name}" for name in courses_relation.succession_count_names
    } <= endpoint_names


# %% serialization and storage


def test_a_deserialized_circuit_keeps_the_positions(courses_template, menu_circuit):
    restored = from_json(json.loads(json.dumps(to_json(menu_circuit))))
    assert (
        restored.collection_distribution_templates["courses"].position_variables
        == courses_template.position_variables
    )


def test_a_stored_circuit_loads_back_with_the_positions(
    menu_circuit, courses_template, session, database
):
    from krrood.probabilistic_models.orm.ormatic_interface import (
        RelationalProbabilisticCircuitDAO,
    )

    session.add(to_data_access_object(source_object=menu_circuit))
    session.commit()
    session.expire_all()
    loaded = (
        session.scalars(
            select(RelationalProbabilisticCircuitDAO).where(
                RelationalProbabilisticCircuitDAO.class_ == Menu
            )
        )
        .one()
        .from_data_access_object()
    )
    assert (
        loaded.collection_distribution_templates["courses"].position_variables
        == courses_template.position_variables
    )
