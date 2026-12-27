"""
The distribution over the alternative structures a query allows for the relations of a
relational circuit, and drawing the structure before the parameters.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from krrood.entity_query_language.factories import (
    a,
    and_,
    cause,
    entity,
    for_all,
    implies,
    not_,
    or_,
    type_,
    variable,
    variable_from,
)
from krrood.entity_query_language.predicate import (
    HasType,
    HasTypes,
    symbolic_function,
)
from krrood.entity_query_language.query.match import Match
from krrood.parametrization.exceptions import (
    WhereExpressionHasNoRandomEventRepresentation,
)
from krrood.parametrization.model_registries import RelationalCircuitRegistry
from krrood.parametrization.parameterizer import UnderspecifiedParameters
from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from krrood.probabilistic_models.learning.learning_method import LayeredLearning
from krrood.probabilistic_models.learning.structure.jpt.jpt import JointProbabilityTree
from krrood.probabilistic_models.probabilistic_circuit.relational.exceptions import (
    AlternativeIsNotAPatternError,
    CausalQueryLeavesStructureOpenError,
    NoPossibleStructureError,
    SameStructureTwiceError,
    StructureParameterModelsMissingError,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.part_learning_methods import (
    PartLearningMethods,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.relational_probabilistic_circuit import (
    RelationalProbabilisticCircuit,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.open_structure_limits import (
    OpenStructureLimits,
)
from krrood.probabilistic_models.probabilistic_circuit.relational.structure_distribution import (
    StructureDistribution,
    StructureGrounding,
)
from krrood.random_events.product_algebra import Event, SimpleEvent

from .class_circuit_structures import ClassCircuitStructures
from ..dataset.ordered_and_unordered_parts import (
    Dessert,
    Dish,
    DishOfTheDay,
    Flower,
    Herb,
    Kitchen,
    MainCourse,
    Menu,
    Plate,
    PrintedMenu,
    PrintedMenuCard,
    Reception,
    Restaurant,
    SealedPlate,
    Starter,
    TaggedMenu,
    Tray,
    TrayRack,
    WalkInReception,
)

# %% fixtures


@pytest.fixture
def kitchen() -> Kitchen:
    return Kitchen()


@pytest.fixture
def menu_circuit(kitchen: Kitchen) -> RelationalProbabilisticCircuit:
    return RelationalProbabilisticCircuit().fit(
        instances=kitchen.menus(count=40, seed=0)
    )


@pytest.fixture
def layered_menu_circuit(kitchen: Kitchen) -> RelationalProbabilisticCircuit:
    return RelationalProbabilisticCircuit(
        learning_method=LayeredLearning(method=JointProbabilityTree()),
        part_learning_methods=PartLearningMethods(
            default=LayeredLearning(method=JointProbabilityTree())
        ),
    ).fit(instances=kitchen.menus(count=40, seed=0))


@pytest.fixture
def plate_circuit(kitchen: Kitchen) -> RelationalProbabilisticCircuit:
    return RelationalProbabilisticCircuit().fit(
        instances=kitchen.plates(count=30, seed=0)
    )


def one_or_two_courses() -> Match:
    return or_(
        a(Menu)(courses=[a(MainCourse)()]),
        a(Menu)(courses=[a(Starter)(), a(MainCourse)()]),
        a(Menu)(courses=[a(Dessert)(), a(MainCourse)()]),
    )


def backend_of(circuit: RelationalProbabilisticCircuit) -> ProbabilisticBackend:
    """
    :return: A backend that draws from the circuit.
    """
    return ProbabilisticBackend(
        model_registry=RelationalCircuitRegistry(
            relational_probabilistic_circuit=circuit
        )
    )


def part_classes(structure: Match, *, relation_name: str) -> list[type]:
    """
    :return: The class of every part the structure gives the relation, in order.
    """
    return [part._type_ for part in structure._kwargs_[relation_name]]


def probabilities_of_courses(
    structures: StructureDistribution,
) -> dict[tuple[type, ...], float]:
    """
    :return: The probability of every structure of the distribution, keyed by the
        classes of its courses.
    """
    return {
        tuple(structure.part_classes["courses"]): float(np.exp(structure.log_weight))
        for structure in structures.most_probable_structures()
    }


def expected_probabilities_of_courses(
    circuit: RelationalProbabilisticCircuit,
    sequences: list[list[type]],
    condition: Event | None = None,
) -> dict[tuple[type, ...], float]:
    """
    :return: The probability the class circuit gives every sequence of courses, given
        that one of them holds and the condition does.
    """
    probabilities = ClassCircuitStructures(circuit=circuit).probabilities(
        structures=[{"courses": sequence} for sequence in sequences],
        condition=condition,
    )
    return {
        tuple(sequence): probability
        for sequence, probability in zip(sequences, probabilities)
        if probability > 0.0
    }


# %% the structures and their probabilities


def test_the_distribution_holds_the_possible_structures(menu_circuit):
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(
        query=one_or_two_courses()
    )
    assert set(probabilities_of_courses(structures)) == {
        (MainCourse,),
        (Starter, MainCourse),
    }


def test_the_probabilities_of_an_ordered_relation_follow_the_class_circuit(
    menu_circuit,
):
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(
        query=one_or_two_courses()
    )
    assert probabilities_of_courses(structures) == pytest.approx(
        expected_probabilities_of_courses(
            menu_circuit, [[MainCourse], [Starter, MainCourse]]
        )
    )


def test_the_probabilities_of_an_unordered_relation_follow_the_class_circuit(
    plate_circuit,
):
    query = or_(
        a(Plate)(garnishes={a(Herb)()}),
        a(Plate)(garnishes={a(Herb)(), a(Flower)()}),
    )
    structures = StructureGrounding(relational_circuit=plate_circuit).ground(
        query=query
    )
    relation = plate_circuit.collection_distribution_templates["garnishes"].relation
    sequences = [
        relation.positions_of_part_classes(
            part_classes=classes, number_of_positions=len(classes)
        )
        for classes in ([Herb], [Herb, Flower])
    ]
    expected = ClassCircuitStructures(circuit=plate_circuit).probabilities(
        structures=[{"garnishes": sequence} for sequence in sequences]
    )
    assert {
        tuple(structure.part_classes["garnishes"]): float(np.exp(structure.log_weight))
        for structure in structures.most_probable_structures()
    } == pytest.approx(
        {
            tuple(sequence): probability
            for sequence, probability in zip(sequences, expected)
        }
    )


def test_a_layered_circuit_weighs_the_structures_by_its_class_circuit(
    layered_menu_circuit,
):
    structures = StructureGrounding(relational_circuit=layered_menu_circuit).ground(
        query=one_or_two_courses()
    )
    assert probabilities_of_courses(structures) == pytest.approx(
        expected_probabilities_of_courses(
            layered_menu_circuit, [[MainCourse], [Starter, MainCourse]]
        )
    )


def test_a_query_without_alternatives_has_one_structure(menu_circuit):
    query = a(Menu)(courses=[a(MainCourse)()])
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(query=query)
    [structure] = structures.most_probable_structures()
    assert structure.query is query
    assert np.exp(structure.log_weight) == pytest.approx(1.0)


def test_a_query_of_impossible_structures_raises(menu_circuit):
    query = a(Menu)(courses=[a(Dessert)(), a(MainCourse)()])
    with pytest.raises(NoPossibleStructureError):
        StructureGrounding(relational_circuit=menu_circuit).ground(query=query)


def test_more_parts_than_any_training_instance_held_are_impossible(menu_circuit):
    query = a(Menu)(courses=[a(Starter)(), a(MainCourse)(), a(Dessert)(), a(Dessert)()])
    with pytest.raises(NoPossibleStructureError):
        StructureGrounding(relational_circuit=menu_circuit).ground(query=query)


def test_two_alternatives_of_one_structure_raise(menu_circuit):
    query = or_(
        a(Menu)(price=1.0, courses=[a(MainCourse)()]),
        a(Menu)(price=2.0, courses=[a(MainCourse)()]),
    )
    with pytest.raises(SameStructureTwiceError):
        StructureGrounding(relational_circuit=menu_circuit).ground(query=query)


def test_an_alternative_that_is_no_pattern_raises(menu_circuit):
    query = or_(
        a(Menu)(courses=[a(MainCourse)()]),
        variable(Menu, domain=[]).price > 3.0,
    )
    with pytest.raises(AlternativeIsNotAPatternError):
        StructureGrounding(relational_circuit=menu_circuit).ground(query=query)


# %% constraining the structure


def structures_of_courses(structures) -> set[tuple[type, ...]]:
    """
    :return: The classes of the courses of every structure of the distribution.
    """
    return set(probabilities_of_courses(structures))


def open_structures_of_courses(menu_circuit) -> set[tuple[type, ...]]:
    """
    :return: The classes of the courses of every structure of a menu left open.
    """
    return structures_of_courses(
        StructureGrounding(relational_circuit=menu_circuit).ground(query=a(Menu)())
    )


def test_a_condition_on_the_class_of_a_part_keeps_the_structures_that_satisfy_it(
    menu_circuit,
):
    menu = a(Menu)()
    menu.where(type_(menu.courses[0]) == Starter)
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(query=menu)
    assert structures_of_courses(structures) == {
        courses
        for courses in open_structures_of_courses(menu_circuit)
        if courses[0] is Starter
    }


def test_the_structures_that_satisfy_a_condition_keep_their_relative_probabilities(
    menu_circuit,
):
    menu = a(Menu)()
    menu.where(type_(menu.courses[0]) == Starter)
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(query=menu)
    assert probabilities_of_courses(structures) == pytest.approx(
        expected_probabilities_of_courses(
            menu_circuit,
            [list(courses) for courses in probabilities_of_courses(structures)],
        )
    )


def test_conditions_on_part_classes_combine_as_propositions(menu_circuit):
    menu = a(Menu)()
    menu.where(
        or_(
            type_(menu.courses[0]) == MainCourse,
            not_(type_(menu.courses[2]) == Dessert),
        )
    )
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(query=menu)
    assert structures_of_courses(structures) == {
        courses
        for courses in open_structures_of_courses(menu_circuit)
        if courses[0] is MainCourse or (len(courses) > 2 and courses[2] is not Dessert)
    }


def test_a_negated_condition_on_a_part_needs_the_part(menu_circuit):
    menu = a(Menu)()
    menu.where(type_(menu.courses[1]) != Dessert)
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(query=menu)
    assert structures_of_courses(structures) == {
        courses
        for courses in open_structures_of_courses(menu_circuit)
        if len(courses) >= 2 and courses[1] is not Dessert
    }


def test_has_type_of_a_part_keeps_the_structures_whose_part_is_of_its_type(
    menu_circuit,
):
    menu = a(Menu)()
    menu.where(HasType(variable=menu.courses[0], types_=Starter))
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(query=menu)
    assert structures_of_courses(structures) == {
        courses
        for courses in open_structures_of_courses(menu_circuit)
        if courses[0] is Starter
    }


def test_has_type_admits_the_subclasses_of_its_type(menu_circuit):
    menu = a(Menu)()
    menu.where(HasType(variable=menu.courses[1], types_=Dish))
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(query=menu)
    assert structures_of_courses(structures) == {
        courses
        for courses in open_structures_of_courses(menu_circuit)
        if len(courses) >= 2
    }


def test_has_types_admits_any_of_its_types(menu_circuit):
    menu = a(Menu)()
    menu.where(HasTypes(variable=menu.courses[1], types_=(Starter, Dessert)))
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(query=menu)
    assert structures_of_courses(structures) == {
        courses
        for courses in open_structures_of_courses(menu_circuit)
        if courses[1:2] in ((Starter,), (Dessert,))
    }


# %% positions counted from the end


def test_a_condition_on_the_last_part_keeps_the_structures_ending_so(menu_circuit):
    menu = a(Menu)()
    menu.where(type_(menu.courses[-1]) == Dessert)
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(query=menu)
    assert structures_of_courses(structures) == {
        courses
        for courses in open_structures_of_courses(menu_circuit)
        if courses[-1] is Dessert
    }


def test_a_condition_on_the_last_part_weighs_like_the_list_it_ends(menu_circuit):
    menu = a(Menu)()
    menu.where(type_(menu.courses[-1]) == Dessert)
    grounding = StructureGrounding(relational_circuit=menu_circuit)
    assert probabilities_of_courses(grounding.ground(query=menu)) == pytest.approx(
        probabilities_of_courses(
            grounding.ground(query=a(Menu)(courses=[..., a(Dessert)()]))
        )
    )


def test_a_negated_condition_on_a_part_counted_from_the_end_needs_the_part(
    menu_circuit,
):
    menu = a(Menu)()
    menu.where(type_(menu.courses[-2]) != Starter)
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(query=menu)
    assert structures_of_courses(structures) == {
        courses
        for courses in open_structures_of_courses(menu_circuit)
        if len(courses) >= 2 and courses[-2] is not Starter
    }


def test_positions_counted_from_either_end_combine_as_propositions(menu_circuit):
    menu = a(Menu)()
    menu.where(
        or_(
            type_(menu.courses[0]) == Starter,
            not_(type_(menu.courses[-1]) == Dessert),
        )
    )
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(query=menu)
    assert structures_of_courses(structures) == {
        courses
        for courses in open_structures_of_courses(menu_circuit)
        if courses[0] is Starter or courses[-1] is not Dessert
    }


def test_has_type_of_the_last_part_keeps_the_structures_ending_in_its_type(
    menu_circuit,
):
    menu = a(Menu)()
    menu.where(HasTypes(variable=menu.courses[-1], types_=(Starter, MainCourse)))
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(query=menu)
    assert structures_of_courses(structures) == {
        courses
        for courses in open_structures_of_courses(menu_circuit)
        if courses[-1] in (Starter, MainCourse)
    }


def test_a_condition_on_a_parameter_of_the_last_part_weighs_its_class(
    kitchen, menu_circuit, menu_registry
):
    courses = [
        course for menu in kitchen.menus(count=40, seed=0) for course in menu.courses
    ]
    between_main_courses_and_the_rest = (
        max(course.calories for course in courses if type(course) is not MainCourse)
        + min(course.calories for course in courses if type(course) is MainCourse)
    ) / 2
    menu = a(Menu)()
    menu.where(menu.courses[-1].calories > between_main_courses_and_the_rest)
    structures = StructureGrounding(
        relational_circuit=menu_circuit, parameter_models=menu_registry
    ).ground(query=menu)
    assert structures_of_courses(structures) == {
        courses
        for courses in open_structures_of_courses(menu_circuit)
        if courses[-1] is MainCourse
    }


def test_the_backend_draws_instances_whose_last_part_satisfies_a_condition(
    menu_registry,
):
    backend = ProbabilisticBackend(model_registry=menu_registry)
    menu = a(Menu)()
    menu.where(type_(menu.courses[-1]) == Dessert)
    menus = list(menu.limit(n=20).evaluate(backend=backend))
    assert len(menus) == 20
    assert {type(drawn.courses[-1]) for drawn in menus} == {Dessert}


def test_a_comparison_of_two_attributes_raises(menu_circuit):
    menu = a(Menu)()
    menu.where(menu.price > menu.courses[0].calories)
    with pytest.raises(WhereExpressionHasNoRandomEventRepresentation):
        StructureGrounding(relational_circuit=menu_circuit).ground(query=menu)


# %% conditions on parameters


@pytest.fixture
def menu_registry(menu_circuit) -> RelationalCircuitRegistry:
    return RelationalCircuitRegistry(relational_probabilistic_circuit=menu_circuit)


def test_a_condition_on_an_attribute_of_the_owner_truncates_the_class_circuit(
    menu_circuit,
):
    menu = a(Menu)()
    menu.where(menu.price > 25.0)
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(query=menu)
    open_sequences = [
        list(courses) for courses in open_structures_of_courses(menu_circuit)
    ]
    priced = a(Menu)(courses=[a(MainCourse)()])
    priced.where(priced.price > 25.0)
    assert probabilities_of_courses(structures) == pytest.approx(
        expected_probabilities_of_courses(
            menu_circuit,
            open_sequences,
            UnderspecifiedParameters(
                statement=priced
            ).truncation_assignments_from_where_conditions,
        )
    )


def test_a_condition_on_an_attribute_of_the_owner_shifts_the_structures(
    menu_circuit,
):
    menu = a(Menu)()
    menu.where(menu.price > 25.0)
    expensive = probabilities_of_courses(
        StructureGrounding(relational_circuit=menu_circuit).ground(query=menu)
    )
    every = probabilities_of_courses(
        StructureGrounding(relational_circuit=menu_circuit).ground(query=a(Menu)())
    )
    three_courses = (Starter, MainCourse, Dessert)
    assert expensive[three_courses] > every[three_courses]


def test_only_the_structures_a_mixed_condition_leaves_to_parameters_carry_one(
    menu_circuit,
):
    menu = a(Menu)()
    menu.where(or_(type_(menu.courses[0]) == Starter, menu.price > 15.0))
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(query=menu)
    assert {
        structure.part_classes["courses"][0] is Starter
        for structure in structures.most_probable_structures()
        if structure.parameter_condition is None
    } == {True}
    assert {
        structure.part_classes["courses"][0] is Starter
        for structure in structures.most_probable_structures()
        if structure.parameter_condition is not None
    } == {False}


def test_a_condition_on_a_parameter_of_a_part_needs_the_part(
    menu_circuit, menu_registry
):
    menu = a(Menu)()
    menu.where(menu.courses[2].calories > 0.0)
    structures = StructureGrounding(
        relational_circuit=menu_circuit, parameter_models=menu_registry
    ).ground(query=menu)
    assert structures_of_courses(structures) == {
        courses
        for courses in open_structures_of_courses(menu_circuit)
        if len(courses) >= 3
    }


def test_a_condition_on_a_parameter_of_a_part_needs_the_models_of_parameters(
    menu_circuit,
):
    menu = a(Menu)()
    menu.where(menu.courses[0].calories > 0.0)
    with pytest.raises(StructureParameterModelsMissingError):
        StructureGrounding(relational_circuit=menu_circuit).ground(query=menu)


def test_the_backend_draws_instances_that_satisfy_a_condition_on_a_parameter(
    menu_registry,
):
    backend = ProbabilisticBackend(model_registry=menu_registry)
    menu = a(Menu)()
    menu.where(menu.price > 25.0)
    menus = list(menu.limit(n=20).evaluate(backend=backend))
    assert len(menus) == 20
    assert all(drawn.price > 25.0 for drawn in menus)


def test_a_list_ending_in_an_ellipsis_begins_with_its_parts(menu_circuit):
    query = a(Menu)(courses=[a(Starter)(), ...])
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(query=query)
    assert structures_of_courses(structures) == {
        courses
        for courses in open_structures_of_courses(menu_circuit)
        if courses[0] is Starter
    }


def test_a_list_beginning_with_an_ellipsis_ends_with_its_parts(menu_circuit):
    query = a(Menu)(courses=[..., a(Dessert)()])
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(query=query)
    assert structures_of_courses(structures) == {
        courses
        for courses in open_structures_of_courses(menu_circuit)
        if courses[-1] is Dessert
    }


def test_a_stated_part_of_a_partly_open_list_keeps_its_pattern(menu_circuit):
    starter = a(Starter)(calories=300.0)
    query = a(Menu)(courses=[starter, ...])
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(query=query)
    assert all(
        structure.query._kwargs_["courses"][0] is starter
        for structure in structures.most_probable_structures()
    )


def test_a_partly_open_unordered_relation_holds_its_parts(plate_circuit):
    grounding = StructureGrounding(relational_circuit=plate_circuit)
    open_structures = grounding.ground(query=a(Plate)())
    structures = grounding.ground(query=a(Plate)(garnishes={a(Flower)(), ...}))

    def garnish_counts(distribution) -> set[tuple[int, int]]:
        return {
            (classes.count(Herb), classes.count(Flower))
            for classes in (
                part_classes(structure.query, relation_name="garnishes")
                for structure in distribution.most_probable_structures()
            )
        }

    assert garnish_counts(structures) == {
        counts for counts in garnish_counts(open_structures) if counts[1] >= 1
    }


def test_the_backend_draws_instances_that_satisfy_a_condition_on_part_classes(
    menu_circuit,
):
    backend = ProbabilisticBackend(
        model_registry=RelationalCircuitRegistry(
            relational_probabilistic_circuit=menu_circuit
        )
    )
    menu = a(Menu)()
    menu.where(type_(menu.courses[0]) == Starter)
    menus = list(menu.limit(n=20).evaluate(backend=backend))
    assert len(menus) == 20
    assert {type(menu.courses[0]) for menu in menus} == {Starter}


# %% the circuit over the structures


def test_the_circuit_holds_the_structures_of_more_than_ten_positions(kitchen):
    circuit = RelationalProbabilisticCircuit().fit(
        instances=kitchen.menus_of_starters(largest_number_of_starters=10, seed=0)
    )
    long_courses = [*([Starter] * 10), MainCourse]
    structures = StructureGrounding(relational_circuit=circuit).ground(
        query=or_(
            a(Menu)(courses=[a(MainCourse)()]),
            a(Menu)(courses=[a(part_class)() for part_class in long_courses]),
        )
    )
    assert probabilities_of_courses(structures) == pytest.approx(
        expected_probabilities_of_courses(circuit, [[MainCourse], long_courses])
    )


def test_the_circuit_conditions_the_structures_on_a_part(menu_circuit):
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(
        query=one_or_two_courses()
    )
    first_course = structures.circuit.get_variable_by_name(name="Menu.courses[0]")
    starter_first = (
        SimpleEvent.from_data({first_course: first_course.make_value(value=[Starter])})
        .as_composite_set()
        .fill_missing_variables_pure(variables=structures.circuit.variables)
    )
    conditioned = StructureDistribution(
        circuit=structures.circuit.log_truncated(event=starter_first).distribution,
        alternatives=structures.alternatives,
    )
    assert probabilities_of_courses(conditioned) == pytest.approx(
        {(Starter, MainCourse): 1.0}
    )


def test_structures_are_drawn_by_their_probabilities(menu_circuit):
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(
        query=one_or_two_courses()
    )
    np.random.seed(0)
    drawn = {
        len(part_classes(structure.query, relation_name="courses")): (
            structure.number_of_draws
        )
        for structure in structures.sample_structures(number_of_samples=2000)
    }
    assert drawn[2] / 2000 == pytest.approx(
        probabilities_of_courses(structures)[Starter, MainCourse], abs=0.05
    )


def test_the_most_probable_structure_has_the_highest_probability(menu_circuit):
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(
        query=one_or_two_courses()
    )
    probabilities = probabilities_of_courses(structures)
    assert part_classes(
        structures.most_probable_structure(), relation_name="courses"
    ) == list(max(probabilities, key=probabilities.get))


def test_an_open_query_keeps_every_structure_without_a_condition_on_a_part(
    menu_circuit,
):
    structures = StructureGrounding(
        relational_circuit=menu_circuit,
        open_structure_limits=OpenStructureLimits(maximum_number_of_structures=1),
    ).ground(query=a(Menu)())
    assert sum(probabilities_of_courses(structures).values()) == pytest.approx(1.0)
    assert len(probabilities_of_courses(structures)) == 4


# %% drawing the structure before the parameters


def test_the_backend_draws_instances_of_the_structures_of_alternatives(menu_circuit):
    backend = ProbabilisticBackend(
        model_registry=RelationalCircuitRegistry(
            relational_probabilistic_circuit=menu_circuit
        ),
        number_of_samples=20,
    )
    menus = list(backend.evaluate(expression=one_or_two_courses()))
    assert len(menus) == 20
    assert {tuple(type(course) for course in menu.courses) for menu in menus} <= {
        (MainCourse,),
        (Starter, MainCourse),
    }


def test_the_backend_draws_instances_of_an_open_relation(menu_circuit):
    backend = ProbabilisticBackend(
        model_registry=RelationalCircuitRegistry(
            relational_probabilistic_circuit=menu_circuit
        )
    )
    menus = list(a(Menu)().limit(n=30).evaluate(backend=backend))
    assert len(menus) == 30
    assert {tuple(type(course) for course in menu.courses) for menu in menus} <= {
        (MainCourse,),
        (Starter, MainCourse),
        (MainCourse, Dessert),
        (Starter, MainCourse, Dessert),
    }


def garnish_classes(plates: list[Plate]) -> set[tuple[type, ...]]:
    """
    :return: The classes of the garnishes of every plate, sorted by name.
    """
    return {
        tuple(sorted((type(garnish) for garnish in plate.garnishes), key=str))
        for plate in plates
    }


def test_the_backend_draws_instances_of_an_open_unordered_relation(
    plate_circuit, kitchen
):
    backend = ProbabilisticBackend(
        model_registry=RelationalCircuitRegistry(
            relational_probabilistic_circuit=plate_circuit
        )
    )
    plates = list(a(Plate)().limit(n=20).evaluate(backend=backend))
    assert len(plates) == 20
    assert garnish_classes(plates) <= garnish_classes(kitchen.plates(count=30, seed=0))


def test_the_backend_draws_instances_of_a_stated_unordered_relation(plate_circuit):
    backend = ProbabilisticBackend(
        model_registry=RelationalCircuitRegistry(
            relational_probabilistic_circuit=plate_circuit
        )
    )
    query = a(Plate)(garnishes={a(Herb)(), a(Flower)()})
    plates = list(query.limit(n=10).evaluate(backend=backend))
    assert len(plates) == 10
    assert garnish_classes(plates) == {tuple(sorted((Flower, Herb), key=str))}


def test_drawing_alternatives_leaves_their_limits_unset(menu_circuit):
    alternatives = [
        a(Menu)(courses=[a(MainCourse)()]),
        a(Menu)(courses=[a(Starter)(), a(MainCourse)()]),
    ]
    list(backend_of(menu_circuit).evaluate(expression=or_(*alternatives)))
    assert [alternative._limit_ for alternative in alternatives] == [None, None]


# %% conditions that meet in one part, or name an unknown class


def test_conditions_from_either_end_on_the_only_part_both_hold(menu_circuit):
    menu = a(Menu)()
    menu.where(menu.courses[0].calories < 500.0, menu.courses[-1].calories > 500.0)
    menus = list(menu.limit(n=20).evaluate(backend=backend_of(menu_circuit)))
    assert {tuple(type(course) for course in menu.courses) for menu in menus} == {
        (Starter, MainCourse)
    }


def test_no_part_is_of_a_class_the_relation_was_not_fitted_on(menu_circuit):
    menu = a(Menu)()
    menu.where(type_(menu.courses[0]) == Dish)
    with pytest.raises(NoPossibleStructureError):
        StructureGrounding(relational_circuit=menu_circuit).ground(query=menu)


@pytest.mark.parametrize("index", [0, -1])
def test_every_part_is_of_another_class_than_one_the_relation_was_not_fitted_on(
    menu_circuit, index
):
    menu = a(Menu)()
    menu.where(type_(menu.courses[index]) != Dish)
    grounding = StructureGrounding(relational_circuit=menu_circuit)
    assert probabilities_of_courses(grounding.ground(query=menu)) == pytest.approx(
        probabilities_of_courses(grounding.ground(query=a(Menu)()))
    )


def test_a_negated_condition_no_part_satisfies_holds_for_every_structure(menu_circuit):
    menu = a(Menu)()
    menu.where(not_(type_(menu.courses[0]) == Dish))
    grounding = StructureGrounding(relational_circuit=menu_circuit)
    assert probabilities_of_courses(grounding.ground(query=menu)) == pytest.approx(
        probabilities_of_courses(grounding.ground(query=a(Menu)()))
    )


# %% parts whose own relations are open


def test_a_condition_on_the_owner_of_a_part_left_open_holds(kitchen):
    circuit = RelationalProbabilisticCircuit().fit(
        instances=kitchen.restaurants(count=40, seed=0)
    )
    restaurant = a(Restaurant)(menus=[a(Menu)(), a(Menu)()])
    restaurant.where(restaurant.seats > 40.0)
    restaurants = list(restaurant.limit(n=10).evaluate(backend=backend_of(circuit)))
    assert len(restaurants) == 10
    assert all(restaurant.seats > 40.0 for restaurant in restaurants)
    assert all(menu.courses for restaurant in restaurants for menu in restaurant.menus)


def test_a_part_left_open_in_a_stated_tuple_is_drawn(kitchen):
    circuit = RelationalProbabilisticCircuit().fit(
        instances=[
            PrintedMenuCard(weight=restaurant.seats, menus=tuple(restaurant.menus))
            for restaurant in kitchen.restaurants(count=40, seed=0)
        ]
    )
    query = a(PrintedMenuCard)(menus=(a(Menu)(), a(Menu)()))
    cards = list(query.limit(n=5).evaluate(backend=backend_of(circuit)))
    assert len(cards) == 5
    assert all(menu.courses for card in cards for menu in card.menus)


# %% the types of drawn collections and optional parts


def test_the_parts_drawn_for_a_tuple_are_a_tuple(kitchen):
    circuit = RelationalProbabilisticCircuit().fit(
        instances=[
            PrintedMenu(price=menu.price, courses=tuple(menu.courses))
            for menu in kitchen.menus(count=40, seed=0)
        ]
    )
    menus = list(a(PrintedMenu)().limit(n=10).evaluate(backend=backend_of(circuit)))
    assert {type(menu.courses) for menu in menus} == {tuple}


def test_the_parts_drawn_for_a_frozen_set_are_a_frozen_set(kitchen):
    circuit = RelationalProbabilisticCircuit().fit(
        instances=[
            SealedPlate(diameter=plate.diameter, garnishes=frozenset(plate.garnishes))
            for plate in kitchen.plates(count=30, seed=0)
        ]
    )
    plates = list(a(SealedPlate)().limit(n=10).evaluate(backend=backend_of(circuit)))
    assert {type(plate.garnishes) for plate in plates} == {frozenset}


def test_an_optional_part_stated_as_none_is_no_part(kitchen):
    menus = kitchen.menus(count=40, seed=0)
    circuit = RelationalProbabilisticCircuit().fit(
        instances=[
            Reception(
                guests=float(index),
                snacks=menu.courses,
                menu=menu if index % 8 < 4 else None,
            )
            for index, menu in enumerate(menus)
        ]
    )
    query = a(Reception)(menu=None)
    receptions = list(query.limit(n=10).evaluate(backend=backend_of(circuit)))
    assert len(receptions) == 10
    assert {reception.menu for reception in receptions} == {None}


# %% fields the circuit does not model as relations


@pytest.mark.parametrize("stated_fields", [{}, {"courses": [a(MainCourse)()]}])
def test_collections_no_training_instance_held_parts_in_keep_their_default(
    kitchen, stated_fields
):
    circuit = RelationalProbabilisticCircuit().fit(
        instances=[
            TaggedMenu(price=menu.price, courses=menu.courses)
            for menu in kitchen.menus(count=40, seed=0)
        ]
    )
    query = a(TaggedMenu)(**stated_fields)
    menus = list(query.limit(n=10).evaluate(backend=backend_of(circuit)))
    assert len(menus) == 10
    assert all(menu.tags == [] and menu.extras == [] for menu in menus)


def test_an_object_of_an_abstract_class_without_a_modelled_class_is_drawn(kitchen):
    circuit = RelationalProbabilisticCircuit().fit(
        instances=[
            DishOfTheDay(price=menu.price, dish=Starter(calories=menu.price))
            for menu in kitchen.menus(count=40, seed=0)
        ]
    )
    offers = list(a(DishOfTheDay)().limit(n=5).evaluate(backend=backend_of(circuit)))
    assert len(offers) == 5
    assert all(isinstance(offer.dish, Dish) for offer in offers)


# %% weighing structures by the values a query states


@pytest.fixture
def restaurant_registry(kitchen: Kitchen) -> RelationalCircuitRegistry:
    return RelationalCircuitRegistry(
        relational_probabilistic_circuit=RelationalProbabilisticCircuit().fit(
            instances=kitchen.restaurants(count=40, seed=0)
        )
    )


def course_classes(menu: Menu | Tray) -> tuple[type, ...]:
    """
    :return: The class of every course of the menu or tray, in order.
    """
    return tuple(type(course) for course in menu.courses)


def test_a_stated_value_of_the_owner_weighs_the_structures(menu_circuit):
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(
        query=a(Menu)(price=30.5)
    )
    assert probabilities_of_courses(structures) == pytest.approx(
        {(Starter, MainCourse, Dessert): 1.0}
    )


def test_a_stated_value_weighs_the_structures_by_their_joint_density(menu_circuit):
    circuit = menu_circuit.class_probabilistic_circuit
    [price] = [
        variable for variable in circuit.variables if variable.name == "Menu.price"
    ]
    template = menu_circuit.collection_distribution_templates["courses"]
    sequences = [(Starter, MainCourse), (MainCourse, Dessert)]
    densities = np.exp(
        [
            circuit.marginal_log_likelihood(
                point={price: 20.5, **template.position_values(part_classes=sequence)}
            )
            for sequence in sequences
        ]
    )
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(
        query=a(Menu)(price=20.5)
    )
    assert probabilities_of_courses(structures) == pytest.approx(
        dict(zip(sequences, densities / densities.sum()))
    )


def test_the_backend_draws_structures_that_fit_a_stated_value(menu_circuit):
    query = a(Menu)(price=20.5)
    menus = list(query.limit(n=20).evaluate(backend=backend_of(menu_circuit)))
    assert {menu.price for menu in menus} == {20.5}
    assert {course_classes(menu) for menu in menus} == {
        (Starter, MainCourse),
        (MainCourse, Dessert),
    }


def test_a_stated_value_that_no_structure_admits_raises(menu_circuit):
    with pytest.raises(NoPossibleStructureError):
        StructureGrounding(relational_circuit=menu_circuit).ground(
            query=a(Menu)(price=1000.0)
        )


def test_a_stated_value_of_a_part_no_structure_admits_raises(menu_registry):
    grounding = menu_registry.structure_grounding()
    with pytest.raises(NoPossibleStructureError):
        grounding.ground(query=a(Menu)(courses=[a(Starter)(calories=1000.0), ...]))


def test_a_value_every_alternative_states_weighs_them(menu_circuit):
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(
        query=or_(
            a(Menu)(price=20.5, courses=[a(MainCourse)()]),
            a(Menu)(price=20.5, courses=[a(Starter)(), a(MainCourse)()]),
        )
    )
    assert probabilities_of_courses(structures) == pytest.approx(
        {(Starter, MainCourse): 1.0}
    )


def test_a_value_only_one_alternative_states_does_not_weigh_it(menu_circuit):
    main_course, two_courses = [MainCourse], [Starter, MainCourse]
    structures = StructureGrounding(relational_circuit=menu_circuit).ground(
        query=or_(
            a(Menu)(price=10.5, courses=[a(MainCourse)()]),
            a(Menu)(courses=[a(Starter)(), a(MainCourse)()]),
        )
    )
    assert probabilities_of_courses(structures) == pytest.approx(
        expected_probabilities_of_courses(menu_circuit, [main_course, two_courses])
    )


def test_a_part_value_only_one_alternative_states_does_not_weigh_it(
    menu_circuit, menu_registry, kitchen
):
    starter = kitchen.menus(count=40, seed=0)[1].courses[0]
    structures = menu_registry.structure_grounding().ground(
        query=or_(
            a(Menu)(courses=[a(MainCourse)()]),
            a(Menu)(courses=[a(Starter)(calories=starter.calories), a(MainCourse)()]),
        )
    )
    assert probabilities_of_courses(structures) == pytest.approx(
        expected_probabilities_of_courses(
            menu_circuit, [[MainCourse], [Starter, MainCourse]]
        )
    )


# %% conditions on parts that have relations of their own


def test_a_condition_on_a_part_weighs_the_structures_of_the_part(restaurant_registry):
    restaurant = a(Restaurant)()
    restaurant.where(restaurant.menus[0].price > 20.0)
    restaurants = list(
        restaurant.limit(n=10).evaluate(
            backend=ProbabilisticBackend(model_registry=restaurant_registry)
        )
    )
    assert len(restaurants) == 10
    assert all(drawn.menus[0].price > 20.0 for drawn in restaurants)
    assert {course_classes(drawn.menus[0]) for drawn in restaurants} <= {
        (Starter, MainCourse),
        (MainCourse, Dessert),
    }


@pytest.mark.parametrize("index", [0, -1])
def test_a_condition_on_a_part_of_a_part_keeps_the_structures_that_have_it(
    restaurant_registry, index
):
    restaurant = a(Restaurant)()
    restaurant.where(restaurant.menus[1].courses[index].calories < 220.0)
    restaurants = list(
        restaurant.limit(n=10).evaluate(
            backend=ProbabilisticBackend(model_registry=restaurant_registry)
        )
    )
    assert len(restaurants) == 10
    assert all(drawn.menus[1].courses[index].calories < 220.0 for drawn in restaurants)


def test_a_condition_on_a_part_that_a_part_lacks_does_not_hold(restaurant_registry):
    restaurant = a(Restaurant)()
    restaurant.where(restaurant.menus[0].courses[1].calories > 0.0)
    restaurants = list(
        restaurant.limit(n=10).evaluate(
            backend=ProbabilisticBackend(model_registry=restaurant_registry)
        )
    )
    assert {len(drawn.menus[0].courses) for drawn in restaurants} == {2}


def test_a_part_weighs_its_structures_by_a_value_stated_for_it(restaurant_registry):
    query = a(Restaurant)(menus=[a(Menu)(price=20.5), a(Menu)()])
    restaurants = list(
        query.limit(n=10).evaluate(
            backend=ProbabilisticBackend(model_registry=restaurant_registry)
        )
    )
    assert len(restaurants) == 10
    assert {course_classes(drawn.menus[0]) for drawn in restaurants} <= {
        (Starter, MainCourse),
        (MainCourse, Dessert),
    }


# %% conditions of the pattern of a part


@pytest.mark.parametrize(
    "stated_fields",
    [{}, {"courses": [a(Starter)(), a(MainCourse)()]}],
)
def test_a_part_satisfies_the_condition_of_its_pattern(
    restaurant_registry, stated_fields
):
    menu = a(Menu)(**stated_fields)
    menu.where(menu.price > 20.2)
    restaurants = list(
        a(Restaurant)(menus=[menu, a(Menu)()])
        .limit(n=10)
        .evaluate(backend=ProbabilisticBackend(model_registry=restaurant_registry))
    )
    assert len(restaurants) == 10
    assert all(drawn.menus[0].price > 20.2 for drawn in restaurants)
    assert {course_classes(drawn.menus[0]) for drawn in restaurants} <= {
        (Starter, MainCourse),
        (MainCourse, Dessert),
    }


def test_the_pattern_of_a_part_constrains_the_classes_of_its_parts(
    restaurant_registry,
):
    menu = a(Menu)()
    menu.where(type_(menu.courses[0]) == Starter)
    restaurants = list(
        a(Restaurant)(menus=[menu, ...])
        .limit(n=10)
        .evaluate(backend=ProbabilisticBackend(model_registry=restaurant_registry))
    )
    assert {course_classes(drawn.menus[0]) for drawn in restaurants} == {
        (Starter, MainCourse)
    }


def test_the_condition_of_the_pattern_of_an_optional_part_holds(kitchen):
    menus = kitchen.menus(count=40, seed=0)
    circuit = RelationalProbabilisticCircuit().fit(
        instances=[
            Reception(
                guests=float(index),
                snacks=menu.courses,
                menu=menu if index % 8 < 4 else None,
            )
            for index, menu in enumerate(menus)
        ]
    )
    menu = a(Menu)()
    menu.where(menu.price > 30.0)
    query = a(Reception)(menu=menu)
    receptions = list(query.limit(n=10).evaluate(backend=backend_of(circuit)))
    assert len(receptions) == 10
    assert all(reception.menu.price > 30.0 for reception in receptions)


def test_the_condition_of_the_pattern_of_an_unordered_part_holds(plate_circuit):
    flower = a(Flower)()
    flower.where(flower.weight > 0.2)
    query = a(Plate)(garnishes={flower, ...})
    plates = list(query.limit(n=10).evaluate(backend=backend_of(plate_circuit)))
    assert len(plates) == 10
    assert all(
        any(
            isinstance(garnish, Flower) and garnish.weight > 0.2
            for garnish in plate.garnishes
        )
        for plate in plates
    )


# %% optional parts a query does not state


@pytest.mark.parametrize("stated_fields", [{}, {"snacks": [a(MainCourse)()]}])
def test_an_optional_part_a_query_does_not_state_keeps_its_default(
    kitchen, stated_fields
):
    menus = kitchen.menus(count=40, seed=0)
    circuit = RelationalProbabilisticCircuit().fit(
        instances=[
            WalkInReception(
                guests=float(index),
                snacks=menu.courses,
                menu=menu if index % 8 < 4 else None,
            )
            for index, menu in enumerate(menus)
        ]
    )
    query = a(WalkInReception)(**stated_fields)
    receptions = list(query.limit(n=10).evaluate(backend=backend_of(circuit)))
    assert len(receptions) == 10
    assert {reception.menu for reception in receptions} == {None}


# %% unordered relations of many structures


def test_an_open_unordered_relation_of_four_kinds_holds_the_possible_structures(
    kitchen,
):
    plates = kitchen.plates_of_four_kinds(largest_number_of_a_kind=3, count=60, seed=0)
    circuit = RelationalProbabilisticCircuit().fit(instances=plates)
    structures = (
        StructureGrounding(relational_circuit=circuit)
        .ground(query=a(Plate)())
        .most_probable_structures()
    )
    garnishes = [structure.part_classes["garnishes"] for structure in structures]
    assert len({tuple(classes) for classes in garnishes}) == len(garnishes)
    assert np.exp([structure.log_weight for structure in structures]) == pytest.approx(
        ClassCircuitStructures(circuit=circuit).probabilities(
            structures=[{"garnishes": classes} for classes in garnishes]
        )
    )
    assert garnish_classes(plates) <= {tuple(classes) for classes in garnishes}


# %% drawing instances of one structure from one model


def test_statements_that_drew_the_same_structure_are_drawn_together(
    restaurant_registry,
):
    query = a(Restaurant)(menus=[a(Menu)(), a(Menu)()])
    grounding = restaurant_registry.structure_grounding()
    grounding.leaves_structure_open(query=query)
    statements = grounding.draw_statements(query=query, number_of_draws=100)
    structures = [
        tuple(
            tuple(course._type_ for course in menu._kwargs_["courses"])
            for menu in statement.query._kwargs_["menus"]
        )
        for statement in statements
    ]
    assert len(set(structures)) == len(structures)
    assert sum(statement.number_of_draws for statement in statements) == 100


def test_a_statement_without_open_parts_is_drawn_unchanged(restaurant_registry):
    query = a(Restaurant)(menus=[a(Menu)(courses=[a(MainCourse)()])])
    grounding = restaurant_registry.structure_grounding()
    grounding.leaves_structure_open(query=query)
    [statement] = grounding.draw_statements(query=query, number_of_draws=5)
    assert statement.query is query
    assert statement.number_of_draws == 5


# %% stated patterns shared by the structures they are part of


def test_a_condition_on_a_pattern_stated_after_an_ellipsis_holds(menu_circuit):
    menu = a(Menu)(courses=[..., a(Dessert)()])
    menu.where(menu.courses[-1].calories > 300.0)
    menus = list(menu.limit(n=40).evaluate(backend=backend_of(menu_circuit)))
    assert {len(menu.courses) for menu in menus} == {2, 3}
    assert all(menu.courses[-1].calories > 300.0 for menu in menus)


def test_a_condition_nested_in_a_pattern_stated_after_an_ellipsis_holds(
    restaurant_registry,
):
    dessert = a(Dessert)()
    dessert.where(dessert.sugar > 30.0)
    query = a(Restaurant)(menus=[..., a(Menu)(courses=[..., dessert])])
    backend = ProbabilisticBackend(model_registry=restaurant_registry)
    restaurants = list(query.limit(n=10).evaluate(backend=backend))
    assert len(restaurants) == 10
    assert all(
        restaurant.menus[-1].courses[-1].sugar > 30.0 for restaurant in restaurants
    )


def test_the_values_stated_in_two_open_parts_of_one_class_stay_apart(
    kitchen, restaurant_registry
):
    first, second = [
        menu.courses[0].calories
        for restaurant in kitchen.restaurants(count=40, seed=0)
        for menu in restaurant.menus
        if isinstance(menu.courses[0], MainCourse)
    ][:2]
    query = a(Restaurant)(
        menus=[
            a(Menu)(courses=[a(MainCourse)(calories=first), ...]),
            a(Menu)(courses=[a(MainCourse)(calories=second), ...]),
        ]
    )
    backend = ProbabilisticBackend(model_registry=restaurant_registry)
    restaurants = list(query.limit(n=10).evaluate(backend=backend))
    assert len(restaurants) == 10
    assert all(
        [menu.courses[0].calories for menu in restaurant.menus] == [first, second]
        for restaurant in restaurants
    )
    assert any(
        restaurant.menus[0].price != restaurant.menus[1].price
        for restaurant in restaurants
    )


def test_a_condition_nested_in_a_part_stated_in_a_set_holds(kitchen):
    menus = kitchen.menus(count=80, seed=0)
    circuit = RelationalProbabilisticCircuit().fit(
        instances=[
            TrayRack(
                height=float(index),
                trays={
                    Tray(weight=menu.price, courses=menu.courses)
                    for menu in menus[2 * index : 2 * index + 2]
                },
            )
            for index in range(40)
        ]
    )
    dessert = a(Dessert)()
    dessert.where(dessert.sugar > 30.0)
    query = a(TrayRack)(trays={a(Tray)(courses=[a(MainCourse)(), dessert]), ...})
    racks = list(query.limit(n=10).evaluate(backend=backend_of(circuit)))
    assert len(racks) == 10
    assert all(
        any(
            course_classes(tray) == (MainCourse, Dessert)
            and tray.courses[1].sugar > 30.0
            for tray in rack.trays
        )
        for rack in racks
    )


# %% structures without parts, and classes without relations


@pytest.mark.parametrize(
    ["plate_class", "collection_type"], [(Plate, set), (SealedPlate, frozenset)]
)
def test_an_unordered_relation_drawn_without_parts_keeps_its_collection_type(
    kitchen, plate_class, collection_type
):
    garnished = [
        plate_class(diameter=plate.diameter, garnishes=collection_type(plate.garnishes))
        for plate in kitchen.plates(count=30, seed=0)
    ]
    bare = [
        plate_class(diameter=plate.diameter, garnishes=collection_type())
        for plate in garnished
    ]
    circuit = RelationalProbabilisticCircuit().fit(instances=garnished + bare)
    query = a(plate_class)()
    plates = list(query.limit(n=40).evaluate(backend=backend_of(circuit)))
    assert any(not plate.garnishes for plate in plates)
    assert {type(plate.garnishes) for plate in plates} == {collection_type}


def test_a_part_whose_conditions_contradict_each_other_has_no_structure(menu_registry):
    starter = a(Starter)()
    starter.where(starter.calories > 180.0, starter.calories < 120.0)
    query = a(Menu)(courses=[starter, a(MainCourse)()])
    with pytest.raises(NoPossibleStructureError):
        list(
            query.limit(n=5).evaluate(
                backend=ProbabilisticBackend(model_registry=menu_registry)
            )
        )


def test_two_alternatives_of_a_class_without_relations_raise():
    circuit = RelationalProbabilisticCircuit().fit(
        instances=[Starter(calories=float(index)) for index in range(30)]
    )
    query = or_(a(Starter)(calories=1.0), a(Starter)(calories=2.0))
    with pytest.raises(SameStructureTwiceError):
        StructureGrounding(relational_circuit=circuit).ground(query=query)


# %% queries refused because what they state cannot be kept


def test_a_causal_query_that_leaves_its_structure_open_is_refused(menu_registry):
    menu = a(Menu)(price=cause)
    menu.causes_effect(menu.courses[0].calories == 500.0)
    with pytest.raises(CausalQueryLeavesStructureOpenError):
        menu_registry.structure_grounding().ground(query=menu)


# %% conditions no model expresses


def drawn_menus(menu_registry, query: Match, **backend_fields) -> list[Menu]:
    """
    :return: Twenty menus drawn for the query.
    """
    np.random.seed(0)
    backend = ProbabilisticBackend(model_registry=menu_registry, **backend_fields)
    return list(query.limit(n=20).evaluate(backend=backend))


@pytest.mark.parametrize(
    "pattern",
    [a(Menu)(), a(Menu)(courses=[a(MainCourse)(), a(Dessert)()])],
    ids=["open structure", "stated structure"],
)
def test_drawn_menus_satisfy_a_comparison_of_two_attributes(menu_registry, pattern):
    menu = pattern
    menu.where(menu.courses[0].calories > 7.0 * menu.price)
    menus = drawn_menus(menu_registry, menu)
    assert len(menus) == 20
    assert all(drawn.courses[0].calories > 7.0 * drawn.price for drawn in menus)


def test_drawn_menus_satisfy_an_implication_guarded_by_their_length(menu_registry):
    @symbolic_function
    def number_of(*, parts: list) -> int:
        return len(parts)

    menu = a(Menu)()
    menu.where(
        implies(number_of(parts=menu.courses) > 1, type_(menu.courses[1]) != Dessert)
    )
    menus = drawn_menus(menu_registry, menu)
    assert len(menus) == 20
    assert {course_classes(drawn)[1:2] for drawn in menus} == {(), (MainCourse,)}


def test_drawn_menus_satisfy_a_condition_on_every_course(menu_registry):
    menu = a(Menu)()
    course = variable_from(menu.courses)
    menu.where(for_all(course, course.calories < 36.0 * menu.price))
    menus = drawn_menus(menu_registry, menu)
    assert len(menus) == 20
    assert all(
        course.calories < 36.0 * drawn.price
        for drawn in menus
        for course in drawn.courses
    )


def test_drawn_menus_have_the_part_a_negated_condition_is_on(menu_registry):
    menu = a(Menu)()
    menu.where(type_(menu.courses[1]) != Dessert)
    menus = drawn_menus(menu_registry, menu)
    assert len(menus) == 20
    assert {course_classes(drawn)[1] for drawn in menus} == {MainCourse}


def test_a_nested_part_satisfies_its_own_comparison_of_two_attributes(
    restaurant_registry,
):
    menu = a(Menu)()
    menu.where(menu.courses[0].calories > 7.0 * menu.price)
    restaurants = drawn_menus(restaurant_registry, a(Restaurant)(menus=[menu, ...]))
    assert len(restaurants) == 20
    first_menus = [restaurant.menus[0] for restaurant in restaurants]
    assert all(drawn.courses[0].calories > 7.0 * drawn.price for drawn in first_menus)


def test_structures_are_drawn_anew_with_the_rejected_values(menu_registry):
    np.random.seed(0)
    unconstrained = list(
        a(Menu)()
        .limit(n=3000)
        .evaluate(backend=ProbabilisticBackend(model_registry=menu_registry))
    )
    satisfying = Counter(
        course_classes(menu)
        for menu in unconstrained
        if menu.courses[0].calories > 7.0 * menu.price
    )
    menu = a(Menu)()
    menu.where(menu.courses[0].calories > 7.0 * menu.price)
    menus = list(
        menu.limit(n=2000).evaluate(
            backend=ProbabilisticBackend(
                model_registry=menu_registry, maximum_number_of_proposals=10_000
            )
        )
    )
    drawn = Counter(course_classes(menu) for menu in menus)
    assert {classes: count / len(menus) for classes, count in drawn.items()} == (
        pytest.approx(
            {
                classes: count / satisfying.total()
                for classes, count in satisfying.items()
            },
            abs=0.06,
        )
    )


def test_an_unsatisfiable_comparison_ends_at_the_maximum_number_of_proposals(
    menu_registry,
):
    menu = a(Menu)()
    menu.where(menu.price > menu.price + 1.0)
    assert drawn_menus(menu_registry, menu, maximum_number_of_proposals=50) == []


# %% conditions mean what they mean for the evaluation of a query


@pytest.mark.parametrize(
    "condition",
    [
        lambda menu: type_(menu.courses[1]) != Dessert,
        lambda menu: type_(menu.courses[-2]) != Starter,
        lambda menu: not_(type_(menu.courses[1]) == Dessert),
        lambda menu: not_(HasType(variable=menu.courses[-2], types_=Starter)),
        lambda menu: not_(menu.courses[1].calories < 0.0),
        lambda menu: not_(menu.courses[1].sugar < 0.0),
        lambda menu: not_(menu.courses[-1].sugar < 0.0),
        lambda menu: or_(type_(menu.courses[1]) == Dessert, menu.price > 0.0),
        lambda menu: or_(menu.price > 0.0, type_(menu.courses[1]) == Dessert),
        lambda menu: not_(
            or_(type_(menu.courses[1]) == MainCourse, type_(menu.courses[0]) == Starter)
        ),
        lambda menu: not_(
            and_(type_(menu.courses[1]) == Dessert, type_(menu.courses[0]) == Starter)
        ),
        lambda menu: not_(
            and_(type_(menu.courses[0]) == Starter, type_(menu.courses[2]) == Dessert)
        ),
        lambda menu: not_(
            or_(menu.courses[1].calories < 0.0, type_(menu.courses[0]) == Starter)
        ),
        lambda menu: implies(
            type_(menu.courses[0]) == MainCourse, type_(menu.courses[1]) == Dessert
        ),
        lambda menu: implies(
            HasType(variable=menu.courses[1], types_=Dish),
            type_(menu.courses[1]) != Dessert,
        ),
    ],
)
def test_a_condition_admits_the_structures_a_query_selects(
    kitchen, menu_registry, condition
):
    query = a(Menu)()
    query.where(condition(query))
    structures = menu_registry.structure_grounding().ground(query=query)
    menus = kitchen.menus(count=40, seed=0)
    selecting_menu = variable(Menu, menus)
    selected = entity(selecting_menu).where(condition(selecting_menu)).evaluate()
    assert {
        tuple(structure.part_classes["courses"])
        for structure in structures.most_probable_structures()
    } == {course_classes(menu) for menu in selected}


def test_drawn_menus_satisfy_a_negated_disjunction_with_a_comparison_of_two_attributes(
    menu_registry,
):
    menu = a(Menu)()
    menu.where(
        not_(
            or_(
                menu.courses[1].calories < 7.0 * menu.price,
                type_(menu.courses[0]) == Dessert,
            )
        )
    )
    menus = drawn_menus(menu_registry, menu)
    assert len(menus) == 20
    assert all(drawn.courses[1].calories >= 7.0 * drawn.price for drawn in menus)
