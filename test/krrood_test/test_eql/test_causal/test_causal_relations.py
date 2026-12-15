"""
Tests of the endpoints of causal relations between the variables of a class.
"""

import pytest

from krrood.parametrization.causal_relation import (
    AttributeEndpoint,
    CausalRelation,
    FieldChainEndpoint,
    OutcomeEndpoint,
    PropertyEndpoint,
)
from krrood.probabilistic_models.causal_structure.graph import EdgeMark
from krrood.class_diagrams.class_diagram import ClassDiagram
from krrood.class_diagrams.exceptions import FieldIsUnMappedInClassDiagram
from krrood.entity_query_language.factories import variable

from ...dataset.computed_causes import (
    Carton,
    CartonLift,
    CartonWithWall,
    CartonLiftOutcome,
    CartonLiftWithKnownCauses,
)
from ...dataset.example_classes import KRROODPosition, SceneObject, SceneRoom

# %% a diagram of a class with an attribute behind another class


@pytest.fixture
def class_diagram() -> ClassDiagram:
    """
    A class diagram of a room whose position has coordinates.
    """
    return ClassDiagram(classes=[SceneRoom, SceneObject, KRROODPosition])


# %% attributes reached through fields


def test_an_attribute_is_named_as_its_symbolic_attribute(class_diagram):
    """
    An attribute endpoint is named as the query attribute it stands for.
    """
    attribute = variable(SceneRoom, []).position.x

    assert (
        AttributeEndpoint.along(
            class_diagram=class_diagram, access_path=attribute._access_path_
        ).name
        == attribute._name_
    )


def test_the_fields_to_an_attribute_start_at_the_class(class_diagram):
    """
    The fields of an attribute endpoint lead from the class to the attribute.
    """
    attribute = variable(SceneRoom, []).position.x

    assert AttributeEndpoint.along(
        class_diagram=class_diagram, access_path=attribute._access_path_
    ).fields == (
        class_diagram.get_wrapped_class(clazz=SceneRoom).get_field(name="position"),
        class_diagram.get_wrapped_class(clazz=KRROODPosition).get_field(name="x"),
    )


def test_a_field_the_class_lacks_raises(class_diagram):
    """
    Asking a class for a field it lacks raises.
    """
    with pytest.raises(FieldIsUnMappedInClassDiagram):
        class_diagram.get_wrapped_class(clazz=SceneRoom).get_field(name="height")


# %% values a class computes, and outcomes of running it


@pytest.fixture
def lift_diagram() -> ClassDiagram:
    """
    A class diagram of a carton lift and the carton it lifts.
    """
    return ClassDiagram(classes=[CartonLift, Carton])


@pytest.fixture
def mass_of_the_lifted_carton(lift_diagram) -> PropertyEndpoint:
    """
    The mass of the carton a lift lifts, which the carton computes.
    """
    return PropertyEndpoint(
        fields=(
            lift_diagram.get_wrapped_class(clazz=CartonLift).get_field(name="carton"),
        ),
        computed=Carton.mass,
    )


def test_a_computed_value_is_named_by_the_fields_to_it_and_its_property(
    mass_of_the_lifted_carton,
):
    assert mass_of_the_lifted_carton.name == "CartonLift.carton.mass"


def test_a_computed_value_is_read_from_the_object_the_fields_reach(
    mass_of_the_lifted_carton,
):
    lift = CartonLift(carton=Carton(volume=0.001, density=1000.0), speed=0.1)

    assert mass_of_the_lifted_carton.read_value(instance=lift) == lift.carton.mass


def test_a_computed_value_is_read_from_the_property_of_the_reached_objects_class(
    mass_of_the_lifted_carton,
):
    """
    A subclass of the declared class that computes the value its own way is read with
    its own property.
    """
    lift = CartonLift(
        carton=CartonWithWall(volume=0.001, density=1000.0, wall_mass=0.03), speed=0.1
    )

    assert mass_of_the_lifted_carton.read_value(instance=lift) == lift.carton.mass


def test_a_value_the_class_itself_computes_is_named_by_the_class(lift_diagram):
    assert PropertyEndpoint(computed=Carton.mass).name == "Carton.mass"


def test_an_outcome_is_named_by_its_member(lift_diagram):
    assert (
        OutcomeEndpoint(outcome=CartonLiftOutcome.CARTON_STAYED_HELD).name
        == CartonLiftOutcome.CARTON_STAYED_HELD.value
    )


def test_a_computed_cause_of_an_outcome_is_an_edge_between_their_nodes(
    lift_diagram, mass_of_the_lifted_carton
):
    lift = lift_diagram.get_wrapped_class(clazz=CartonLift)
    outcome = OutcomeEndpoint(outcome=CartonLiftOutcome.CARTON_STAYED_HELD)
    relation = CausalRelation(
        source=lift,
        target=lift,
        first=mass_of_the_lifted_carton,
        second=outcome,
        mark_at_first=EdgeMark.TAIL,
        mark_at_second=EdgeMark.ARROW,
    )

    assert str(relation) == f"causal(CartonLift.carton.mass, {outcome.name})"


def test_a_directed_relation_points_from_its_cause_to_its_effect(
    lift_diagram, mass_of_the_lifted_carton
):
    lift = lift_diagram.get_wrapped_class(clazz=CartonLift)
    outcome = OutcomeEndpoint(outcome=CartonLiftOutcome.CARTON_STAYED_HELD)

    relation = CausalRelation.directed(
        owner=lift, cause=mass_of_the_lifted_carton, effect=outcome
    )

    assert (
        relation.source,
        relation.target,
        relation.first,
        relation.second,
        relation.mark_at_first,
        relation.mark_at_second,
    ) == (
        lift,
        lift,
        mass_of_the_lifted_carton,
        outcome,
        EdgeMark.TAIL,
        EdgeMark.ARROW,
    )


# %% the object a variable belongs to


def test_a_computed_value_belongs_to_the_object_whose_property_computes_it(
    mass_of_the_lifted_carton,
):
    lift = CartonLift(carton=Carton(volume=0.001, density=1000.0), speed=0.1)

    assert (
        mass_of_the_lifted_carton.variable_name,
        mass_of_the_lifted_carton.read_bearer(instance=lift),
    ) == ("mass", lift.carton)


def test_an_attribute_belongs_to_the_object_holding_it(lift_diagram):
    lift = CartonLift(carton=Carton(volume=0.001, density=1000.0), speed=0.1)
    density = AttributeEndpoint(
        fields=(
            lift_diagram.get_wrapped_class(clazz=CartonLift).get_field(name="carton"),
            lift_diagram.get_wrapped_class(clazz=Carton).get_field(name="density"),
        )
    )

    assert (density.variable_name, density.read_bearer(instance=lift)) == (
        "density",
        lift.carton,
    )


# %% relations written as entity query attributes


def test_a_symbolic_property_is_the_value_it_computes(
    lift_diagram, mass_of_the_lifted_carton
):
    endpoint = FieldChainEndpoint.from_access_path(
        class_diagram=lift_diagram,
        access_path=variable(CartonLift, []).carton.mass._access_path_,
    )

    assert endpoint == mass_of_the_lifted_carton


def test_a_symbolic_field_is_the_attribute_it_reaches(lift_diagram):
    endpoint = FieldChainEndpoint.from_access_path(
        class_diagram=lift_diagram,
        access_path=variable(CartonLift, []).carton.density._access_path_,
    )

    assert endpoint == AttributeEndpoint(
        fields=(
            lift_diagram.get_wrapped_class(clazz=CartonLift).get_field(name="carton"),
            lift_diagram.get_wrapped_class(clazz=Carton).get_field(name="density"),
        )
    )


def test_a_relation_between_symbolic_attributes_and_an_outcome(
    lift_diagram, mass_of_the_lifted_carton
):
    lift = variable(CartonLift, [])

    relation = CausalRelation.between(
        class_diagram=lift_diagram,
        cause=lift.carton.mass,
        effect=CartonLiftOutcome.CARTON_STAYED_HELD,
    )

    assert (relation.source, relation.first, relation.second) == (
        lift_diagram.get_wrapped_class(clazz=CartonLift),
        mass_of_the_lifted_carton,
        OutcomeEndpoint(outcome=CartonLiftOutcome.CARTON_STAYED_HELD),
    )


def test_a_class_property_can_declare_its_classs_causes_with_an_entity_query():
    """
    Querying the class reads its class attributes, so this recursed while they were read
    by evaluating them.
    """
    [relation] = CartonLiftWithKnownCauses.causal_relations

    assert relation.first.name == "CartonLiftWithKnownCauses.carton.mass"
