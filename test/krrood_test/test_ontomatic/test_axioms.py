"""
The conditions an axiom generates hold exactly for the individuals the OWL restriction
describes, in their Python form and in their entity-query-language form alike.

Each condition is evaluated on an individual the way a generated class evaluates it.
"""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
import rdflib
from rdflib import Literal, URIRef
from typing_extensions import Any, Callable

from krrood.entity_query_language.factories import (
    an,
    and_,
    contains,
    entity,
    exists,
    for_all,
    in_,
    not_,
    variable_from,
)
from krrood.entity_query_language.predicate import length
from krrood.entity_query_language.role_predicates import IsSubClassOrRole
from krrood.ontomatic.anonymous_class import AnonymousClass, NumberOfValuesOfClass
from krrood.ontomatic.ontology_to_python.axioms import (
    AllValuesFromAxiomInfo,
    AxiomInfo,
    CardinalityAxiomInfo,
    ComplementAxiomInfo,
    HasValueAxiomInfo,
    MaxCardinalityAxiomInfo,
    MaxQualifiedCardinalityAxiomInfo,
    MinCardinalityAxiomInfo,
    MinQualifiedCardinalityAxiomInfo,
    OneOfAxiomInfo,
    PropertyAxiomInfo,
    QualifiedCardinalityAxiomInfo,
    SomeValuesFromAxiomInfo,
    SubClassAxiomInfo,
)
from krrood.ontomatic.ontology_to_python.extraction import RDFPropertyExtractor
from krrood.ontomatic.ontology_to_python.ontology_info import OntologyInfo
from krrood.ontomatic.property_descriptor.property_descriptor import (
    HasProperty,
    PropertyDescriptor,
)

# %% the classes and properties the conditions name


class Pizza:
    """
    The class the axioms classify.
    """


class Topping:
    """
    The range of the topping property.
    """


class CheeseTopping(Topping):
    """
    A topping a restriction can require.
    """


class MeatTopping(Topping):
    """
    A topping the restriction does not require.
    """


class HasTopping(PropertyDescriptor):
    """
    A property with several values.
    """


class HasBase(PropertyDescriptor):
    """
    A functional property.
    """


class HasCalories(PropertyDescriptor):
    """
    A data property.
    """


class HasURL(PropertyDescriptor):
    """
    A property whose name holds an acronym.
    """


PIZZA = rdflib.Namespace("http://example.org/pizza#")
"""
The namespace of the ontology the axioms are stated in.
"""


@pytest.fixture(scope="module")
def ontology() -> OntologyInfo:
    """
    The properties of ``dataset/ontologies/axioms.ttl``, as the extraction reads them.
    """
    graph = rdflib.Graph()
    graph.parse(Path(__file__).parent.parent / "dataset" / "ontologies" / "axioms.ttl")
    extractor = RDFPropertyExtractor(graph=graph)
    properties = [
        extractor.extract(property_uri=PIZZA[name])
        for name in ("hasTopping", "hasBase", "hasCalories", "hasURL")
    ]
    return OntologyInfo(
        graph=graph,
        original_properties={
            property_information.name: property_information
            for property_information in properties
        },
    )


def individual(*types: type, **values: Any) -> AnonymousClass:
    """
    :return: An individual of the classes, with the property values as attributes.
    """
    created = AnonymousClass(uri=PIZZA[uuid.uuid4().hex])
    for value_type in types:
        created.add_type(cls=value_type)
    for name, value in values.items():
        setattr(created, name, value)
    return created


def names_a_condition_uses() -> dict[str, Any]:
    """
    :return: The names a generated module binds for its conditions.
    """
    return {
        "and_": and_,
        "contains": contains,
        "exists": exists,
        "for_all": for_all,
        "in_": in_,
        "not_": not_,
        "variable_from": variable_from,
        "length": length,
        "URIRef": URIRef,
        "HasProperty": HasProperty,
        "IsSubClassOrRole": IsSubClassOrRole,
        "NumberOfValuesOfClass": NumberOfValuesOfClass,
        **{
            cls.__name__: cls
            for cls in (
                Pizza,
                Topping,
                CheeseTopping,
                MeatTopping,
                HasTopping,
                HasBase,
                HasCalories,
                HasURL,
            )
        },
    }


def python_form_holds(axiom: AxiomInfo, candidate: AnonymousClass) -> bool:
    """
    :return: Whether every Python condition of the axiom holds for the candidate.
    """
    names = {**names_a_condition_uses(), "candidate": candidate}
    return all(eval(condition, names) for condition in axiom.conditions_python())


def entity_query_language_form_holds(
    axiom: AxiomInfo, candidate: AnonymousClass
) -> bool:
    """
    :return: Whether the candidate meets every entity-query-language condition of the
        axiom, after the setup statements have declared their variables.
    """
    candidate_variable = AnonymousClass.variable_for(candidate=candidate)
    names = {**names_a_condition_uses(), "candidate_var": candidate_variable}
    for statement in axiom.setup_statements():
        exec(statement, names)
    conditions = [eval(condition, names) for condition in axiom.conditions_eql()]
    return bool(an(entity(candidate_variable).where(*conditions)).tolist())


@pytest.fixture(
    params=[python_form_holds, entity_query_language_form_holds],
    ids=["python", "entity query language"],
)
def holds(
    request: pytest.FixtureRequest,
) -> Callable[[AxiomInfo, AnonymousClass], bool]:
    """
    Evaluates an axiom in one of its two forms.
    """
    return request.param


def on_toppings(ontology: OntologyInfo) -> dict[str, Any]:
    """
    :return: The arguments of an axiom on the topping property of pizzas.
    """
    return dict(property_name="hasTopping", for_class="Pizza", ontology=ontology)


# %% restrictions on the values of a property


def test_some_values_from_holds_when_a_value_is_of_the_class(ontology, holds):
    """
    ``someValuesFrom`` holds when one value of the property is of the class.
    """
    axiom = SomeValuesFromAxiomInfo(**on_toppings(ontology), on_class="CheeseTopping")
    candidate = individual(
        has_topping=[individual(MeatTopping), individual(CheeseTopping)]
    )
    assert holds(axiom, candidate) is True


def test_some_values_from_fails_when_no_value_is_of_the_class(ontology, holds):
    """
    ``someValuesFrom`` fails when no value of the property is of the class.
    """
    axiom = SomeValuesFromAxiomInfo(**on_toppings(ontology), on_class="CheeseTopping")
    assert holds(axiom, individual(has_topping=[individual(MeatTopping)])) is False


def test_some_values_from_a_union_holds_for_a_value_of_any_of_its_classes(
    ontology, holds
):
    """
    ``someValuesFrom`` a tuple of classes holds for a value of any one of them.
    """
    axiom = SomeValuesFromAxiomInfo(
        **on_toppings(ontology), on_class="(CheeseTopping, MeatTopping)"
    )
    assert holds(axiom, individual(has_topping=[individual(MeatTopping)])) is True


def test_a_restriction_fails_for_an_individual_without_the_property(ontology, holds):
    """
    An individual whose classes do not have the property satisfies no restriction on it.
    """
    axiom = SomeValuesFromAxiomInfo(**on_toppings(ontology), on_class="CheeseTopping")
    assert holds(axiom, individual()) is False


def test_all_values_from_holds_when_every_value_is_of_the_class(ontology, holds):
    """
    ``allValuesFrom`` holds when every value of the property is of the class.
    """
    axiom = AllValuesFromAxiomInfo(**on_toppings(ontology), on_class="Topping")
    candidate = individual(
        has_topping=[individual(MeatTopping), individual(CheeseTopping)]
    )
    assert holds(axiom, candidate) is True


def test_all_values_from_fails_when_a_value_is_not_of_the_class(ontology, holds):
    """
    ``allValuesFrom`` fails when one value of the property is not of the class.
    """
    axiom = AllValuesFromAxiomInfo(**on_toppings(ontology), on_class="CheeseTopping")
    candidate = individual(
        has_topping=[individual(MeatTopping), individual(CheeseTopping)]
    )
    assert holds(axiom, candidate) is False


def test_all_values_from_holds_without_values(ontology, holds):
    """
    ``allValuesFrom`` holds for an individual whose property has no values.
    """
    axiom = AllValuesFromAxiomInfo(**on_toppings(ontology), on_class="CheeseTopping")
    assert holds(axiom, individual(has_topping=[])) is True


def test_has_value_looks_for_the_individual_among_several_values(ontology, holds):
    """
    ``hasValue`` on a property with several values holds when the individual is one of
    them.
    """
    mozzarella = individual(CheeseTopping)
    axiom = HasValueAxiomInfo(**on_toppings(ontology), value=mozzarella.uri)
    assert holds(axiom, individual(has_topping=[mozzarella])) is True


def test_has_value_fails_when_the_individual_is_not_among_the_values(ontology, holds):
    """
    ``hasValue`` fails when the individual is none of the values.
    """
    axiom = HasValueAxiomInfo(
        **on_toppings(ontology), value=individual(CheeseTopping).uri
    )
    assert holds(axiom, individual(has_topping=[individual(CheeseTopping)])) is False


def test_has_value_looks_for_the_individual_among_the_values_of_a_functional_property(
    ontology, holds
):
    """
    ``hasValue`` on a functional property looks among its values too, which an
    individual holds as a list like those of any other object property.
    """
    thin_base = individual()
    axiom = HasValueAxiomInfo(
        property_name="hasBase",
        for_class="Pizza",
        ontology=ontology,
        value=thin_base.uri,
    )
    assert holds(axiom, individual(has_base=[thin_base])) is True


@pytest.mark.parametrize("calories", [Literal(800), Literal("800")])
def test_has_value_compares_a_literal_with_its_python_value(ontology, holds, calories):
    """
    ``hasValue`` on a data property holds when the value equals the Python value of the
    literal.
    """
    axiom = HasValueAxiomInfo(
        property_name="hasCalories",
        for_class="Pizza",
        ontology=ontology,
        value=calories,
    )
    assert holds(axiom, individual(has_calories=calories.toPython())) is True


# %% cardinalities


def test_a_maximum_cardinality_holds_up_to_the_maximum(ontology, holds):
    """
    ``maxCardinality 1`` holds for one value.
    """
    axiom = MaxCardinalityAxiomInfo(**on_toppings(ontology), quantity=1)
    assert holds(axiom, individual(has_topping=[individual(CheeseTopping)])) is True


def test_a_maximum_cardinality_fails_above_the_maximum(ontology, holds):
    """
    ``maxCardinality 1`` fails for two values.
    """
    axiom = MaxCardinalityAxiomInfo(**on_toppings(ontology), quantity=1)
    candidate = individual(
        has_topping=[individual(CheeseTopping), individual(MeatTopping)]
    )
    assert holds(axiom, candidate) is False


def test_a_minimum_cardinality_fails_below_the_minimum(ontology, holds):
    """
    ``minCardinality 2`` fails for one value.
    """
    axiom = MinCardinalityAxiomInfo(**on_toppings(ontology), quantity=2)
    assert holds(axiom, individual(has_topping=[individual(CheeseTopping)])) is False


def test_an_exact_cardinality_holds_for_exactly_that_many_values(ontology, holds):
    """
    ``cardinality 2`` holds for two values.
    """
    axiom = CardinalityAxiomInfo(**on_toppings(ontology), quantity=2)
    candidate = individual(
        has_topping=[individual(CheeseTopping), individual(MeatTopping)]
    )
    assert holds(axiom, candidate) is True


def test_a_qualified_minimum_counts_only_the_values_of_the_class(ontology, holds):
    """
    ``min 2 CheeseTopping`` fails for two values of which one is a cheese topping.
    """
    axiom = MinQualifiedCardinalityAxiomInfo(
        **on_toppings(ontology), on_class="CheeseTopping", quantity=2
    )
    candidate = individual(
        has_topping=[individual(CheeseTopping), individual(MeatTopping)]
    )
    assert holds(axiom, candidate) is False


def test_a_qualified_maximum_ignores_the_values_of_other_classes(ontology, holds):
    """
    ``max 1 CheeseTopping`` holds for one cheese topping among other toppings.
    """
    axiom = MaxQualifiedCardinalityAxiomInfo(
        **on_toppings(ontology), on_class="CheeseTopping", quantity=1
    )
    candidate = individual(
        has_topping=[
            individual(CheeseTopping),
            individual(MeatTopping),
            individual(MeatTopping),
        ]
    )
    assert holds(axiom, candidate) is True


def test_a_qualified_exact_cardinality_counts_the_values_of_a_subclass(ontology, holds):
    """
    ``exactly 2 Topping`` counts the values of a subclass of the class.
    """
    axiom = QualifiedCardinalityAxiomInfo(
        **on_toppings(ontology), on_class="Topping", quantity=2
    )
    candidate = individual(
        has_topping=[individual(CheeseTopping), individual(MeatTopping)]
    )
    assert holds(axiom, candidate) is True


# %% class expressions


def test_a_complement_holds_where_its_restriction_fails(ontology, holds):
    """
    The complement of a restriction holds for an individual the restriction does not
    describe.
    """
    axiom = ComplementAxiomInfo(
        complemented=SomeValuesFromAxiomInfo(
            **on_toppings(ontology), on_class="MeatTopping"
        )
    )
    assert holds(axiom, individual(has_topping=[individual(CheeseTopping)])) is True


def test_a_complement_of_several_conditions_fails_where_all_of_them_hold(
    ontology, holds
):
    """
    The complement of ``minCardinality 2``, two conditions together, fails for an
    individual with two values.
    """
    axiom = ComplementAxiomInfo(
        complemented=MinCardinalityAxiomInfo(**on_toppings(ontology), quantity=2)
    )
    candidate = individual(
        has_topping=[individual(CheeseTopping), individual(MeatTopping)]
    )
    assert holds(axiom, candidate) is False


def test_a_subclass_axiom_holds_for_an_individual_of_the_class(holds):
    """
    A subclass axiom holds for an individual of the class.
    """
    axiom = SubClassAxiomInfo(classifying_class="Pizza")
    assert holds(axiom, individual(Pizza)) is True


def test_one_of_holds_for_a_listed_individual(holds):
    """
    ``oneOf`` holds for an individual it lists.
    """
    margherita = individual()
    axiom = OneOfAxiomInfo(individual_iris=[str(margherita.uri)])
    assert holds(axiom, margherita) is True


def test_one_of_fails_for_an_individual_it_does_not_list(holds):
    """
    ``oneOf`` fails for an individual it does not list.
    """
    axiom = OneOfAxiomInfo(individual_iris=[str(individual().uri)])
    assert holds(axiom, individual()) is False


# %% names of the property


def test_an_axiom_names_the_descriptor_the_extraction_gives_the_property(ontology):
    """
    An axiom on a property whose name holds an acronym names the descriptor class the
    extraction read for it.
    """
    extracted = ontology.properties["hasURL"]
    axiom = PropertyAxiomInfo(
        property_name="hasURL", for_class="Pizza", ontology=ontology
    )
    assert axiom.conditions_python() == [
        f"HasProperty(instance=candidate, property_descriptor_type={extracted.descriptor_name})"
    ]


def test_an_axiom_reads_the_field_the_extraction_gives_the_property(ontology, holds):
    """
    An axiom on a property whose name holds an acronym reads the field the extraction
    named for it.
    """
    extracted = ontology.properties["hasURL"]
    axiom = MinCardinalityAxiomInfo(
        property_name="hasURL", for_class="Pizza", ontology=ontology, quantity=1
    )
    candidate = individual(**{extracted.field_name: [individual()]})
    assert holds(axiom, candidate) is True
