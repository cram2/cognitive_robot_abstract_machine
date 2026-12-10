"""
Domains and ranges a property inherits from the properties it specialises.
"""

from __future__ import annotations

import rdflib

from krrood.ontomatic.ontology_to_python.ontology_info import (
    OntologyInfo,
    PropertyInfo,
)
from krrood.ontomatic.ontology_to_python.property_inference import (
    PropertyDomainAndRangeInference,
)
from krrood.ontomatic.ontology_to_python.property_type import PropertyType

# %% inheriting from a superproperty


def ontology_with(*properties: PropertyInfo) -> OntologyInfo:
    """
    :return: An ontology with the properties.
    """
    return OntologyInfo(
        graph=rdflib.Graph(),
        original_properties={
            property_information.name: property_information
            for property_information in properties
        },
    )


def test_a_subproperty_without_a_domain_takes_the_domain_of_its_superproperty():
    """
    A subproperty declaring no domain or range gets those of its superproperty.
    """
    ontology = ontology_with(
        PropertyInfo(
            name="hasTopping",
            uri="http://example.org/pizza#hasTopping",
            type=PropertyType.OBJECT_PROPERTY,
            domains=["Pizza"],
            ranges=["Topping"],
        ),
        PropertyInfo(
            name="hasCheese",
            uri="http://example.org/pizza#hasCheese",
            type=PropertyType.OBJECT_PROPERTY,
            superproperties=["hasTopping"],
        ),
    )
    has_cheese = ontology.properties["hasCheese"]
    PropertyDomainAndRangeInference(
        property_information=has_cheese, ontology=ontology
    ).complete()
    assert (has_cheese.domains, has_cheese.ranges) == (["Pizza"], ["Topping"])


def object_property(name: str, **declared: list[str]) -> PropertyInfo:
    """
    :return: An object property of the example ontology, with the declared relations.
    """
    return PropertyInfo(
        name=name,
        uri=f"http://example.org/pizza#{name}",
        type=PropertyType.OBJECT_PROPERTY,
        **declared,
    )


def completed(ontology: OntologyInfo, name: str) -> PropertyInfo:
    """
    :return: The property of the name, with its domains and ranges completed.
    """
    property_information = ontology.properties[name]
    PropertyDomainAndRangeInference(
        property_information=property_information, ontology=ontology
    ).complete()
    return property_information


def test_the_most_specific_superproperty_declares_the_first_domain():
    """
    Of several levels of superproperties, the domains of the most specific come first.
    """
    ontology = ontology_with(
        object_property("hasIngredient", domains=["Food"]),
        object_property(
            "hasTopping", domains=["Pizza"], superproperties=["hasIngredient"]
        ),
        object_property("hasCheese", superproperties=["hasTopping"]),
    )
    assert completed(ontology, "hasCheese").domains == ["Pizza", "Food"]


def test_a_superproperty_cycle_is_followed_once():
    """
    Superproperties that are superproperties of each other are each listed once.
    """
    ontology = ontology_with(
        object_property("hasPart", superproperties=["containsPart"]),
        object_property("containsPart", superproperties=["hasPart"]),
        object_property("hasWheel", superproperties=["hasPart"]),
    )
    superproperties = ontology.properties["hasWheel"].superproperties_from_most_general
    assert sorted(superproperties) == ["containsPart", "hasPart"]


# %% inheriting from an equivalent or an inverse property


def test_a_property_takes_the_domain_of_its_equivalent_property():
    """
    A property declaring no domain gets the domain of its one equivalent property.
    """
    ontology = ontology_with(
        object_property("hasComponent", domains=["Device"]),
        object_property("hasPart", equivalent_properties=["hasComponent"]),
    )
    assert completed(ontology, "hasPart").domains == ["Device"]


def test_a_property_takes_its_domain_and_range_from_its_inverse():
    """
    A property declaring no domain or range gets the range and domain of its inverse.
    """
    ontology = ontology_with(
        object_property("parentOf", domains=["Parent"], ranges=["Child"]),
        object_property("hasParent", inverses=["parentOf"]),
    )
    has_parent = completed(ontology, "hasParent")
    assert (has_parent.domains, has_parent.ranges) == (["Child"], ["Parent"])


# %% falling back to the base class


def test_a_property_related_to_nothing_takes_the_base_class():
    """
    A property related to no class or property gets the base class of the ontology as
    its domain and range.
    """
    ontology = ontology_with(object_property("relatesTo"))
    relates_to = completed(ontology, "relatesTo")
    base_class_name = ontology.base_class_name
    assert (relates_to.domains, relates_to.ranges) == (
        [base_class_name],
        [base_class_name],
    )


def test_a_superproperty_the_ontology_does_not_declare_is_ignored():
    """
    A superproperty that is not declared in the ontology, such as
    ``owl:topObjectProperty``, relates the property to nothing.
    """
    ontology = ontology_with(
        object_property("hasPart", superproperties=["topObjectProperty"])
    )
    has_part = completed(ontology, "hasPart")
    base_class_name = ontology.base_class_name
    assert (has_part.domains, has_part.ranges) == ([base_class_name], [base_class_name])
