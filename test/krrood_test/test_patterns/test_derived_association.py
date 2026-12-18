"""
A derived association adds data derived from one object to it, reads what it does not
declare from the object, and a class of objects has at most one class of each family.
"""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass

import pytest

from krrood.class_diagrams.utils import T

from krrood.patterns.exceptions import (
    AssociationFieldNotDeclaredError,
    SeveralClassesForOneDomainClass,
)
from krrood.patterns.dataclass_association_with_delegation import DerivedAssociation

from ..dataset.derived_summaries import (
    Animal,
    AnimalSummary,
    Dog,
    DogSummary,
    Plant,
    PlantSummary,
    Puppy,
    Summary,
)

# %% finding the class of a domain class


def test_a_class_bound_to_the_domain_class_is_found():
    assert Summary.nearest_bound_class(domain_class=Animal) is AnimalSummary


def test_the_class_bound_to_the_nearest_ancestor_is_found():
    assert Summary.nearest_bound_class(domain_class=Puppy) is DogSummary


def test_a_class_with_no_bound_ancestor_has_none():
    assert Summary.nearest_bound_class(domain_class=str) is None


def new_family() -> type[DerivedAssociation]:
    """
    :return: A family of derived associations of its own, so that a class it refuses,
        which stays one of its subclasses, reaches no other test.
    """

    @dataclass(kw_only=True, eq=False)
    class Description(DerivedAssociation[T], ABC):
        """
        A family of descriptions, each of one class of objects.
        """

        described: T
        """
        The object the description is about.
        """

        @classmethod
        def associated_object_field_name(cls) -> str:
            return "described"

        @classmethod
        def family_root(cls) -> type[Description]:
            return Description

    return Description


def test_a_second_class_bound_to_one_domain_class_is_refused_when_defined():
    family = new_family()

    @dataclass(kw_only=True, eq=False)
    class PlantDescription(family[Plant]):
        """
        The description of a plant.
        """

    with pytest.raises(SeveralClassesForOneDomainClass):

        @dataclass(kw_only=True, eq=False)
        class OtherPlantDescription(family[Plant]):
            """
            A second description of a plant, which the family does not allow.
            """


def test_another_family_may_bind_the_same_domain_class():
    family = new_family()

    @dataclass(kw_only=True, eq=False)
    class PlantDescription(family[Plant]):
        """
        A description of a plant, beside its summary.
        """

    assert family.nearest_bound_class(domain_class=Plant) is PlantDescription
    assert Summary.nearest_bound_class(domain_class=Plant) is PlantSummary


# %% delegation


def test_an_association_reads_what_it_does_not_declare_from_its_object():
    dog = Dog(name="Rex")
    summary = DogSummary.from_instance(instance=dog)
    assert summary.associated_object is dog
    assert summary.name == dog.name


def test_an_association_refuses_to_assign_what_it_does_not_declare():
    dog = Dog(name="Rex")
    summary = AnimalSummary.from_instance(instance=dog)
    with pytest.raises(AssociationFieldNotDeclaredError):
        summary.name = "Max"
    assert dog.name == "Rex"
