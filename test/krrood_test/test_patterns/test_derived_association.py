"""
A derived association adds data derived from one object to it, reads what it does not
declare from the object, and a class of objects has at most one class of each family.
"""

from __future__ import annotations

import pytest

from krrood.patterns.exceptions import (
    AssociationFieldNotDeclaredError,
    SeveralClassesForOneDomainClass,
)

from ..dataset.derived_summaries import (
    Animal,
    AnimalSummary,
    Dog,
    DogSummary,
    Plant,
    Puppy,
    Summary,
)

# %% finding the class of a domain class


def test_a_class_bound_to_the_domain_class_is_found():
    assert Summary.class_for(domain_class=Animal) is AnimalSummary


def test_the_class_bound_to_the_nearest_ancestor_is_found():
    assert Summary.class_for(domain_class=Puppy) is DogSummary


def test_a_class_with_no_bound_ancestor_has_none():
    assert Summary.class_for(domain_class=str) is None


def test_two_classes_bound_to_one_domain_class_are_refused():
    with pytest.raises(SeveralClassesForOneDomainClass):
        Summary.class_for(domain_class=Plant)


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
