"""
Classes of an ontology recognised by classification axioms, and a field whose values
are no symbols.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.entity_query_language.core.variable import Variable
from krrood.entity_query_language.factories import ConditionType
from krrood.entity_query_language.predicate import Symbol
from krrood.ontomatic.anonymous_class import AnonymousClass, ClassifiedByAxiom
from krrood.ontomatic.property_descriptor.property_descriptor import (
    HasProperty,
    PropertyDescriptor,
)
from .university_ontology_like_classes import Person, WorksFor

# %% classes with classification axioms


@dataclass(kw_only=True, eq=False)
class Employee(Person, ClassifiedByAxiom):
    """
    A person recognised by working for a group.
    """

    @classmethod
    def axiom(
        cls, *, candidate: AnonymousClass | Variable
    ) -> tuple[ConditionType, ...]:
        candidate_variable = AnonymousClass.variable_for(candidate=candidate)
        return (
            HasProperty(instance=candidate_variable, property_descriptor_type=WorksFor),
        )


@dataclass(kw_only=True, eq=False)
class Volunteer(Person):
    """
    A person no classification axiom recognises.
    """


# %% a field whose values are no symbols


@dataclass(kw_only=True, eq=False)
class Thermometer(Symbol):
    """
    A symbol whose field holds a number.
    """

    temperature: float = 0.0
    """
    The temperature it reads.
    """


@dataclass(kw_only=True)
class HasTemperature(PropertyDescriptor):
    """
    A descriptor for the number a thermometer reads.
    """
