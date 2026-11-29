"""
The classes whose classification axioms require a property become domains of the
property's descriptor.
"""

from __future__ import annotations

import pytest

from krrood.ontomatic.exceptions import RangeIsNotASymbol
from krrood.ontomatic.property_descriptor.property_descriptor import (
    HasProperty,
    PropertyDescriptor,
)
from ..dataset.role_and_ontology import classes_classified_by_axioms
from ..dataset.role_and_ontology.classes_classified_by_axioms import (
    Employee,
    HasTemperature,
    Thermometer,
    Volunteer,
)
from ..dataset.role_and_ontology.university_ontology_like_classes import WorksFor

# %% the properties an axiom requires


def test_the_properties_an_axiom_requires_are_found():
    """
    The descriptor types of the properties a classification axiom requires are read out
    of it.
    """
    assert HasProperty.descriptor_types_in_axiom_of(cls=Employee) == (WorksFor,)


# %% registering the domains


def test_a_class_classified_by_an_axiom_becomes_a_domain_of_the_required_property():
    """
    A class whose axiom requires a property is registered as a domain of that property's
    descriptor; a class without an axiom is not.
    """
    PropertyDescriptor.update_domains_that_are_axiomatized_on_properties(
        module=classes_classified_by_axioms
    )
    domains = PropertyDescriptor.all_domains[WorksFor]
    assert (Employee in domains, Volunteer in domains) == (True, False)


# %% ranges


def test_a_descriptor_of_a_field_holding_no_symbols_is_refused():
    """
    A descriptor cannot manage a field whose values are not symbols.
    """
    with pytest.raises(RangeIsNotASymbol):
        HasTemperature(domain=Thermometer, field_name="temperature")
