from types import FunctionType

from krrood.ormatic.data_access_objects.alternative_mappings import (
    AlternativeMapping,
    FunctionMapping,
)

from ..dataset.derived_summaries import Animal, AnimalSummary, Summary

# %% the domain class a class of a family binds


def test_a_derived_association_is_bound_to_the_class_it_binds():
    assert AnimalSummary.bound_domain_class() is Animal


def test_an_alternative_mapping_is_bound_to_the_class_it_binds():
    assert FunctionMapping.bound_domain_class() is FunctionType


def test_a_class_that_binds_no_domain_class_is_bound_to_none():
    assert Summary.bound_domain_class() is None
    assert AlternativeMapping.bound_domain_class() is None
