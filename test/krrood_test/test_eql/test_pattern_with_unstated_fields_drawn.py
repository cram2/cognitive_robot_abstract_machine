"""
Positional arguments of a pattern, and copies of patterns.
"""

from __future__ import annotations

import pytest

from krrood.entity_query_language.exceptions import (
    PatternWithConditionsCopied,
    PositionalArgumentsInMatchPattern,
)
from krrood.entity_query_language.factories import a, implies, in_
from krrood.entity_query_language.predicate import HasType
from krrood.parametrization.random_variable_generation import RandomVariableGeneration

from ..dataset.plan_steps import Heading, HeadingMapping
from ..dataset.throwing_trials import ReleasePoint, ThrowParameters


def throw_pattern():
    """
    :return: A pattern of throw parameters that states a nested pattern of the release.
    """
    return a(ThrowParameters)(release=a(ReleasePoint)())


# %% positional arguments


def test_another_positional_argument_is_no_pattern():
    with pytest.raises(PositionalArgumentsInMatchPattern):
        a(ThrowParameters)(3.0)


# %% copies of patterns


def test_a_copy_of_a_resolved_pattern_is_unresolved():
    pattern = throw_pattern()
    pattern.resolve()
    copy = pattern._pattern_copy_(replaced_values={})
    assert not copy._resolved_
    assert not copy._kwargs_["release"]._resolved_
    assert copy._kwargs_["release"] is not pattern._kwargs_["release"]


def test_a_copy_takes_the_replaced_values():
    copy = throw_pattern()._pattern_copy_(replaced_values={"speed": 2.0})
    assert copy._kwargs_["speed"] == 2.0
    assert "angle" not in copy._kwargs_


def test_copying_a_pattern_with_conditions_raises():
    pattern = throw_pattern()
    pattern.where(pattern.speed > 1.0)
    with pytest.raises(PatternWithConditionsCopied):
        pattern._pattern_copy_(replaced_values={})


def test_a_copy_does_without_the_conditions_its_pattern_satisfies():
    pattern = throw_pattern()
    pattern.where(pattern.speed > 1.0)
    copy = pattern._pattern_copy_(
        replaced_values={"speed": 2.0},
        satisfied_conditions=tuple(pattern._where_conditions_),
    )
    assert copy._kwargs_["speed"] == 2.0
    assert copy._where_conditions_ == []


# %% copies of patterns whose conditions imply a domain


def throw_at_one_of(*, speeds: list[float], **stated_values):
    """
    :return: A pattern of throw parameters whose condition implies the speeds.
    """
    pattern = a(ThrowParameters)(**stated_values)
    pattern.where(
        implies(
            HasType(variable=pattern, types_=ThrowParameters),
            in_(pattern.speed, speeds),
        )
    )
    return pattern


def test_a_copy_states_the_domain_a_condition_implies():
    copy = throw_at_one_of(speeds=[1.0, 2.0])._pattern_copy_(replaced_values={})
    assert list(copy._kwargs_["speed"]._values_domain_) == [1.0, 2.0]


def test_a_copy_keeps_a_stated_value_of_the_domain():
    pattern = throw_at_one_of(speeds=[1.0, 2.0], speed=2.0)
    copy = pattern._pattern_copy_(replaced_values={})
    assert copy._kwargs_["speed"] == 2.0
    assert copy._where_conditions_ == []


def test_a_copy_with_a_stated_value_outside_the_domain_has_no_solution():
    pattern = throw_at_one_of(speeds=[1.0, 2.0], speed=3.0)
    copy = pattern._pattern_copy_(replaced_values={})
    assert [condition._value_ for condition in copy._where_conditions_] == [False]


def test_copying_a_pattern_whose_factory_lacks_the_field_of_a_domain_raises():
    heading = RandomVariableGeneration.mapping_pattern(
        mapping=HeadingMapping, domain_class=Heading
    )
    heading.where(
        implies(
            HasType(variable=heading, types_=Heading),
            in_(heading.components, [(0.0, 1.0)]),
        )
    )
    with pytest.raises(PatternWithConditionsCopied):
        heading._pattern_copy_(replaced_values={})


def test_a_copy_keeps_the_instances_the_pattern_ranges_over():
    throws = [ThrowParameters(angle=0.1, speed=1.0, release=ReleasePoint(height=1.0))]
    copy = a(ThrowParameters).from_(domain=throws)._pattern_copy_(replaced_values={})
    assert copy._domain_ == throws
