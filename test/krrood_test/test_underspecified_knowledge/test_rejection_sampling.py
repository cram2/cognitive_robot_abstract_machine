"""
Drawing instances that satisfy conditions the probabilistic model cannot express.
"""

from __future__ import annotations

import numpy as np
import pytest

from krrood.entity_query_language.factories import a, and_, for_all, or_, variable_from
from krrood.entity_query_language.query.match import Match
from krrood.parametrization.exceptions import (
    WhereExpressionHasNoRandomEventRepresentation,
)
from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from krrood.parametrization.random_events_translator import (
    AttributeConditionTranslator,
)

from ..dataset.derived_attributes import Rectangle
from ..dataset.example_classes import (
    KRROODOrientation,
    KRROODPose,
    KRROODPosition,
    KRROODPositions,
)

# %% helpers


def sampled_instances(
    query: Match, *, number_of_instances: int = 20, **backend_fields: int
) -> list:
    """
    :param query: The pattern of the instances.
    :param number_of_instances: How many instances to ask for.
    :param backend_fields: Fields of the backend other than its defaults.
    :return: The instances drawn for the query from independent standard normal
        distributions.
    """
    np.random.seed(0)
    backend = ProbabilisticBackend(**backend_fields)
    return list(query.limit(n=number_of_instances).evaluate(backend=backend))


# %% conditions no model expresses


def test_sampled_instances_satisfy_a_comparison_of_two_attributes():
    query = a(KRROODPosition)()
    query.where(query.x > query.y)
    positions = sampled_instances(query)
    assert len(positions) == 20
    assert all(position.x > position.y for position in positions)


def test_sampled_instances_satisfy_a_condition_on_a_derived_attribute():
    query = a(Rectangle)(layer=0)
    query.where(query.width > 0.0, query.height > 0.0, query.area > 1.0)
    rectangles = sampled_instances(query)
    assert len(rectangles) == 20
    assert all(
        rectangle.area > 1.0 and rectangle.width > 0.0 for rectangle in rectangles
    )


def test_sampled_instances_satisfy_a_quantified_condition():
    query = a(KRROODPositions)(
        positions=[a(KRROODPosition)(), a(KRROODPosition)()], some_strings=[]
    )
    position = variable_from(query.positions)
    query.where(for_all(position, position.x > position.y))
    instances = sampled_instances(query)
    assert len(instances) == 20
    assert all(
        position.x > position.y
        for instance in instances
        for position in instance.positions
    )


def test_an_object_chosen_for_a_nested_pattern_satisfies_its_condition():
    satisfying = KRROODPosition(x=1.0, y=0.0, z=0.0)
    position = a(KRROODPosition)().from_(
        domain=[satisfying, KRROODPosition(x=0.0, y=1.0, z=0.0)]
    )
    position.where(position.x > position.y)
    orientation = a(KRROODOrientation)(x=0.0, y=0.0, z=0.0, w=1.0)
    poses = sampled_instances(a(KRROODPose)(position=position, orientation=orientation))
    assert [pose.position for pose in poses] == [satisfying] * 20


def test_an_alternative_no_model_expresses_excludes_no_satisfying_instance():
    query = a(KRROODPosition)()
    query.where(or_(query.x > query.y, query.z > 0.0))
    positions = sampled_instances(query, number_of_instances=100)
    assert len(positions) == 100
    assert all(position.x > position.y or position.z > 0.0 for position in positions)
    assert any(position.x <= position.y for position in positions)
    assert any(position.z <= 0.0 for position in positions)


# %% the distribution and the number of the instances


def test_accepted_instances_have_the_conditional_distribution():
    query = a(KRROODPosition)()
    query.where(query.x > query.y)
    positions = sampled_instances(
        query, number_of_instances=2000, maximum_number_of_proposals=10_000
    )
    assert len(positions) == 2000
    assert np.mean([position.x > 0.0 for position in positions]) == pytest.approx(
        0.75, abs=0.04
    )


def test_an_unsatisfiable_condition_ends_at_the_maximum_number_of_proposals():
    query = a(KRROODPosition)()
    query.where(query.x > query.x + 1.0)
    assert sampled_instances(query, maximum_number_of_proposals=50) == []


def test_rejected_instances_are_not_replaced_without_proposals():
    query = a(KRROODPosition)()
    query.where(query.x > query.y)
    assert 0 < len(sampled_instances(query, maximum_number_of_proposals=0)) < 20


# %% samples that are not checked


def test_sampling_bindings_alone_refuses_a_condition_no_model_expresses():
    query = a(KRROODPosition)()
    query.where(query.x > query.y)
    with pytest.raises(WhereExpressionHasNoRandomEventRepresentation):
        next(ProbabilisticBackend().sample_bindings(expression=query))


def test_only_the_conditions_an_event_represents_are_translated():
    query = a(KRROODPosition)()
    expressible = query.x > 0.0
    conditions = and_(
        expressible, query.x > query.y, or_(query.y > query.z, query.z > 0.0)
    )
    translator = AttributeConditionTranslator(conditions_root=conditions)
    assert (
        translator.without_inexpressible_conditions().translate()
        == AttributeConditionTranslator(conditions_root=expressible).translate()
    )
