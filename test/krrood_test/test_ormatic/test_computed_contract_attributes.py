"""
Loading a dataclass that computes, as a property, an attribute its base class only
annotates.
"""

from __future__ import annotations

from sqlalchemy import select

from krrood.ormatic.collection_shape import CollectionShape
from krrood.ormatic.data_access_objects.helper import to_data_access_object

from ..dataset.computed_contract_attributes import MembersComputedFromStoredSets

# %% restored attributes


def test_only_fields_have_their_containers_restored():
    restored = CollectionShape.fields_with_containers_to_restore(
        clazz=MembersComputedFromStoredSets
    )
    assert {collection_field.attribute_name for collection_field in restored} == {
        "joined_members",
        "departed_members",
    }


# %% round trip


def test_a_computed_attribute_is_computed_from_the_loaded_field(session, database):
    from ..dataset.ormatic_interface import MembersComputedFromStoredSetsDAO

    original = MembersComputedFromStoredSets(
        joined_members={1, 2, 3, 4}, departed_members={2}
    )
    session.add(to_data_access_object(source_object=original))
    session.commit()
    session.expunge_all()

    loaded = (
        session.scalars(select(MembersComputedFromStoredSetsDAO))
        .one()
        .from_data_access_object()
    )

    assert loaded.members == original.members
