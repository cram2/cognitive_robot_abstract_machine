"""
Derived associations of the objects a conversion reaches are stored alongside them when
the conversion is asked to, and not otherwise.
"""

from __future__ import annotations

from sqlalchemy import select

from krrood.ormatic.data_access_objects.helper import to_data_access_object

from ..dataset.derived_summaries import Animal, AnimalSummary, Summary

# %% storing alongside


def test_the_associations_of_a_reached_object_are_stored_when_asked_for(
    session, database
):
    from ..dataset.ormatic_interface import AnimalSummaryDAO

    animal = Animal(name="Rex")
    session.add(
        to_data_access_object(source_object=animal, stored_alongside=(Summary,))
    )
    session.commit()
    session.expunge_all()

    stored = session.scalars(select(AnimalSummaryDAO)).one().from_data_access_object()

    assert isinstance(stored, AnimalSummary)
    assert (
        stored.name_length == AnimalSummary.from_instance(instance=animal).name_length
    )
    assert stored.associated_object.name == animal.name


def test_no_associations_are_stored_unless_asked_for(session, database):
    from ..dataset.ormatic_interface import AnimalSummaryDAO

    session.add(to_data_access_object(source_object=Animal(name="Rex")))
    session.commit()

    assert session.scalars(select(AnimalSummaryDAO)).all() == []
