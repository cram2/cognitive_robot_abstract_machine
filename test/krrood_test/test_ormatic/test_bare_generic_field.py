"""
Tests of mapping a field typed with an unparametrized generic class.
"""

from __future__ import annotations

from sqlalchemy import select, inspect

from krrood.ormatic.data_access_objects.helper import to_data_access_object
from ..dataset.classes_with_generic import (
    BareGenericFieldHolder,
    SubClassGenericThatUpdatesGenericTypeToBuiltInType,
)


def test_bare_generic_field_dao_generation():
    """
    A field typed to a bare, unparametrized generic class must still generate a
    relationship, since the generic class is itself mapped through its concrete
    parametrizations.
    """
    from ..dataset.ormatic_interface import (
        BareGenericFieldHolderDAO,
        FirstGenericDAO,
        SubClassGenericThatUpdatesGenericTypeToBuiltInTypeDAO,
    )

    mapper = inspect(BareGenericFieldHolderDAO)
    assert "item" in mapper.relationships
    assert issubclass(
        SubClassGenericThatUpdatesGenericTypeToBuiltInTypeDAO, FirstGenericDAO
    )


def test_bare_generic_field_round_trips_to_concrete_subclass(session, database):
    """
    A concrete parametrization stored through the bare generic field must round trip
    back to its own concrete type, not the abstract base.
    """
    from ..dataset.ormatic_interface import (
        BareGenericFieldHolderDAO,
        SubClassGenericThatUpdatesGenericTypeToBuiltInTypeDAO,
    )

    concrete = SubClassGenericThatUpdatesGenericTypeToBuiltInType(
        attribute_using_generic=5
    )
    holder = BareGenericFieldHolder(item=concrete)

    dao: BareGenericFieldHolderDAO = to_data_access_object(source_object=holder)
    session.add(dao)
    session.commit()
    session.expunge_all()

    queried = session.scalars(select(BareGenericFieldHolderDAO)).one()
    assert isinstance(
        queried.item, SubClassGenericThatUpdatesGenericTypeToBuiltInTypeDAO
    )

    reconstructed = queried.from_data_access_object()
    assert (
        type(reconstructed.item) is SubClassGenericThatUpdatesGenericTypeToBuiltInType
    )
    assert reconstructed.item.attribute_using_generic == 5
