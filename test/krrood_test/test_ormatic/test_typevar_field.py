"""
Tests of mapping a field typed with a type variable.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select, inspect

from krrood.ormatic.data_access_objects.helper import to_data_access_object
from ..dataset.example_classes import TypeVarFieldHolder, KRROODPosition


def test_typevar_field_dao_generation():
    """
    TypeVar-typed fields should generate FK columns and relationships.
    """
    from ..dataset.ormatic_interface import TypeVarFieldHolderDAO

    mapper = inspect(TypeVarFieldHolderDAO)
    assert hasattr(TypeVarFieldHolderDAO, "_typed_field_id"), (
        "TypeVarFieldHolderDAO should have a typed_field_id column"
    )
    assert "typed_field" in mapper.relationships, (
        "TypeVarFieldHolderDAO should have a typed_field relationship"
    )


def test_typevar_field_to_data_access_object(session, database):
    """
    to_data_access_object should persist TypeVar-typed fields correctly.
    """
    from ..dataset.ormatic_interface import TypeVarFieldHolderDAO

    pos = KRROODPosition(x=1.0, y=2.0, z=3.0)
    holder = TypeVarFieldHolder(typed_field=pos, name="test")

    holder_dao: TypeVarFieldHolderDAO = to_data_access_object(source_object=holder)
    assert holder_dao.typed_field.x == 1.0
    assert holder_dao.typed_field.y == 2.0
    assert holder_dao.typed_field.z == 3.0
    assert holder_dao.name == "test"

    session.add(holder_dao)
    session.commit()

    queried = session.scalars(select(TypeVarFieldHolderDAO)).one()
    assert queried.typed_field.x == 1.0
    assert queried.name == "test"


def test_typevar_field_from_data_access_object(session, database):
    """
    from_data_access_object should reconstruct TypeVar-typed fields correctly.
    """
    from ..dataset.ormatic_interface import TypeVarFieldHolderDAO

    pos = KRROODPosition(x=4.0, y=5.0, z=6.0)
    holder = TypeVarFieldHolder(typed_field=pos, name="roundtrip")

    holder_dao = to_data_access_object(source_object=holder)
    session.add(holder_dao)
    session.commit()

    queried = session.scalars(select(TypeVarFieldHolderDAO)).one()
    reconstructed = queried.from_data_access_object()
    assert reconstructed.typed_field == pos
    assert reconstructed.name == "roundtrip"
