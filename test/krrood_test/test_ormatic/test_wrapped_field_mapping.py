"""
Persistence of a field of a class through
:class:`~krrood.ormatic.data_access_objects.alternative_mappings.WrappedFieldMapping`.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select

from krrood.class_diagrams.class_diagram import WrappedClass
from krrood.ormatic.data_access_objects.helper import to_data_access_object

from ..dataset.wrapped_fields import FieldOwner, FieldReference, InheritedFieldOwner

# %% round trip


@pytest.mark.parametrize("owner_class", [FieldOwner, InheritedFieldOwner])
def test_a_stored_field_loads_back_as_that_field_of_its_class(
    owner_class: type, session, database
):
    from ..dataset.ormatic_interface import FieldReferenceDAO

    original = WrappedClass(clazz=owner_class).get_field(name="contents")
    session.add(
        to_data_access_object(source_object=FieldReference(referenced_field=original))
    )
    session.commit()
    session.expunge_all()

    reloaded = (
        session.scalars(select(FieldReferenceDAO)).one().from_data_access_object()
    )

    assert reloaded.referenced_field == original
