"""
ORMatic-specific check that a many-to-many relationship declared as ``tuple[X, ...]``
(rather than ``list[X]`` or ``Set[X]``) can be mapped and round-tripped.

SQLAlchemy requires a collection class it can instrument in place (an appender method),
which a ``tuple`` cannot provide, so the generated relationship must use an
instrumentable collection at the ORM layer while still handing the domain object back
its declared ``tuple``.
"""

from __future__ import annotations

import importlib.util
import sys

import pytest
from sqlalchemy import select
from sqlalchemy.orm import configure_mappers, sessionmaker

from krrood.class_diagrams.class_diagram import ClassDiagram
from krrood.ormatic.data_access_objects.helper import to_data_access_object
from krrood.ormatic.helper import get_classes_of_ormatic_interface
from krrood.ormatic.ormatic import ORMatic
from krrood.ormatic.utils import create_engine
from ..dataset.tuple_collection_classes import (
    TupleCollectionMember,
    TupleCollectionOwner,
)


@pytest.fixture(scope="module")
def module(tmp_path_factory):
    """
    Generate and import an ORMatic SQLAlchemy interface for the tuple-collection
    classes, once, so the two tests below don't redeclare the same classes into the
    shared registry twice.
    """
    class_diagram = ClassDiagram(classes=[TupleCollectionOwner, TupleCollectionMember])
    instance = ORMatic(class_dependency_graph=class_diagram)
    instance.make_all_tables()

    interface_file = (
        tmp_path_factory.mktemp("tuple_collection") / "tuple_collection_interface.py"
    )
    with open(interface_file, "w") as f:
        instance.to_sqlalchemy_file(file=f)

    spec = importlib.util.spec_from_file_location(
        "tuple_collection_interface", interface_file
    )
    generated_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = generated_module
    spec.loader.exec_module(generated_module)
    return generated_module


def test_ormatic_configures_a_tuple_valued_many_to_many_relationship(module):
    """
    Configuring the mappers of a ``tuple[X, ...]``-valued relationship must not raise,
    since SQLAlchemy cannot instrument ``tuple`` itself as a collection class.
    """
    get_classes_of_ormatic_interface(module)

    configure_mappers()


def test_ormatic_round_trips_a_tuple_valued_many_to_many_relationship(module):
    get_classes_of_ormatic_interface(module)
    configure_mappers()

    engine = create_engine("sqlite:///:memory:")
    module.Base.metadata.create_all(engine)
    session = sessionmaker(engine)()

    original = TupleCollectionOwner(
        members=(
            TupleCollectionMember(label="a"),
            TupleCollectionMember(label="b"),
        )
    )

    dao = to_data_access_object(source_object=original)
    session.add(dao)
    session.commit()

    reconstructed = session.scalars(select(type(dao))).one().from_data_access_object()

    assert isinstance(reconstructed.members, tuple)
    assert reconstructed == original
