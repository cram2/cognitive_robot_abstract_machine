"""
Tests of converting the example classes to data access objects and back through a
database.
"""

from __future__ import annotations

import pytest
from sqlalchemy import select, inspect, event as sa_event
from sqlalchemy.orm.exc import DetachedInstanceError

from krrood.ormatic.data_access_objects.alternative_mappings import (
    FunctionMapping,
)
from krrood.ormatic.data_access_objects.relationship_loading import selectin_loading
from krrood.ormatic.data_access_objects.from_dao import FromDataAccessObjectState
from krrood.ormatic.data_access_objects.helper import (
    to_data_access_object,
    get_data_access_object_class,
)
from krrood.ormatic.data_access_objects.to_dao import ToDataAccessObjectState
from krrood.ormatic.exceptions import NoDAOFoundError, UncallableFunction
from krrood.ormatic.utils import is_data_column
from ..dataset.alternative_mappings_construction_order import (
    Entrypoint,
    BuildFirst,
    BuildFirstAssociation,
    BuildFirstMapping,
    EntryPointMapping,
)
from ..dataset.example_classes import *
import uuid


def test_position(session, database):
    """
    A position keeps its coordinates in its data access object and in the database, and
    comes back equal.
    """
    from ..dataset.ormatic_interface import KRROODPositionDAO

    p1 = KRROODPosition(x=1, y=2, z=3)

    p1dao: KRROODPositionDAO = to_data_access_object(source_object=p1)
    assert p1.x == p1dao.x
    assert p1.y == p1dao.y
    assert p1.z == p1dao.z

    session.add(p1dao)
    session.commit()

    # krrood_test the content of the database
    queried_p1 = session.scalars(select(KRROODPositionDAO)).one()

    assert p1.x == queried_p1.x
    assert p1.y == queried_p1.y
    assert p1.z == queried_p1.z

    p1_reconstructed = queried_p1.from_data_access_object()
    assert p1 == p1_reconstructed


def test_position4d(session, database):
    """
    A subclass of a mapped class is stored with its own field, read back through the
    parent's table and comes back equal.
    """
    from ..dataset.ormatic_interface import KRROODPositionDAO

    p4d = KRROODPosition4D(x=1.0, y=2.0, z=3.0, w=4.0)

    p4d_dao = to_data_access_object(source_object=p4d)
    assert p4d.x == p4d_dao.x
    assert p4d.y == p4d_dao.y
    assert p4d.z == p4d_dao.z
    assert p4d.w == p4d_dao.w

    session.add(p4d_dao)
    session.commit()

    # krrood_test the content of the database
    # Note: Polymorphic queries don't work correctly yet, so we query directly for KRROODPosition4DDAO objects
    queried_p4d = session.scalars(select(KRROODPositionDAO)).one()

    assert p4d.x == queried_p4d.x
    assert p4d.y == queried_p4d.y
    assert p4d.z == queried_p4d.z
    assert p4d.w == queried_p4d.w

    p4d_reconstructed = queried_p4d.from_data_access_object()
    assert p4d == p4d_reconstructed


def test_orientation(session, database):
    """
    An orientation with an unset component keeps it unset through the database.
    """
    from ..dataset.ormatic_interface import KRROODOrientationDAO

    o1 = KRROODOrientation(x=1.0, y=2.0, z=3.0, w=None)

    o1dao = to_data_access_object(source_object=o1)
    assert o1.x == o1dao.x
    assert o1.y == o1dao.y
    assert o1.z == o1dao.z
    assert o1.w == o1dao.w

    session.add(o1dao)
    session.commit()

    # krrood_test the content of the database
    queried_o1 = session.scalars(select(KRROODOrientationDAO)).one()

    assert o1.x == queried_o1.x
    assert o1.y == queried_o1.y
    assert o1.z == queried_o1.z
    assert o1.w == queried_o1.w

    o1_reconstructed = queried_o1.from_data_access_object()
    assert o1 == o1_reconstructed


def test_pose(session, database):
    """
    A pose stores its position and orientation as related rows and comes back equal.
    """
    from ..dataset.ormatic_interface import (
        KRROODOrientationDAO,
        KRROODPoseDAO,
        KRROODPositionDAO,
    )

    p1 = KRROODPosition(x=1, y=2, z=3)
    o1 = KRROODOrientation(x=1.0, y=2.0, z=3.0, w=None)
    pose = KRROODPose(position=p1, orientation=o1)

    posedao = to_data_access_object(source_object=pose)
    assert isinstance(posedao.position, KRROODPositionDAO)
    assert isinstance(posedao.orientation, KRROODOrientationDAO)

    session.add(posedao)
    session.commit()

    queried = session.scalars(select(KRROODPoseDAO)).one()
    assert queried.position is not None
    assert queried.orientation is not None
    assert queried == posedao
    queried = queried.from_data_access_object()
    assert pose == queried


def test_atom(session, database):
    """
    An enum field is stored and read back as the enum member.
    """
    from ..dataset.ormatic_interface import AtomDAO

    atom = Atom(element=Element.C, type=1, charge=2.0)
    atomdao = to_data_access_object(source_object=atom)
    assert atomdao.element == Element.C

    session.add(atomdao)
    session.commit()

    queried = session.scalars(select(AtomDAO)).one()
    assert isinstance(queried.element, Element)

    atom_from_session = queried.from_data_access_object()
    assert atom == atom_from_session


def test_entity_and_derived(session, database):
    """
    A class with an alternative mapping, and a subclass of it, are stored under the
    mapping's field names and come back as the original classes.
    """
    from ..dataset.ormatic_interface import DerivedEntityDAO, EntityMappingDAO

    entity = Entity(name="TestEntity")
    derived = DerivedEntity(name="DerivedEntity")

    entity_dao = to_data_access_object(source_object=entity)
    derived_dao = to_data_access_object(source_object=derived)

    session.add(entity_dao)
    session.add(derived_dao)
    session.commit()

    # test the content of the database
    queried_entity = session.scalars(select(EntityMappingDAO)).first()
    queried_derived = session.scalars(select(DerivedEntityDAO)).first()

    assert entity.name == queried_entity.overwritten_name
    assert derived.name == queried_derived.overwritten_name
    assert derived.description == queried_derived.description

    entity_reconstructed = queried_entity.from_data_access_object()
    derived_reconstructed = queried_derived.from_data_access_object()

    assert isinstance(entity_reconstructed, Entity)
    assert isinstance(derived_reconstructed, DerivedEntity)

    assert entity.name == entity_reconstructed.name
    assert derived.name == derived_reconstructed.name
    assert derived.description == derived_reconstructed.description


def test_parent_and_child(session, database):
    """
    A mapped subclass is a row of its parent's table too, while an unmapped subclass is
    not stored.
    """
    from ..dataset.ormatic_interface import ChildMappedDAO, ParentDAO

    parent = Parent(name="TestParent")
    child_mapped = ChildMapped(name="ChildMapped", attribute1=42)
    child_not_mapped = ChildNotMapped(name="a", attribute2=2, unparseable={})

    parent_dao = to_data_access_object(source_object=parent)
    child_dao = to_data_access_object(source_object=child_mapped)

    assert parent.name == parent_dao.name
    assert child_mapped.name == child_dao.name
    assert child_mapped.attribute1 == child_dao.attribute1

    session.add(parent_dao)
    session.add(child_dao)
    session.commit()

    # krrood_test the content of the database
    queried_parent = session.scalars(select(ParentDAO)).all()
    queried_child = session.scalars(select(ChildMappedDAO)).all()

    assert child_dao in queried_parent
    assert queried_child[0] in queried_parent

    assert parent.name == queried_parent[0].name
    assert child_mapped.name == queried_child[0].name
    assert child_mapped.attribute1 == queried_child[0].attribute1

    parent_reconstructed = queried_parent[0].from_data_access_object()
    child_reconstructed = queried_child[0].from_data_access_object()

    assert parent.name == parent_reconstructed.name
    assert child_mapped.name == child_reconstructed.name
    assert child_mapped.attribute1 == child_reconstructed.attribute1


def test_node(session, database):
    """
    Storing a node stores the parent it refers to, but not the siblings that only refer
    to the same parent.
    """
    from ..dataset.ormatic_interface import TreeNodeDAO

    n1 = TreeNode()
    n2 = TreeNode(parent=n1)
    n3 = TreeNode(parent=n1)

    n2dao = to_data_access_object(source_object=n2)

    session.add(n2dao)
    session.commit()

    results = session.scalars(select(TreeNodeDAO)).all()
    assert len(results) == 2


def test_position_type_wrapper(session, database):
    """
    A field holding a class is stored as that class.
    """
    from ..dataset.ormatic_interface import KRROODPositionTypeWrapperDAO

    wrapper = KRROODPositionTypeWrapper(position_type=KRROODPosition)
    dao = to_data_access_object(source_object=wrapper)
    assert dao.position_type == wrapper.position_type
    session.add(dao)
    session.commit()

    result = session.scalars(select(KRROODPositionTypeWrapperDAO)).one()
    assert result == dao


def test_a_collection_of_classes_survives_a_round_trip(session, database):
    """
    A field holding a list of classes comes back as the same classes.
    """
    from ..dataset.ormatic_interface import KRROODPositionTypesWrapperDAO

    wrapper = KRROODPositionTypesWrapper(
        position_types=[KRROODPosition, KRROODPosition4D]
    )
    session.add(to_data_access_object(source_object=wrapper))
    session.commit()
    session.expunge_all()

    result = session.scalars(select(KRROODPositionTypesWrapperDAO)).one()

    assert result.from_data_access_object().position_types == wrapper.position_types


def test_positions(session, database):
    """
    A list of related objects is stored as rows of their own table, and a list of
    strings as a column.
    """
    from ..dataset.ormatic_interface import KRROODPositionDAO, KRROODPositionsDAO

    p1 = KRROODPosition(x=1, y=2, z=3)
    p2 = KRROODPosition(x=2, y=3, z=4)
    positions = KRROODPositions(positions=[p1, p2], some_strings=["a", "b", "c"])
    dao = to_data_access_object(source_object=positions)
    assert len(dao.positions) == 2

    session.add(dao)
    session.commit()

    positions_results = session.scalars(select(KRROODPositionDAO)).all()
    assert len(positions_results) == 2

    result = session.scalars(select(KRROODPositionsDAO)).one()
    assert result.some_strings == positions.some_strings

    assert len(result.positions) == 2


def test_positions_with_duplicated_entry_in_list(session, database):
    """
    An object listed twice is stored once, with one association row per entry.
    """
    from ..dataset.ormatic_interface import (
        KRROODPositionsDAO,
        KRROODPositionsDAO_positions_association,
    )

    p1 = KRROODPosition(x=1, y=2, z=3)
    positions = KRROODPositions(positions=[p1, p1], some_strings=["a", "b", "c"])
    dao: KRROODPositionsDAO = to_data_access_object(source_object=positions)
    assert len(dao.positions) == 2
    session.add(dao)
    session.commit()

    associations_in_db = session.execute(
        select(KRROODPositionsDAO_positions_association)
    ).all()
    assert len(associations_in_db) == 2

    queried = session.scalars(select(KRROODPositionsDAO)).one()
    assert len(queried.positions) == 2


def test_double_position_aggregator(session, database):
    """
    An object shared by two lists is stored once and referred to from both.
    """
    from ..dataset.ormatic_interface import (
        DoubleKRROODPositionAggregatorDAO,
        KRROODPositionDAO,
    )

    p1, p2, p3 = (
        KRROODPosition(x=1, y=2, z=3),
        KRROODPosition(x=2, y=3, z=4),
        KRROODPosition(x=3, y=4, z=5),
    )
    dpa = DoubleKRROODPositionAggregator(positions1=[p1, p2], positions2=[p1, p3])
    dpa_dao = to_data_access_object(source_object=dpa)
    session.add(dpa_dao)
    session.commit()

    queried_positions = session.scalars(select(KRROODPositionDAO)).all()
    assert len(queried_positions) == 3

    queried = session.scalars(select(DoubleKRROODPositionAggregatorDAO)).one()
    assert queried == dpa_dao
    assert queried.positions1[0].target in queried_positions


def test_kinematic_chain_and_torso(session, database):
    """
    An object holding a list of named objects reads back as the data access object it
    was stored as.
    """
    from ..dataset.ormatic_interface import KRROODTorsoDAO

    k1 = KRROODKinematicChain(name="a")
    k2 = KRROODKinematicChain(name="b")
    torso = KRROODTorso(name="t", kinematic_chains=[k1, k2])
    torso_dao = to_data_access_object(source_object=torso)

    session.add(torso_dao)
    session.commit()

    queried_torso = session.scalars(select(KRROODTorsoDAO)).one()
    assert queried_torso == torso_dao


def test_custom_types(session, database):
    """
    A field of a custom column type is stored and read back as its value.
    """
    from ..dataset.ormatic_interface import OriginalSimulatedObjectDAO

    ogs = OriginalSimulatedObject(concept=KRROODBowl(), placeholder=1)
    ogs_dao = to_data_access_object(source_object=ogs)
    assert ogs.concept == ogs_dao.concept

    session.add(ogs_dao)
    session.commit()

    queried = session.scalars(select(OriginalSimulatedObjectDAO)).one()
    assert ogs_dao == queried
    assert isinstance(queried.concept, KRROODBowl)


def test_inheriting_from_explicit_mapping(session, database):
    """
    A subclass of an alternatively mapped class is stored as a row of the mapping's
    table too, and comes back equal.
    """
    from ..dataset.ormatic_interface import DerivedEntityDAO, EntityMappingDAO

    entity: DerivedEntity = DerivedEntity(name="TestEntity")

    entity_dao = to_data_access_object(source_object=entity)
    assert isinstance(entity_dao, DerivedEntityDAO)
    session.add(entity_dao)
    session.commit()

    queried_entities_og = session.scalars(select(EntityMappingDAO)).all()
    queried_entity = session.scalars(select(DerivedEntityDAO)).one()
    assert queried_entity.description is not None
    assert queried_entity.overwritten_name is not None
    assert queried_entity in queried_entities_og

    reconstructed = queried_entity.from_data_access_object()
    assert reconstructed == entity


def test_entity_association(session, database):
    """
    A field holding an alternatively mapped object refers to the mapping's row, and
    comes back as the original object.
    """
    from ..dataset.ormatic_interface import EntityAssociationDAO, EntityMappingDAO

    entity = Entity(name="TestEntity")
    association = EntityAssociation(entity=entity, a=["a"])

    association_dao = to_data_access_object(source_object=association)

    assert isinstance(association_dao, EntityAssociationDAO)
    assert isinstance(association_dao.entity, EntityMappingDAO)

    session.add(association_dao)
    session.commit()

    queried_association = session.scalars(select(EntityAssociationDAO)).one()
    assert queried_association.entity.overwritten_name == entity.name
    reconstructed = queried_association.from_data_access_object()
    assert reconstructed == association


def test_assertion(session, database):
    p = NotMappedParent()
    with pytest.raises(NoDAOFoundError):
        to_data_access_object(source_object=p)


def test_KRROODPositionsSubclassWithAnotherKRROODPosition(session, database):
    position = KRROODPosition(x=1, y=2, z=3)
    obj = KRROODPositionsSubclassWithAnotherKRROODPosition(
        positions=[position], some_strings=["a", "b", "c"], positions2=position
    )
    dao: KRROODPositionsSubclassWithAnotherKRROODPositionDAO = to_data_access_object(
        source_object=obj
    )

    session.add(dao)
    session.commit()


def test_inheriting_from_inherited_class(session, database):
    """
    A class two levels below a mapped class is a row of every table above it, and its
    own table holds only the field it adds.
    """
    from ..dataset.ormatic_interface import (
        KRROODPosition4DDAO,
        KRROODPosition5DDAO,
        KRROODPositionDAO,
    )

    position_5d = KRROODPosition5D(x=1, y=2, z=3, w=4, v=5)
    position_4d = KRROODPosition4D(x=1, y=2, z=3, w=4)

    position_4d_dao = to_data_access_object(source_object=position_4d)
    position_5d_dao = to_data_access_object(source_object=position_5d)

    session.add(position_4d_dao)
    session.commit()

    session.add(position_5d_dao)
    session.commit()

    queried_position_5d = session.scalars(select(KRROODPosition5DDAO)).one()
    queried_position_4d = session.scalars(select(KRROODPosition4DDAO)).all()
    queried_position = session.scalars(select(KRROODPositionDAO)).all()
    columns = [
        column
        for column in queried_position_5d.__table__.columns
        if is_data_column(column)
    ]
    assert queried_position_5d in queried_position_4d
    assert queried_position_5d in queried_position
    assert queried_position_4d[0] in queried_position
    assert len(columns) == 1  # w column


def test_backreference_with_mapping(session, database):
    back_ref = Backreference(unmappable={1: 1})
    ref = Reference(value=0, backreference=back_ref)
    back_ref.reference = ref

    dao = to_data_access_object(source_object=ref)
    session.add(dao)
    session.commit()
    reconstructed = dao.from_data_access_object()

    assert isinstance(reconstructed, Reference)
    # Check individual properties instead of comparing entire objects
    assert reconstructed.value == ref.value
    assert reconstructed.backreference is not None
    assert reconstructed.backreference.unmappable == back_ref.unmappable

    # Check that the circular reference is correctly reconstructed
    assert reconstructed.backreference.reference is reconstructed


def test_alternative_mapping_aggregator(session, database):
    """
    An alternatively mapped object shared by two lists is stored once and comes back as
    one object.
    """
    from ..dataset.ormatic_interface import AlternativeMappingAggregatorDAO

    e1 = Entity(name="E1")
    e2 = Entity(name="E2")
    e3 = Entity(name="E3")

    ama = AlternativeMappingAggregator(entities1=[e1, e2], entities2=[e2, e3])
    dao = to_data_access_object(source_object=ama)

    assert dao.entities1[1].target is dao.entities2[0].target

    session.add(dao)
    session.commit()

    queried = session.scalars(select(AlternativeMappingAggregatorDAO)).one()
    reconstructed = queried.from_data_access_object()
    assert reconstructed.entities1[1] is reconstructed.entities2[0]


def test_container_item(session, database):
    """
    Items referring back to the container holding them come back with that container and
    all its items.
    """
    from ..dataset.ormatic_interface import (
        ContainerGenerationDAO,
        ItemWithBackreferenceDAO,
    )

    i1 = ItemWithBackreference(value=0)
    i2 = ItemWithBackreference(value=1)
    container = ContainerGeneration(items=[i1, i2])

    dao = to_data_access_object(source_object=container)
    session.add(dao)
    session.commit()

    queried_items = session.scalars(select(ItemWithBackreferenceDAO)).all()
    assert len(queried_items) == 2

    queried_container = session.scalar(select(ContainerGenerationDAO))
    assert queried_container is queried_items[0].container

    reconstructed_item = queried_items[0].from_data_access_object()
    assert len(reconstructed_item.container.items) == 2


def test_nested_mappings(session, database):
    shape_1 = Shape(
        name="rectangle",
        origin=KRROODTransformation(
            vector=KRROODVector(x=1), rotation=Rotation(angle=1)
        ),
    )
    shape_2 = Shape(
        name="circle",
        origin=KRROODTransformation(
            vector=KRROODVector(x=2), rotation=Rotation(angle=2)
        ),
    )
    shape_3 = Shape(
        name="rectangle",
        origin=KRROODTransformation(
            vector=KRROODVector(x=3), rotation=Rotation(angle=3)
        ),
    )
    shapes = Shapes(shapes=[shape_1, shape_2, shape_3])
    more_shapes = MoreShapes(shapes=[shapes, shapes])
    dao = to_data_access_object(source_object=more_shapes)
    session.add(dao)
    session.commit()


def test_vector_mapped(session, database):
    """
    A class whose mapping stores a property instead of its field comes back with the
    property's values.
    """
    from ..dataset.ormatic_interface import KRROODVectorsWithPropertyMappedDAO

    vector = KRROODVector(x=1.0)
    vector_mapped = KRROODVectorsWithProperty(_vectors=[vector])
    dao = to_data_access_object(source_object=vector_mapped)

    session.add(dao)
    session.commit()

    queried = session.scalars(select(KRROODVectorsWithPropertyMappedDAO)).one()
    reconstructed = queried.from_data_access_object()

    assert reconstructed.vectors[0].x == vector.x


def test_test_classes(session, database):
    """
    A parent and a child class with alternative mappings each come back as the original
    class.
    """
    from ..dataset.ormatic_interface import ChildBaseMappingDAO, ParentBaseMappingDAO

    parent = ParentBase(name="x", value=0)
    child = ChildBase(name="y", value=0)
    parent_mapping = ParentBaseMapping(name="x")
    child_mapping = ChildBaseMapping(name="y")

    parent_dao = to_data_access_object(source_object=parent_mapping)
    child_dao = to_data_access_object(source_object=child_mapping)

    session.add_all([parent_dao, child_dao])
    session.commit()

    child_result_dao = session.scalars(select(ChildBaseMappingDAO)).one()
    parent_result_dao = session.scalars(select(ParentBaseMappingDAO)).first()

    child_from_data_access_object = child_result_dao.from_data_access_object()
    parent_from_data_access_object = parent_result_dao.from_data_access_object()

    assert child_result_dao == child_dao
    assert parent_result_dao == parent_dao
    assert child_from_data_access_object == child
    assert parent_from_data_access_object == parent


def test_private_factories(session, database):
    obj = PrivateDefaultFactory()
    dao = to_data_access_object(source_object=obj)
    reconstructed: PrivateDefaultFactory = dao.from_data_access_object()
    assert reconstructed._private_list == []


def test_relationship_overloading(session, database):
    """
    A subclass that narrows the type of a related field stores and restores it through
    the parent's table.
    """
    from ..dataset.ormatic_interface import RelationshipParentDAO

    obj = RelationshipChild(positions=KRROODPosition(x=1, y=2, z=3))
    dao = to_data_access_object(source_object=obj)
    session.add(dao)
    session.commit()

    queried = session.scalars(select(RelationshipParentDAO)).one()
    reconstructed = queried.from_data_access_object()
    assert reconstructed.positions == KRROODPosition(x=1, y=2, z=3)


def test_alternative_mapping_inheritance(session, database):
    """
    The mapping of a subclass extends the mapping of its parent.
    """
    from ..dataset.ormatic_interface import ChildBaseMappingDAO, ParentBaseMappingDAO

    assert issubclass(ChildBaseMappingDAO, ParentBaseMappingDAO)


def test_inheritance_mapper_args(session, database):
    """
    A mapping inherited by a class without its own symbol still declares how SQLAlchemy
    maps the inheritance.
    """
    from ..dataset.ormatic_interface import (
        InheritanceBaseWithoutSymbolButAlternativelyMappedMappingDAO,
    )

    assert InheritanceBaseWithoutSymbolButAlternativelyMappedMappingDAO.__mapper_args__


def test_to_data_access_object_alternatively_mapped_parent(session, database):
    """
    A normally mapped class below an alternatively mapped parent stores the parent's
    related objects through the parent's mapping.
    """
    from ..dataset.ormatic_interface import (
        ChildLevel2NormallyMappedDAO,
        EntityMappingDAO,
        ParentAlternativelyMappedMappingDAO_entities_association,
    )

    ch2 = ChildLevel2NormallyMapped(
        base_attribute=1,
        entities=[Entity(name="a")],
        level_one_attribute=2,
        level_two_attribute=3,
    )
    ch2_dao: ChildLevel2NormallyMappedDAO = to_data_access_object(source_object=ch2)

    result_by_hand = ChildLevel2NormallyMappedDAO(
        derived_attribute="1",
        entities=[
            ParentAlternativelyMappedMappingDAO_entities_association(
                target=EntityMappingDAO(overwritten_name="a")
            )
        ],
        level_one_attribute=2,
        level_two_attribute=3,
    )

    assert isinstance(ch2_dao.entities[0].target, EntityMappingDAO)
    assert (
        ch2_dao.entities[0].target.overwritten_name
        == result_by_hand.entities[0].target.overwritten_name
    )
    assert len(ch2_dao.entities) == len(result_by_hand.entities)
    assert ch2_dao.level_one_attribute == result_by_hand.level_one_attribute
    assert ch2_dao.level_two_attribute == result_by_hand.level_two_attribute


def test_callable_alternative_mapping():
    callable_mapping = FunctionMapping.from_domain_object(obj=module_level_function)
    reconstructed = callable_mapping.to_domain_object()
    assert reconstructed() == 1


def test_callable_alternative_mapping_instance_method():
    callable_mapping = FunctionMapping.from_domain_object(
        obj=CallableWrapper.custom_instance_method
    )
    reconstructed = callable_mapping.to_domain_object()
    assert reconstructed is CallableWrapper.custom_instance_method


def test_callable_alternative_mapping_class_method():
    callable_mapping = FunctionMapping.from_domain_object(
        obj=CallableWrapper.custom_class_method
    )
    reconstructed = callable_mapping.to_domain_object()
    assert reconstructed == CallableWrapper.custom_class_method


def test_callable_alternative_mapping_static_method():
    callable_mapping = FunctionMapping.from_domain_object(
        obj=CallableWrapper.custom_static_method
    )
    reconstructed = callable_mapping.to_domain_object()
    assert reconstructed is CallableWrapper.custom_static_method
    assert reconstructed() == 4


def test_anonymous_function_mapping():
    func = lambda: 0
    callable_mapping = FunctionMapping.from_domain_object(obj=func)
    reconstructed = callable_mapping.to_domain_object()
    with pytest.raises(UncallableFunction):
        reconstructed()


def test_callable_mapping(session, database):

    obj = CallableWrapper(func=module_level_function)
    assert obj.func() == 1

    dao = to_data_access_object(source_object=obj)

    reconstructed = dao.from_data_access_object()
    assert reconstructed.func() == 1


def test_uuid(session, database):
    """
    A UUID field is stored and read back unchanged.
    """
    from ..dataset.ormatic_interface import UUIDWrapperDAO

    obj = UUIDWrapper(identification=uuid.uuid4())
    dao = to_data_access_object(source_object=obj)
    session.add(dao)
    session.commit()

    queried = session.scalars(select(UUIDWrapperDAO)).one()
    assert queried.identification == obj.identification


def test_list_of_custom_type(session, database):
    """
    A list of UUIDs is stored and read back unchanged, next to a single UUID.
    """
    from ..dataset.ormatic_interface import UUIDWrapperDAO

    obj = UUIDWrapper(
        identification=uuid.uuid4(), other_identifications=[uuid.uuid4(), uuid.uuid4()]
    )
    dao = to_data_access_object(source_object=obj)

    session.add(dao)
    session.commit()

    queried = session.scalars(select(UUIDWrapperDAO)).one()
    assert queried.identification == obj.identification
    assert queried.other_identifications == obj.other_identifications


def test_json_integration(session, database):
    """
    Fields holding objects serialized as JSON, alone and in a list, come back equal.
    """
    from ..dataset.ormatic_interface import JSONWrapperDAO

    obj = JSONWrapper(
        json_serializable_object=JSONSerializableClass(a=1, b=2),
        more_objects=[JSONSerializableClass(a=3, b=4)],
    )
    dao = to_data_access_object(source_object=obj)
    session.add(dao)
    session.commit()

    queried = session.scalars(select(JSONWrapperDAO)).one()
    reconstructed = queried.from_data_access_object()
    assert reconstructed == obj


def test_custom_type_from_foreign_package(session, database):
    """
    Regression test for a bug where a JSON-mapped field whose type lives in a package
    nothing else in the generated interface imports (here, ``krrood.random_events``)
    tripped a ``MappedAnnotationError`` at class-definition time, because
    ``WrappedTable.create_custom_type`` never registered that module as an import.
    """
    from ..dataset.ormatic_interface import HolderOfSimpleIntervalDAO

    obj = HolderOfSimpleInterval()
    dao = to_data_access_object(source_object=obj)
    session.add(dao)
    session.commit()

    queried = session.scalars(select(HolderOfSimpleIntervalDAO)).one()
    reconstructed = queried.from_data_access_object()
    assert reconstructed == obj


def test_many_to_many_with_same_type(session, database):
    """
    An object shared by two objects converted with one state is stored once and referred
    to from both.
    """
    from ..dataset.ormatic_interface import KRROODPositionDAO, KRROODPositionsDAO

    from ..dataset.ormatic_interface import KRROODPositionDAO, KRROODPositionsDAO

    state = ToDataAccessObjectState()
    position = KRROODPosition(x=1, y=2, z=3)
    ps1 = KRROODPositions(positions=[position], some_strings=["a"])
    ps2 = KRROODPositions(positions=[position], some_strings=["a"])

    ps1_dao = to_data_access_object(source_object=ps1, state=state)
    ps2_dao = to_data_access_object(source_object=ps2, state=state)

    session.add_all([ps1_dao, ps2_dao])
    session.commit()
    session.expunge_all()

    q1 = select(KRROODPositionDAO)
    r = session.scalars(q1).all()
    assert len(r) == 1

    q = select(KRROODPositionsDAO)
    r_ps1, r_ps2 = session.scalars(q).all()

    assert r_ps1.positions[0].target is r_ps2.positions[0].target


def test_multiple_inheritance(session, database):
    """
    A class with two mapped bases keeps the fields of both and comes back equal.
    """
    from ..dataset.ormatic_interface import MultipleInheritanceDAO

    obj = MultipleInheritance(
        primary_attribute="p", mixin_attribute="m", extra_attribute="e"
    )
    dao = to_data_access_object(source_object=obj)
    session.add(dao)
    session.commit()

    queried = session.scalars(select(MultipleInheritanceDAO)).one()
    reconstructed = queried.from_data_access_object()
    assert reconstructed == obj


def test_list_of_enum(session, database):
    """
    A list of enum members comes back as the same members in the same order.
    """
    from ..dataset.ormatic_interface import ListOfEnumDAO

    obj = ListOfEnum(
        list_of_enum=[TestEnum.OPTION_A, TestEnum.OPTION_B, TestEnum.OPTION_C]
    )
    dao = to_data_access_object(source_object=obj)

    session.add(dao)
    session.commit()

    queried = session.scalars(select(ListOfEnumDAO)).one()
    reconstructed = queried.from_data_access_object()
    assert reconstructed == obj
    assert reconstructed.list_of_enum == [
        TestEnum.OPTION_A,
        TestEnum.OPTION_B,
        TestEnum.OPTION_C,
    ]


def test_persons(session, database):
    """
    A person knowing another stores the other through an association row.
    """
    from ..dataset.ormatic_interface import PersonDAO

    p1 = Person(name="Alice")
    p2 = Person(name="Bob")
    p1.knows.append(p2)

    dao = to_data_access_object(source_object=p1)
    session.add(dao)
    session.commit()

    q = session.scalar(select(PersonDAO).where(PersonDAO.name == "Alice"))
    assert q.name == "Alice"
    assert q.knows[0].target.name == "Bob"


def test_underspecified_types():
    dao_class = get_data_access_object_class(UnderspecifiedTypesContainer)
    assert dao_class is not None
    inst = inspect(dao_class)
    column_names = [c_attr.key for c_attr in inst.mapper.column_attrs]
    assert "any_list" not in column_names
    assert "any_field" not in column_names


def test_position_set(session, database):
    """
    A set of objects comes back as an equal set.
    """
    from ..dataset.ormatic_interface import TestKRROODPositionSetDAO

    p1, p2 = KRROODPosition(x=1, y=2, z=3), KRROODPosition(x=2, y=3, z=4)
    obj = TestKRROODPositionSet(positions={p1, p2})
    dao = to_data_access_object(source_object=obj)
    session.add(dao)
    session.commit()

    r = session.scalars(select(TestKRROODPositionSetDAO)).one()
    reconstructed = r.from_data_access_object()
    assert reconstructed == obj


def test_post_init_and_circular_reference(session, database):
    """
    Test the 4-phase from_data_access_object logic with __post_init__ and circular
    references.
    """
    from ..dataset.ormatic_interface import (
        ContainerGenerationDAO,
        ContainerGenerationDAO_items_association,
        ItemWithBackreferenceDAO,
    )

    c1_dao = ContainerGenerationDAO()
    i1_dao = ItemWithBackreferenceDAO(value=10)
    i2_dao = ItemWithBackreferenceDAO(value=20)

    c1_dao.items = [
        ContainerGenerationDAO_items_association(target=i1_dao),
        ContainerGenerationDAO_items_association(target=i2_dao),
    ]
    i1_dao.container = c1_dao
    i2_dao.container = c1_dao

    session.add(c1_dao)
    session.commit()

    # Clear session to ensure we are loading from DB
    session.expunge_all()

    queried_c1_dao = session.scalars(select(ContainerGenerationDAO)).one()

    # Reconstruct domain object
    c1 = queried_c1_dao.from_data_access_object()

    assert isinstance(c1, ContainerGeneration)
    assert len(c1.items) == 2
    assert c1.items[0].value == 10
    assert c1.items[1].value == 20

    # Check if __post_init__ was called and backreferences are set
    assert c1.items[0].container is c1
    assert c1.items[1].container is c1


def test_polymorphic_enum(session, database):
    """
    Members of different subclasses of an enum are stored in one column, come back as
    themselves and can be filtered on.
    """
    from ..dataset.ormatic_interface import PolymorphicEnumAssociationDAO

    v1 = PolymorphicEnumAssociation(value=ChildEnum1.A)
    v2 = PolymorphicEnumAssociation(value=ChildEnum1.B)
    v3 = PolymorphicEnumAssociation(value=ChildEnum2.B)
    v4 = PolymorphicEnumAssociation(value=ChildEnum2.C)

    dao_1, dao_2, dao_3, dao_4 = (
        to_data_access_object(source_object=v1),
        to_data_access_object(source_object=v2),
        to_data_access_object(source_object=v3),
        to_data_access_object(source_object=v4),
    )

    session.add_all([dao_1, dao_2, dao_3, dao_4])
    session.commit()

    statement = select(PolymorphicEnumAssociationDAO)
    r1, r2, r3, r4 = session.scalars(statement).all()

    assert r1.from_data_access_object() == v1
    assert r2.from_data_access_object() == v2
    assert r3.from_data_access_object() == v3
    assert r4.from_data_access_object() == v4

    statement = select(PolymorphicEnumAssociationDAO).where(
        PolymorphicEnumAssociationDAO.value == ChildEnum1.B
    )
    r = session.scalars(statement).all()
    assert len(r) == 1


def test_generic_class(session, database):
    """
    Each parametrization of a generic class gets its own data access object extending
    the generic one, and objects of any parametrization come back equal.
    """
    from ..dataset.ormatic_interface import (
        GenericClassAssociationDAO,
        GenericClassAssociationDAO_associated_value_list_association,
        GenericClassDAO,
        GenericClass_KRROODPositionDAO,
        GenericClass_floatDAO,
    )

    from ..dataset.ormatic_interface import (
        GenericClassAssociationDAO,
        GenericClassAssociationDAO_associated_value_list_association,
        GenericClassDAO,
        GenericClass_KRROODPositionDAO,
        GenericClass_floatDAO,
    )

    assert issubclass(GenericClass_floatDAO, GenericClassDAO)
    assert issubclass(GenericClass_KRROODPositionDAO, GenericClassDAO)
    assert hasattr(GenericClass_KRROODPositionDAO, "value")
    assert hasattr(GenericClass_KRROODPositionDAO, "optional_value")
    assert hasattr(GenericClass_KRROODPositionDAO, "container")

    assert hasattr(GenericClassAssociationDAO, "associated_value")
    generic_position = GenericClass[KRROODPosition](
        value=KRROODPosition(x=1.0, y=2.0, z=3.0)
    )
    obj = GenericClassAssociation(
        associated_value=GenericClass[float](value=1.0),
        associated_value_list=[
            generic_position,
            generic_position,
        ],
        associated_value_not_parametrized=generic_position,
        associated_value_not_parametrized_list=[GenericClass(value=2.0)],
    )
    dao: GenericClassAssociationDAO = to_data_access_object(source_object=obj)
    assert isinstance(dao.associated_value, GenericClass_floatDAO)
    assert dao.associated_value.value == 1

    session.add(dao)
    session.commit()

    # check that there exist two relations in the generic position relations table.
    q = session.execute(
        select(GenericClassAssociationDAO_associated_value_list_association)
    ).all()
    assert len(q) == 2

    q = session.scalar(select(GenericClassAssociationDAO))
    assert q.associated_value.value == 1

    reconstructed: GenericClassAssociation = q.from_data_access_object()
    assert reconstructed.associated_value == obj.associated_value
    assert len(reconstructed.associated_value_list) == 2
    assert reconstructed.associated_value_list == obj.associated_value_list
    assert reconstructed.associated_value_not_parametrized == generic_position
    [reconstructed_bare_value] = reconstructed.associated_value_not_parametrized_list
    assert not hasattr(reconstructed_bare_value, "value")
    assert reconstructed_bare_value.optional_value is None
    assert reconstructed_bare_value.container == []


def test_shared_parametrization_resolves_the_same_whichever_field_reaches_it_first():
    """
    A parametrized instance carries its own type argument, so it resolves to its
    concrete DAO even when the first field to reach it is typed to the bare generic.

    The conversion state keeps the DAO it resolves for an object the first time it sees
    it, and objects are reachable from several owners, so a resolution that depended on
    which field got there first would pin a shared object to the ambiguous base DAO and
    drop everything the concrete table holds.
    """
    from ..dataset.ormatic_interface import GenericClass_KRROODPositionDAO

    shared = GenericClass[KRROODPosition](value=KRROODPosition(x=1.0, y=2.0, z=3.0))
    reached_through_bare_field = GenericClassAssociation(
        associated_value=GenericClass[float](value=1.0),
        associated_value_list=[],
        associated_value_not_parametrized=shared,
    )
    reached_through_parametrized_field = GenericClassAssociation(
        associated_value=GenericClass[float](value=9.0),
        associated_value_list=[shared],
    )

    state = ToDataAccessObjectState()
    bare_first_dao = to_data_access_object(
        source_object=reached_through_bare_field, state=state
    )
    parametrized_second_dao = to_data_access_object(
        source_object=reached_through_parametrized_field, state=state
    )

    shared_dao = bare_first_dao.associated_value_not_parametrized
    assert isinstance(shared_dao, GenericClass_KRROODPositionDAO)
    assert shared_dao.value.z == 3.0
    assert parametrized_second_dao.associated_value_list[0].target is shared_dao


def test_consistent_hashes_of_association_object_table_names():
    """
    The table of an association is named by a hash that stays the same across runs.
    """
    from ..dataset.ormatic_interface import PersonDAO_knows_association

    assert (
        PersonDAO_knows_association.__tablename__
        == "_10251237771265734374157775849381996404106456336813529796572184"
    )


def test_class_dependencies(session, database):
    """
    Reading an object back records which of its mappings had to be built before which.
    """
    from ..dataset.ormatic_interface import EntryPointMappingDAO

    from ..dataset.ormatic_interface import EntryPointMappingDAO

    b1 = BuildFirst(value="a")
    b2 = BuildFirst(value="b")
    a1 = BuildFirstAssociation(build_first=b1)

    instance = Entrypoint(build_first=b2, build_first_association=a1)
    dao = to_data_access_object(source_object=instance)
    session.add(dao)
    session.commit()

    queried_dao = session.scalars(select(EntryPointMappingDAO)).one()
    state = FromDataAccessObjectState()
    reconstructed = queried_dao.from_data_access_object(state=state)

    assert set(state._class_dependencies.nodes()) == {
        BuildFirstMapping,
        EntryPointMapping,
    }

    edges = {
        (state._class_dependencies[source], state._class_dependencies[target])
        for source, target in state._class_dependencies.edge_list()
    }
    assert edges == {
        (BuildFirstMapping, EntryPointMapping),
    }


def test_path_custom_type(session, database):
    """
    A path field comes back as an equal path.
    """
    from ..dataset.ormatic_interface import PathAssociationDAO

    path = PathAssociation(path=Path.home())

    dao = to_data_access_object(source_object=path)
    session.add(dao)
    session.commit()

    queried = session.scalars(select(PathAssociationDAO)).one()
    reconstructed = queried.from_data_access_object()
    assert isinstance(reconstructed.path, Path)
    assert reconstructed == path


def test_duration_keeps_sub_second_resolution(session, database):
    """
    A duration keeps its microseconds through the database.
    """
    from ..dataset.ormatic_interface import DurationAssociationDAO

    duration = DurationAssociation(duration=timedelta(seconds=3, microseconds=12500))

    dao = to_data_access_object(source_object=duration)
    session.add(dao)
    session.commit()

    queried = session.scalars(select(DurationAssociationDAO)).one()
    assert queried.from_data_access_object() == duration


def test_selectin_loading_preloads_relationships(session, database):
    """
    Relationship attributes are loaded eagerly (the generated relationships use
    lazy='selectin') and remain accessible after the instance is detached from the
    session, with or without the selectin_loading() context manager.
    """
    from ..dataset.ormatic_interface import KRROODPositionsDAO

    p1 = KRROODPosition(x=1, y=2, z=3)
    p2 = KRROODPosition(x=2, y=3, z=4)
    positions = KRROODPositions(positions=[p1, p2], some_strings=["a"])
    session.add(to_data_access_object(source_object=positions))
    session.commit()
    session.expunge_all()

    # With selectin_loading: the relationship is pre-fetched during the query.
    with selectin_loading(session):
        dao_eager = session.scalars(select(KRROODPositionsDAO)).one()
    session.expunge_all()
    # The positions list was loaded inside the context, so it is accessible on
    # the now-detached instance without any further database access.
    assert len(dao_eager.positions) == 2

    # Without selectin_loading: the mapper-level lazy='selectin' configuration
    # still pre-fetches the relationship during the query.
    dao_lazy = session.scalars(select(KRROODPositionsDAO)).one()
    session.expunge_all()
    assert len(dao_lazy.positions) == 2


def test_selectin_loading_reduces_queries_during_from_data_access_object(
    session, database
):
    """
    All relationships are bulk-fetched in O(1) queries during the initial read (mapper-
    level lazy='selectin'), so from_data_access_object() makes zero additional DB round-
    trips, with or without the selectin_loading() context manager.
    """
    from ..dataset.ormatic_interface import KRROODPositionsDAO

    N = 30
    positions = KRROODPositions(
        positions=[
            KRROODPosition(x=float(i), y=float(i), z=float(i)) for i in range(N)
        ],
        some_strings=["s"],
    )
    session.add(to_data_access_object(source_object=positions))
    session.commit()
    session.expunge_all()

    engine = session.bind
    query_count = [0]

    def _count(conn, cursor, statement, parameters, context, executemany):
        query_count[0] += 1

    sa_event.listen(engine, "after_cursor_execute", _count)
    try:
        # Without selectin_loading: the mapper-level lazy='selectin' already
        # bulk-fetches all relationships during the initial query.
        dao_lazy = session.scalars(select(KRROODPositionsDAO)).one()
        query_count[0] = 0
        dao_lazy.from_data_access_object()
        queries_without = query_count[0]

        session.expunge_all()

        # With selectin_loading: all relationships are bulk-fetched during the
        # initial query; from_data_access_object() afterwards hits the DB zero times.
        with selectin_loading(session):
            dao_eager = session.scalars(select(KRROODPositionsDAO)).one()
        query_count[0] = 0
        dao_eager.from_data_access_object()
        queries_with = query_count[0]
    finally:
        sa_event.remove(engine, "after_cursor_execute", _count)

    # from_data_access_object() must issue no queries at all in either case.
    assert queries_without == 0, (
        f"Expected 0 queries without selectin_loading but got {queries_without}"
    )
    assert queries_with == 0, (
        f"Expected 0 queries with selectin_loading but got {queries_with}"
    )
