"""
Fixtures shared by the krrood tests, and the generation of their ORM interface.
"""

from __future__ import annotations

# %% ORM interface this one builds on

# Built before generate_sqlalchemy_interface below imports it: the test interface builds
# on the interface of krrood.probabilistic_models, so circuits and the test classes are
# stored together. The build runs once per process and never on an xdist worker.
from cognitive_robot_abstract_machine.orm_interfaces import (
    ObjectRelationalMappingPackage,
)

from ..orm_interface_build import regenerate_orm_interfaces

regenerate_orm_interfaces(ObjectRelationalMappingPackage.PROBABILISTIC_MODELS)

import logging
import os
import traceback
from pathlib import Path
from dataclasses import is_dataclass

import pytest
from sqlalchemy.orm import configure_mappers, sessionmaker

import krrood.ormatic.data_access_objects.symbol_graph_mappings
import krrood.symbol_graph.symbol_graph
from krrood.class_diagrams.class_diagram import ClassDiagram
from krrood.entity_query_language.predicate import (
    HasTypes,
    HasType,
)
from krrood.entity_query_language.testing.result_generation import (
    AtomicFileReplacement,
    regenerate_verbalization_results,
)
from krrood.ormatic.data_access_objects.alternative_mappings import *  # type: ignore
from krrood.ormatic.helper import OrmaticInterfaceInformation
from krrood.ormatic.ormatic import ORMatic
from krrood.ormatic.type_dict import TypeDict
from krrood.class_diagrams.utils import classes_of_module
from krrood.ormatic.utils import create_engine
from krrood.ormatic.utils import drop_database
from krrood.patterns.role import Role
from krrood.symbol_graph.symbol_graph import SymbolGraph
from krrood.utils import recursive_subclasses
from .dataset import (
    example_classes,
    semantic_world_like_classes,
    alternative_mappings_construction_order,
    annotated_fields,
    chained_exceptions,
    computed_contract_attributes,
    dataclass_field_descriptors,
    derived_summaries,
    clashing_field_names,
    classes_with_generic,
    identity_hashed_values_created_on_access,
    interface_typed_fields,
    mixed_part_classes,
    plan_steps,
    multiple_inheritance,
    ordered_and_unordered_parts,
    ordered_collections,
    single_value_classes,
    wrapped_fields,
)
from .dataset.throwing_trials import (
    Court,
    ReleasePoint,
    Throw,
    ThrowMeasurements,
    ThrowParameters,
)
from .dataset.example_classes import (
    KRROODPhysicalObject,
    NotMappedParent,
    ChildNotMapped,
    ConceptType,
    JSONSerializableClass,
    GenericJSONSerializableClass,
    TextJSONSerializableClass,
)
from .dataset.role_and_ontology import (
    university_ontology_like_classes_without_descriptors,
    role_takers_in_another_module,
    classes_for_testing_role_recursion_error,
    roles_over_a_value_stored_as_json,
)
from .dataset.semantic_world_like_classes import *
from .test_eql.conf.world.doors_and_drawers import DoorsAndDrawersWorld
from .test_eql.conf.world.handles_and_containers import (
    HandlesAndContainersWorld,
    InferredCabinetsWorld,
)


def generate_sqlalchemy_interface():
    """
    Generate the SQLAlchemy interface file before tests run.

    This ensures the file exists before any imports attempt to use it, solving
    krrood_test isolation issues when running all tests.
    """
    import krrood.probabilistic_models.orm.ormatic_interface

    dependencies = ORMatic.read_dependencies(
        ormatic_interface_dependencies=[
            krrood.probabilistic_models.orm.ormatic_interface
        ]
    )

    # build the symbol graph
    SymbolGraph.clear()
    symbol_graph = SymbolGraph(packages=["krrood", "test.krrood"])

    # collect all classes that need persistence
    all_classes = {c.clazz for c in symbol_graph._class_diagram.wrapped_classes}
    all_classes |= set(classes_of_module(krrood.symbol_graph.symbol_graph))
    all_classes |= set(classes_of_module(example_classes))
    all_classes |= set(classes_of_module(semantic_world_like_classes))
    all_classes |= set(classes_of_module(derived_summaries))
    all_classes |= set(classes_of_module(ordered_and_unordered_parts))
    all_classes |= set(
        classes_of_module(university_ontology_like_classes_without_descriptors)
    )
    all_classes |= set(classes_of_module(role_takers_in_another_module))
    all_classes |= set(classes_of_module(classes_for_testing_role_recursion_error))
    all_classes |= set(classes_of_module(roles_over_a_value_stored_as_json))
    all_classes |= set(classes_of_module(alternative_mappings_construction_order))
    all_classes |= set(classes_of_module(annotated_fields))
    all_classes |= set(classes_of_module(chained_exceptions))
    all_classes |= set(classes_of_module(computed_contract_attributes))
    all_classes |= set(classes_of_module(dataclass_field_descriptors))
    all_classes |= set(classes_of_module(clashing_field_names))
    all_classes |= set(classes_of_module(classes_with_generic))
    all_classes |= set(classes_of_module(single_value_classes))
    all_classes |= set(classes_of_module(identity_hashed_values_created_on_access))
    all_classes |= set(classes_of_module(interface_typed_fields))
    all_classes |= set(classes_of_module(multiple_inheritance))
    all_classes |= set(classes_of_module(ordered_collections))
    all_classes |= set(classes_of_module(mixed_part_classes))
    all_classes |= set(classes_of_module(plan_steps))
    all_classes |= set(classes_of_module(wrapped_fields))
    all_classes |= {Symbol, Role}
    all_classes |= set(dependencies.classes)
    all_classes |= {Court, ReleasePoint, Throw, ThrowMeasurements, ThrowParameters}

    # remove classes that don't need persistence
    all_classes -= {HasType, HasTypes, ContainsType}
    all_classes -= {NotMappedParent, ChildNotMapped, JSONSerializableClass}
    all_classes -= {GenericJSONSerializableClass, TextJSONSerializableClass}

    # only keep dataclasses
    all_classes = {
        c
        for c in all_classes
        if is_dataclass(c) and not issubclass(c, AlternativeMapping)
    }

    # a mapped class need not be a dataclass, such as an interface its mappings share
    all_classes |= {
        alternative_mapping.original_class()
        for alternative_mapping in recursive_subclasses(AlternativeMapping)
    }

    all_classes |= {FunctionType}
    logging.basicConfig(level=logging.DEBUG)
    logging.getLogger("krrood").setLevel(logging.DEBUG)

    class_diagram = ClassDiagram(
        classes=list(sorted(all_classes, key=lambda c: c.__name__, reverse=True))
    )

    instance = ORMatic(
        class_dependency_graph=class_diagram,
        interface_information=OrmaticInterfaceInformation(
            type_mappings=TypeDict(
                _dict={**dependencies.type_mappings, KRROODPhysicalObject: ConceptType}
            ),
            alternative_mappings=recursive_subclasses(AlternativeMapping),
            externally_mapped_classes=dependencies.externally_mapped_classes,
        ),
        ormatic_interface_dependencies=[
            krrood.probabilistic_models.orm.ormatic_interface
        ],
    )

    instance.make_all_tables()

    file_path = os.path.join(
        os.path.dirname(__file__), "dataset", "ormatic_interface.py"
    )

    # Every pytest-xdist worker regenerates this shared file while the others collect.
    replacement = AtomicFileReplacement(destination=Path(file_path))
    with replacement.temporary_path() as path, path.open("w") as temporary_file:
        instance.to_sqlalchemy_file(file=temporary_file)

    return instance


def pytest_configure(config):
    """
    Set log levels before krrood_test collection.
    """
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    logging.getLogger("numpy").setLevel(logging.WARNING)


# Generate ormatic_interface.py when this conftest is loaded, before any test imports it.
generate_sqlalchemy_interface()

# Generate verbalization_results.py the same way: always fresh, so a wording change
# shows up as an ordinary diff to review before committing, instead of a failing test.
regenerate_verbalization_results(
    krrood,
    os.path.join(
        os.path.dirname(__file__),
        "test_eql",
        "test_verbalization",
        "verbalization_results.py",
    ),
)


@pytest.fixture
def handles_and_containers_world() -> World:
    world = HandlesAndContainersWorld().create()
    return world


@pytest.fixture
def inferred_cabinets_world() -> World:
    world = InferredCabinetsWorld().create()
    return world


@pytest.fixture
def doors_and_drawers_world() -> World:
    world = DoorsAndDrawersWorld().create()
    SymbolGraph()
    return world


@pytest.fixture(autouse=True)
def cleanup_after_test():
    # Rebuild a clean, package-scoped symbol graph before each test. Scoping to the same
    # packages as generate_sqlalchemy_interface keeps Symbol subclasses imported from other
    # packages (e.g. coraplex / semantic_digital_twin pulled in during collection) out of the
    # class diagram, so they cannot leak in and corrupt type resolution for later tests.
    SymbolGraph.clear()
    SymbolGraph(packages=["krrood", "test.krrood"])
    yield
    SymbolGraph().clear()


@pytest.fixture(scope="session", autouse=True)
def register_orm_mappers() -> None:
    """
    Load the ORM interface, whose import registers the mappers every test may use.
    """
    from .dataset import ormatic_interface  # noqa: F401


@pytest.fixture(scope="session")
def engine():
    configure_mappers()
    engine = create_engine("sqlite:///:memory:")
    yield engine
    engine.dispose()


@pytest.fixture(scope="session")
def session(engine):
    session_maker = sessionmaker(engine)
    session = session_maker()
    yield session
    session.close()


@pytest.fixture
def database(engine, session):
    """
    Create the tables of the test ORM interface for the test, and drop the database
    after it.
    """
    from .dataset.ormatic_interface import Base

    Base.metadata.create_all(engine)
    yield
    drop_database(engine)
