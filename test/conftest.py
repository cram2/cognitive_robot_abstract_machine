"""
Fixtures, options and hooks shared by the test suites of every package.
"""

from __future__ import annotations

import os
import threading
import time
from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
import pytest

from semantic_digital_twin.specifications.connections import (
    ConnectionSpecification,
    ActiveConnection1DOFSpecification,
    ScrewAxisConnectionSpecification,
)
from semantic_digital_twin.predefined_maps.building_floor import BuildingFloor
from semantic_digital_twin.callbacks.callback import Callback
from semantic_digital_twin.robots.daisy import DAiSy
from semantic_digital_twin.semantic_annotations.mixins import (
    HasRootBody,
    HasRootKinematicStructureEntity,
)
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedomLimits,
)

from .dataset.robots_on_a_drive import RobotOnADifferentialDrive, RobotOnAnOmniDrive
from .living_worlds import (
    LivingWorlds,
)
from .orm_interface_build import ORM_BUILD_OPTION, OrmBuild
from .ros_domain import RosDomainClaim, RosDomainRange

try:
    from semantic_digital_twin.robots.garmi import Garmi
except ImportError:
    Garmi = None
from semantic_digital_twin.robots.franka_mobile_fr3_duo import FrankaMobileFR3Duo

from .sampling import SAMPLING_SEED

try:
    from .plan_running import robot_extensions
except ModuleNotFoundError:
    # ROS dependencies.
    robot_extensions = None

try:
    from semantic_digital_twin.adapters.ros import background_node
except ModuleNotFoundError:
    # ROS dependencies.
    background_node = None
from semantic_digital_twin.adapters.package_resolver import PathResolver
from semantic_digital_twin.collision_checking.collision_matrix import (
    MaxAvoidedCollisionsOverride,
)
from typing_extensions import Iterator, TypeVar

CallbackT = TypeVar("CallbackT", bound=Callback)
"""
The kind of publisher a test started.
"""
from krrood.class_diagrams.class_diagram import ClassDiagram
from krrood.symbol_graph.symbol_graph import SymbolGraph, Symbol
from krrood.ontomatic.property_descriptor.attribute_introspector import (
    DescriptorAwareIntrospector,
)
from krrood.utils import recursive_subclasses
from semantic_digital_twin.adapters.mesh import STLParser
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import ParsingError
from semantic_digital_twin.predefined_maps.apartment_environment import (
    ApartmentEnvironment,
)
from semantic_digital_twin.robots.robot_part_mixins import (
    HasMobileBase,
    TGenericMobileBase,
)
from semantic_digital_twin.robots.robot_parts import AbstractRobot
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.minimal_robot import MinimalRobot
from semantic_digital_twin.robots.pr2 import PR2
from semantic_digital_twin.robots.stretch import Stretch
from semantic_digital_twin.robots.tiago import Tiago
from semantic_digital_twin.robots.tracy import Tracy, TracyJoint
from semantic_digital_twin.robots.armar7 import Armar7
from semantic_digital_twin.robots.icub3 import ICub3
from semantic_digital_twin.robots.justin import Justin
from semantic_digital_twin.robots.mmp_dresden import MMPDresden
from semantic_digital_twin.robots.unitree_g1 import UnitreeG1
from semantic_digital_twin.robots.walker_s2 import WalkerS2
from semantic_digital_twin.semantic_annotations.semantic_annotations import (
    Milk,
    Table,
    Apple,
    Orange,
    Carrot,
    Lettuce,
    Banana,
    Spoon,
    Drawer,
    Handle,
    Elevator,
    Door,
    Floor,
    GroundFloor,
    FirstFloor,
    Level,
    SemanticEnvironmentAnnotation,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Vector3Dimensional,
    Point3Dimensional,
)
from semantic_digital_twin.utils import rclpy_installed
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    OmniDrive,
    DifferentialDrive,
    FixedConnection,
    Connection6DoF,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.geometry import (
    Box,
    Scale,
    Cylinder,
    Sphere,
)
from krrood_image.color import NamedColor
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import (
    Body,
    Region,
)
###############################
### Fixture Usage Guide #######
###############################

"""
This file composes the Pytest fixtures for all tests in the monorepo.

Some basic facts about fixtures:
 * conftest.py and test directories inherit the fixtures from contests from upper directories
 * Fixtures can be scoped, possible values are: function, class, module, package, session
 * Fixtures can use other fixtures
    * This only works the requesting fixture is scoped less or equal the the requested fixture (function requesting session works)
 * The return/yield value of fixtures is being cached.
    * In case of worlds this is important since always the same world is returned by a session scoped fixture

General Remarks:
    * Apparently generating the robot semantic view takes some time so it should be done in the session scoped setup

The structure of fixtures in this conftest:
    * World setup fixtures:
        These setup a world and return it, they are scoped for a whole session
         THEY SHOULD NOT BE USED DIRECTLY!
         This is the case since the returned world will always be the same and changing the state or model of it will
         cause side effects in other tests. They can only be used if the test does not change the state or model
    * Merging setup fixtures:
        These combine one or more different worlds from other fixtures.
        THEY SHOULD NOT BE USED DIRECTLY
        for the same reason as the world setup fixtures.
    * State reset fixture:
        This fixtures are scoped for functions and reset the state between tests runs.
        THEY CAN BE USED FOR TESTS THAT ONLY CHANGE THE STATE
        Since resetting the state between test runs is easy this is the most common fixture for tests
    * Model changing fixtures:
        This fixtures are scoped for functions, they are a copy of the world from the world setup and are discarded
        after the test since there is no good method to reset the model after a test has changed it.
"""

LIVING_WORLDS = pytest.StashKey[LivingWorlds]()
"""
Where a run keeps the record of which test created each world.
"""

ROS_DOMAIN_CLAIM = pytest.StashKey[RosDomainClaim]()
"""
Where a process keeps the ROS domain id it holds until it ends.
"""


def pytest_addoption(parser: pytest.Parser) -> None:
    """
    Let a run state when it builds the ORM interfaces it reads.

    ..note:: Registering the option is what lets a run state it and read it in ``--help``.
        The build itself happens while pytest is still importing the conftests, before it
        has parsed anything, so :meth:`OrmBuild.requested` reads the choice off the
        arguments as they were given rather than off the parsed configuration.
    """
    parser.addoption(
        ORM_BUILD_OPTION,
        choices=OrmBuild.choices(),
        default=None,
        help=(
            "when to build the generated ORM interfaces; "
            f"'{OrmBuild.AUTO}' builds only what the checkout has not built since its "
            f"sources changed, '{OrmBuild.ALWAYS}' builds every run, whatever the "
            f"checkout holds, '{OrmBuild.NEVER}' builds nothing, and reads whatever the "
            "checkout holds"
        ),
    )


def pytest_configure(config: pytest.Config) -> None:
    """
    Give the run its own ROS domain, and start recording the worlds it creates.

    ..note:: The record starts here rather than in a fixture so that it also sees the
        worlds a test module creates while it is being imported.
    """
    config.stash[ROS_DOMAIN_CLAIM] = RosDomainRange().claim_free_domain()

    living_worlds = LivingWorlds(world_type=World)
    living_worlds.watch()
    config.stash[LIVING_WORLDS] = living_worlds


def pytest_unconfigure(config: pytest.Config) -> None:
    """
    Give the run's ROS domain back to other runs.
    """
    config.stash[ROS_DOMAIN_CLAIM].release()


def pytest_runtest_setup(item: pytest.Item) -> None:
    """
    Attribute the worlds created from now on to the test that is about to run.
    """
    item.config.stash[LIVING_WORLDS].current_test = item.nodeid


@pytest.fixture(scope="session")
def _session_class_diagram() -> ClassDiagram:
    # We need to pass the class diagram, since otherwise some names are not found anymore
    # after clearing the symbol graph, since World is not a symbol. Built once per
    # session: the set of Symbol subclasses is static after collection, and the
    # SymbolGraph singleton reset below only needs to drop per-test instance state, not
    # this class-level graph.
    return ClassDiagram(
        classes=recursive_subclasses(Symbol) + [World],
        introspector=DescriptorAwareIntrospector(),
    )


@pytest.fixture(autouse=True, scope="function")
def cleanup_after_test(_session_class_diagram):
    SymbolGraph.clear_instance()
    SymbolGraph(_class_diagram=_session_class_diagram)
    # runs BEFORE each test
    yield
    # runs AFTER each test (even if the test fails or errors)
    SymbolGraph.clear_instance()


@pytest.fixture(autouse=True, scope="module")
def check_for_leaked_worlds(request: pytest.FixtureRequest) -> Iterator[None]:
    """
    Fail a test module that leaves too many worlds in memory, naming the tests that
    created the ones that survived.
    """
    yield
    request.config.stash[LIVING_WORLDS].enforce_limit(module=request.node.nodeid)


#############################################
############### Worlds ######################
#############################################


@pytest.fixture()
def mini_world() -> World:
    """
    A world of two bodies joined by a revolute connection about the z axis.
    """
    world = World()
    with world.modify_world():
        body = Body(name=PrefixedName(name="root"))
        body2 = Body(name=PrefixedName(name="tip"))
        connection = ScrewAxisConnection.create_with_dofs(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z()
            ),
            world=world,
            parent=body,
            child=body2,
        )
        world.add_connection(connection=connection)
    return world


@pytest.fixture()
def world_with_two_bodies() -> tuple[World, Body, Body]:
    """
    A fresh world with an unconnected parent and child body, ready to receive a
    connection.
    """
    world = World()
    parent = Body(name=PrefixedName(name="parent"))
    child = Body(name=PrefixedName(name="child"))
    return world, parent, child


@pytest.fixture()
def cylinder_bot_world():
    robot_world = World()
    with robot_world.modify_world():
        robot = Body(
            name=PrefixedName(name="bot"),
            collision=ShapeCollection(shapes=[Cylinder(width=0.1, height=0.5)]),
        )
        robot_world.add_body(body=robot)
        RobotOnAnOmniDrive.from_world(world=robot_world)
    world = World()
    with world.modify_world():
        body = Body(
            name=PrefixedName(name="map"),
        )
        environment = Body(
            name=PrefixedName(name="environment"),
            collision=ShapeCollection(shapes=[Cylinder(width=0.5, height=0.5)]),
        )
        env_connection = FixedConnection(
            parent=body,
            child=environment,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1
            ),
        )
        world.add_connection(connection=env_connection)

        environment2 = Body(
            name=PrefixedName(name="environment2"),
            collision=ShapeCollection(shapes=[Cylinder(width=0.5, height=0.5)]),
        )
        env_connection2 = FixedConnection(
            parent=body,
            child=environment2,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                y=0.5
            ),
        )
        world.add_connection(connection=env_connection2)

        connection = OmniDrive.create_with_dofs(
            world=world, parent=body, child=robot_world.root
        )
        world.merge_world(other=robot_world, root_connection=connection)
        world.set_dofs_has_hardware_interface(dofs=connection.active_dofs, value=True)

        world.collision_manager.max_avoided_bodies_rules.append(
            MaxAvoidedCollisionsOverride(value=2, bodies={robot})
        )

    return world


@pytest.fixture()
def self_collision_bot_world():
    world = World()
    with world.modify_world():
        robot = Body(
            name=PrefixedName(name="map"),
            collision=ShapeCollection(shapes=[Sphere(radius=0.1)]),
            visual=ShapeCollection(shapes=[Sphere(radius=0.1)]),
        )
        l_shoulder = Body(
            name=PrefixedName(name="l_shoulder"),
            collision=ShapeCollection(shapes=[Sphere(radius=0.1)]),
            visual=ShapeCollection(shapes=[Sphere(radius=0.1)]),
        )
        l_tip = Body(
            name=PrefixedName(name="l_tip"),
            collision=ShapeCollection(shapes=[Sphere(radius=0.1)]),
            visual=ShapeCollection(shapes=[Sphere(radius=0.1)]),
        )
        l_thumb = Body(
            name=PrefixedName(name="l_thumb"),
            collision=ShapeCollection(shapes=[Sphere(radius=0.1)]),
            visual=ShapeCollection(shapes=[Sphere(radius=0.1)]),
        )
        r_shoulder = Body(
            name=PrefixedName(name="r_shoulder"),
            collision=ShapeCollection(shapes=[Sphere(radius=0.1)]),
            visual=ShapeCollection(shapes=[Sphere(radius=0.1)]),
        )
        r_tip = Body(
            name=PrefixedName(name="r_tip"),
            collision=ShapeCollection(shapes=[Sphere(radius=0.1)]),
            visual=ShapeCollection(shapes=[Sphere(radius=0.1)]),
        )
        r_thumb = Body(
            name=PrefixedName(name="r_thumb"),
            collision=ShapeCollection(shapes=[Sphere(radius=0.1)]),
            visual=ShapeCollection(shapes=[Sphere(radius=0.1)]),
        )

        world.add_connection(
            connection=ScrewAxisConnection.create_with_dofs(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.Z()
                ),
                parent=robot,
                child=l_shoulder,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.2, y=0.2
                ),
                world=world,
            )
        )
        world.add_connection(
            connection=ScrewAxisConnection.create_with_dofs(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.Z()
                ),
                parent=l_shoulder,
                child=l_tip,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.2
                ),
                world=world,
            )
        )
        world.add_connection(
            connection=FixedConnection(
                parent=l_tip,
                child=l_thumb,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=-0.05, z=0.1
                ),
            )
        )

        world.add_connection(
            connection=ScrewAxisConnection.create_with_dofs(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.Z()
                ),
                parent=robot,
                child=r_shoulder,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.2,
                    y=-0.2,
                ),
                world=world,
            )
        )
        world.add_connection(
            connection=ScrewAxisConnection.create_with_dofs(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.Z()
                ),
                parent=r_shoulder,
                child=r_tip,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0.2
                ),
                world=world,
            )
        )
        world.add_connection(
            connection=FixedConnection(
                parent=r_tip,
                child=r_thumb,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    y=0.05, z=0.1
                ),
            )
        )
        MinimalRobot.from_world(world=world)

    return world


@pytest.fixture(scope="session")
def supported_abstract_robots():
    return [
        PR2,
        Tiago,
        Justin,
        HSRB,
        Tracy,
        Stretch,
        Armar7,
        ICub3,
        UnitreeG1,
        MMPDresden,
        DAiSy,
        Garmi,
        # Its description is cloned by .github/docker/setup_workspace.py, so an image
        # built before that clone was added does not have it.
        *(
            [FrankaMobileFR3Duo]
            if FrankaMobileFR3Duo.is_description_installed()
            else []
        ),
        *([WalkerS2] if WalkerS2.is_description_installed() else []),
    ]


@pytest.fixture()
def cylinder_bot_diff_world():
    robot_world = World()
    with robot_world.modify_world():
        robot = Body(
            name=PrefixedName(name="bot"),
            collision=ShapeCollection(shapes=[Cylinder(width=0.1, height=0.5)]),
        )
        robot_world.add_body(body=robot)
        RobotOnADifferentialDrive.from_world(world=robot_world)
    world = World()
    with world.modify_world():
        body = Body(
            name=PrefixedName(name="map"),
        )
        environment = Body(
            name=PrefixedName(name="environment"),
            collision=ShapeCollection(shapes=[Cylinder(width=0.5, height=0.5)]),
        )
        env_connection = FixedConnection(
            parent=body,
            child=environment,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1
            ),
        )
        world.add_connection(connection=env_connection)

        connection = DifferentialDrive.create_with_dofs(
            world=world, parent=body, child=robot_world.root
        )
        world.merge_world(other=robot_world, root_connection=connection)
        world.set_dofs_has_hardware_interface(dofs=connection.active_dofs, value=True)

    return world


def world_with_urdf_factory(
    robot_semantic_annotation: type[HasMobileBase],
    robot_starting_pose: HomogeneousTransformationMatrix3Dimensional | None = None,
    urdf_path_resolver: PathResolver | None = None,
    robot_localization_pose: HomogeneousTransformationMatrix3Dimensional | None = None,
):
    """
    Builds this tree:
    map -> odom_combined -> "urdf tree"
    """
    drive_connection_type = robot_semantic_annotation.get_type_of_generic_parameter(
        parameter=TGenericMobileBase
    ).get_drive_connection_type()
    urdf_parser = URDFParser.from_file(
        file_path=robot_semantic_annotation.get_ros_file_path(),
        path_resolver=urdf_path_resolver,
        use_visual_as_collision_backup=(
            robot_semantic_annotation.uses_visual_as_collision_backup
        ),
    )
    world_with_urdf = urdf_parser.create_world()
    if robot_semantic_annotation is not None:
        robot_semantic_annotation.from_world(world=world_with_urdf)

    with world_with_urdf.modify_world():
        old_root = world_with_urdf.root
        map = Body(name=PrefixedName(name="map"))
        localization_body = Body(name=PrefixedName(name="odom_combined"))

        map_C_localization = Connection6DoF.create_with_dofs(
            world=world_with_urdf, parent=map, child=localization_body
        )
        world_with_urdf.add_connection(connection=map_C_localization)

        c_root_bf = drive_connection_type.create_with_dofs(
            parent=localization_body,
            child=old_root,
            world=world_with_urdf,
        )
        world_with_urdf.add_connection(connection=c_root_bf)
        world_with_urdf.set_dofs_has_hardware_interface(
            dofs=c_root_bf.active_dofs, value=True
        )
    if robot_localization_pose is not None:
        map_C_localization.origin = robot_localization_pose

    if robot_starting_pose is not None:
        c_root_bf.origin = robot_starting_pose

    return world_with_urdf


@pytest.fixture(scope="session")
def _pr2_world_setup():
    return world_with_urdf_factory(PR2)


@pytest.fixture(scope="function")
def pr2_world_copy(_pr2_world_setup):
    result = deepcopy(_pr2_world_setup)
    return result


@pytest.fixture(scope="session")
def _hsr_world_setup():
    return world_with_urdf_factory(HSRB)


@pytest.fixture(scope="function")
def hsr_world_copy(_hsr_world_setup):
    return deepcopy(_hsr_world_setup)


@pytest.fixture(scope="session")
def _garmi_world_setup():
    if Garmi is None:
        pytest.skip("GARMI semantic annotation not installed")
    try:
        return world_with_urdf_factory(Garmi)
    except ParsingError as error:
        pytest.skip(f"GARMI URDF not available: {error}")


@pytest.fixture(scope="session")
def _walker_s2_world_setup():
    if not WalkerS2.is_description_installed():
        pytest.skip("Walker S2 description not installed")
    return world_with_urdf_factory(WalkerS2)


@pytest.fixture(scope="function")
def walker_s2_world_copy(_walker_s2_world_setup):
    return deepcopy(_walker_s2_world_setup)


@pytest.fixture(scope="session")
def tracy_world():
    if not Tracy.is_description_installed():
        pytest.skip("Tracy not installed")
    tracy_parser = URDFParser.from_file(file_path=Tracy.get_ros_file_path())
    world_with_tracy = tracy_parser.create_world()
    Tracy.from_world(world=world_with_tracy)
    return world_with_tracy


@pytest.fixture()
def tracy_arm_pose() -> dict[TracyJoint, float]:
    """
    :return: An elbow-up pose of Tracy's right arm, away from its singularities.
    """
    return {
        TracyJoint.RIGHT_SHOULDER_PAN: 0.0,
        TracyJoint.RIGHT_SHOULDER_LIFT: -np.pi / 2,
        TracyJoint.RIGHT_ELBOW: np.pi / 2,
        TracyJoint.RIGHT_WRIST_1: -np.pi / 2,
        TracyJoint.RIGHT_WRIST_2: -np.pi / 2,
        TracyJoint.RIGHT_WRIST_3: 0.0,
    }


@pytest.fixture()
def tracy_world_copy(tracy_world: World) -> World:
    """
    :return: A copy of Tracy's world that a test may move the robot in.
    """
    return deepcopy(tracy_world)


@pytest.fixture(scope="session")
def daisy_world():
    if not DAiSy.is_description_installed():
        pytest.skip("DAiSy not installed")
    try:
        daisy_parser = URDFParser.from_file(file_path=DAiSy.get_ros_file_path())
        world_with_daisy = daisy_parser.create_world()
        DAiSy.from_world(world=world_with_daisy)
    except Exception:
        pytest.skip(
            "DAiSy URDF could not be parsed (missing dependency or body mismatch)"
        )
    return world_with_daisy


@pytest.fixture(scope="function")
def daisy_world_copy(daisy_world):
    return deepcopy(daisy_world)


@pytest.fixture(scope="session")
def _stretch_world_setup():
    return world_with_urdf_factory(Stretch)


@pytest.fixture(scope="function")
def stretch_world_copy(_stretch_world_setup):
    return deepcopy(_stretch_world_setup)


@pytest.fixture(scope="session")
def _tiago_world_setup():
    return world_with_urdf_factory(Tiago)


@pytest.fixture(scope="session")
def _apartment_world_setup():
    """
    :return: The apartment with a floor, a milk carton, a cereal box and a spoon in a drawer.
    """
    apartment_world = URDFParser.from_file(
        file_path="package://iai_apartment/urdf/apartment.urdf"
    ).create_world()
    milk_world = STLParser(
        file_path="package://iai_objects/objects/milk.stl"
    ).create_world()
    cereal_world = STLParser(
        file_path="package://iai_objects/objects/breakfast_cereal.stl"
    ).create_world()
    spoon_world = STLParser(
        file_path="package://iai_objects/objects/spoon.stl"
    ).create_world()

    apartment_world.merge_world_at_pose(
        other=milk_world,
        pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=2.37, y=2, z=1.05, reference_frame=apartment_world.root
        ),
    )
    apartment_world.merge_world_at_pose(
        other=cereal_world,
        pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=2.37, y=2.5, z=1.05, reference_frame=apartment_world.root
        ),
    )
    apartment_world.merge_world(
        other=spoon_world,
        root_connection=FixedConnection(
            parent=apartment_world.get_body_by_name(name="cabinet10_drawer_top"),
            child=spoon_world.root,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=-0.05, y=-0.05, z=-0.02
            ),
        ),
    )

    with apartment_world.modify_world():
        footprint = (
            SemanticEnvironmentAnnotation(
                root=apartment_world.root, _world=apartment_world
            )
            .bounding_box_collection_at_origin(
                origin=HomogeneousTransformationMatrix3Dimensional(
                    reference_frame=apartment_world.root
                )
            )
            .bounding_box()
        )
        Floor.create_with_new_body_in_world(
            name="apartment_floor",
            world=apartment_world,
            scale=Scale(x=footprint.depth, y=footprint.width, z=0.01),
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=float(footprint.center.x),
                y=float(footprint.center.y),
                z=-0.01 / 2,
                reference_frame=apartment_world.root,
            ),
        )

        apartment_world.add_semantic_annotations(
            semantic_annotations=[
                Milk(root=apartment_world.get_body_by_name(name="milk.stl")),
                Spoon(root=apartment_world.get_body_by_name(name="spoon.stl")),
            ]
        )
        apartment_world.add_semantic_annotation_recursively(
            semantic_annotation=Drawer(
                root=apartment_world.get_body_by_name(name="cabinet10_drawer_top"),
                handle=Handle(
                    root=apartment_world.get_body_by_name(name="handle_cab10_t")
                ),
            )
        )

    return apartment_world


@pytest.fixture(scope="session")
def _elevator_world_setup():
    """
    Build, once per session, a world with an elevator and its door, which other fixtures
    copy before use.
    """
    world = World()

    with world.modify_world():
        world.add_body(body=Body(name=PrefixedName(name="root")))

        wall_thickness = 0.05
        scale = Scale(x=2, y=2, z=2)
        name = PrefixedName(name="elevator")
        elevator = Elevator.get_annotation_specification(
            name="Elevator",
            root_specification=Elevator.get_default_root_kinematic_structure_entity_specification(
                scale=Scale(x=2, y=2, z=2), wall_thickness=0.05
            ),
            parent_connection_specification=ScrewAxisConnectionSpecification(
                screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                    axis=Vector3Dimensional.Z()
                ),
                dof_limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                    maximum_speed=1.0
                ),
            ),
        ).spawn(world=world)

        door_scale = Scale(x=wall_thickness, y=scale.y / 2, z=scale.z)
        door_travel = door_scale.y
        for i, door_y in enumerate((-scale.y / 4, scale.y / 4)):
            door = Door.create_with_new_body_in_world(
                name=f"{name.name}_door{i}",
                world=world,
                world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_point_rotation_matrix(
                    point=Point3Dimensional(-scale.x / 2, door_y, 0),
                    reference_frame=world.root,
                ),
                parent_connection_specification=ScrewAxisConnectionSpecification(
                    screw_axis=ScrewAxisConnection.create_prismatic_screw_axis(
                        axis=Vector3Dimensional.Y() * ((-1) ** (i + 1))
                    ),
                    dof_limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                        lower_position=0.0, upper_position=door_travel
                    ),
                ),
                scale=door_scale,
            )
            elevator.add(part=door)

        world.add_semantic_annotation(semantic_annotation=elevator)
    return world


@pytest.fixture(scope="function")
def apartment_world_copy(_apartment_world_setup):
    result = deepcopy(_apartment_world_setup)
    return result


@pytest.fixture(scope="function")
def apartment_world_pr2_copy_with_context(_apartment_world_setup, _pr2_world_setup):
    result = deepcopy(_apartment_world_setup)
    pr2_copy = deepcopy(_pr2_world_setup)
    result.merge_world(other=pr2_copy)
    return (
        result,
        result.get_semantic_annotations_by_type(semantic_annotation_type=AbstractRobot)[
            0
        ],
        robot_extensions(
            result.get_semantic_annotations_by_type(
                semantic_annotation_type=AbstractRobot
            )[0]
        ),
    )


@pytest.fixture(scope="session")
def _simple_apartment_setup():
    """
    :return: A world of two boxes surrounded by four walls.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)

        box = Body(
            name=PrefixedName(name="box"),
            collision=ShapeCollection(shapes=[Box(scale=Scale(x=1, y=1, z=0.95))]),
            visual=ShapeCollection(shapes=[Box(scale=Scale(x=1, y=1, z=0.95))]),
        )

        box_2 = Body(
            name=PrefixedName(name="box_2"),
            collision=ShapeCollection(shapes=[Box(scale=Scale(x=1, y=1, z=0.95))]),
            visual=ShapeCollection(shapes=[Box(scale=Scale(x=1, y=1, z=0.95))]),
        )

        box_1_connection = FixedConnection(
            parent=world.root,
            child=box,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=2, y=0, z=0.375, reference_frame=world.root
            ),
        )
        box_2_connection = FixedConnection(
            parent=root,
            child=box_2,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=-2, y=0, z=0.375
            ),
        )

        wall1 = Body(
            name=PrefixedName(name="wall_1"),
            collision=ShapeCollection(shapes=[Box(scale=Scale(x=8, y=0.1, z=2))]),
            visual=ShapeCollection(shapes=[Box(scale=Scale(x=8, y=0.1, z=2))]),
        )
        wall2 = Body(
            name=PrefixedName(name="wall_2"),
            collision=ShapeCollection(shapes=[Box(scale=Scale(x=8, y=0.1, z=2))]),
            visual=ShapeCollection(shapes=[Box(scale=Scale(x=8, y=0.1, z=2))]),
        )
        wall3 = Body(
            name=PrefixedName(name="wall_3"),
            collision=ShapeCollection(shapes=[Box(scale=Scale(x=8, y=0.1, z=2))]),
            visual=ShapeCollection(shapes=[Box(scale=Scale(x=8, y=0.1, z=2))]),
        )
        wall4 = Body(
            name=PrefixedName(name="wall_4"),
            collision=ShapeCollection(shapes=[Box(scale=Scale(x=8, y=0.1, z=2))]),
            visual=ShapeCollection(shapes=[Box(scale=Scale(x=8, y=0.1, z=2))]),
        )

        wall_1_connection = FixedConnection(
            parent=root,
            child=wall1,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=0, y=-4, z=1
            ),
        )
        wall_2_connection = FixedConnection(
            parent=root,
            child=wall2,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=0, y=4, z=1
            ),
        )
        wall_3_connection = FixedConnection(
            parent=root,
            child=wall3,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=-4, y=0, z=1, yaw=np.pi / 2
            ),
        )
        wall_4_connection = FixedConnection(
            parent=root,
            child=wall4,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=4, y=0, z=1, yaw=np.pi / 2
            ),
        )

        world.add_connection(connection=box_1_connection)
        world.add_connection(connection=box_2_connection)
        world.add_connection(connection=wall_1_connection)
        world.add_connection(connection=wall_2_connection)
        world.add_connection(connection=wall_3_connection)
        world.add_connection(connection=wall_4_connection)

    milk_world = STLParser(
        file_path="package://iai_objects/objects/milk.stl"
    ).create_world()
    world.merge_world_at_pose(
        other=milk_world,
        pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=-1.7, y=0, z=1.02, yaw=np.pi
        ),
    )
    return world


@pytest.fixture(scope="session")
def kitchen_world():
    """
    :return: The small IAI kitchen.
    """
    path = "package://iai_kitchen/urdf_obj/kitchen-small.urdf"
    parser = URDFParser.from_file(file_path=path)
    world = parser.create_world()
    world.validate()
    return world


@pytest.fixture(scope="session")
def building_floor():
    world = World.create_with_root_body(root_body_name="root")
    BuildingFloor().spawn(world=world, name="building_floor")
    return world


@pytest.fixture(scope="session")
def multi_story_building(_elevator_world_setup):
    elevator_copy = deepcopy(_elevator_world_setup)
    world = World.create_with_root_body(root_body_name="root")
    BuildingFloor().spawn(world=world, name="floor_1")
    BuildingFloor().spawn(
        world=world,
        name="floor_2",
        parent_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0, y=0, z=3
        ),
    )
    world.merge_world(
        other=elevator_copy,
        root_connection=FixedConnection(
            parent=world.root,
            child=elevator_copy.root,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=-5, y=0, z=1, yaw=np.pi
            ),
        ),
    )

    def add_level(level_type: type[Level], name: str, center_height: float) -> None:
        """
        Add a region spanning one storey and annotate it as that level.

        :param level_type: The annotation the region is given.
        :param name: The region's name.
        :param center_height: Height of the region's center above the world root.
        """
        region = Region(
            name=PrefixedName(name=name),
            area=ShapeCollection(shapes=[Box(scale=Scale(x=8, y=8, z=3))]),
        )
        world.add_connection(
            connection=FixedConnection(
                parent=world.root,
                child=region,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=0, y=0, z=center_height
                ),
            )
        )
        world.add_semantic_annotation(semantic_annotation=level_type(root=region))

    with world.modify_world():
        add_level(GroundFloor, "Ground Floor", 1.5)
        add_level(FirstFloor, "First Floor", 4.5)
    return world


@pytest.fixture(scope="session")
def apartment_meshes():
    """
    Skip tests that need the visual meshes of the ``iai_apartment`` package.
    """
    try:
        walls_mesh = ApartmentEnvironment.mesh_path(mesh_file_name="walls.dae")
    except ParsingError as error:
        pytest.skip(f"apartment meshes not available: {error}")
    if not os.path.isfile(walls_mesh):
        pytest.skip(f"apartment meshes not available: {walls_mesh} is missing")


@pytest.fixture(scope="session")
def apartment_environment_world(apartment_meshes):
    """
    A world holding nothing but the apartment of :class:`ApartmentEnvironment`.
    """
    return ApartmentEnvironment().create_world()


@pytest.fixture(scope="session")
def pr2_apartment_world(_pr2_world_setup, _apartment_world_setup):
    """
    Builds this tree:
    map -> odom_combined -> pr2 urdf tree
        -> apartment urdf
    """
    pr2_copy = deepcopy(_pr2_world_setup)
    apartment_copy = deepcopy(_apartment_world_setup)

    pr2_copy.merge_world(other=apartment_copy)
    pr2_copy.get_body_by_name(
        name="base_footprint"
    ).parent_connection.origin = (
        HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1.3, y=2, z=0)
    )
    return pr2_copy


@pytest.fixture(scope="session")
def simple_pr2_world_setup(_pr2_world_setup, _simple_apartment_setup):
    apartment_world = deepcopy(_simple_apartment_setup)
    pr2_copy = deepcopy(_pr2_world_setup)
    pr2_copy.merge_world(other=apartment_world)
    robot_view = pr2_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=PR2
    )[0]
    return (
        pr2_copy,
        robot_view,
        robot_extensions(robot_view),
    )


@pytest.fixture(scope="session")
def hsr_apartment_world(_hsr_world_setup, _apartment_world_setup):
    apartment_copy = deepcopy(_apartment_world_setup)
    hsr_copy = deepcopy(_hsr_world_setup)
    robot_view = hsr_copy.get_semantic_annotations_by_type(
        semantic_annotation_type=HSRB
    )[0]

    apartment_copy.merge_world_at_pose(
        other=hsr_copy,
        pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1.5, y=2, z=0),
    )

    return (
        apartment_copy,
        robot_view,
        robot_extensions(robot_view),
    )


@pytest.fixture(scope="session")
def stretch_apartment_world(_stretch_world_setup, _apartment_world_setup):
    apartment_copy = deepcopy(_apartment_world_setup)
    stretch_copy = deepcopy(_stretch_world_setup)

    apartment_copy.merge_world_at_pose(
        other=stretch_copy,
        pose=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(x=1.5, y=2, z=0),
    )

    return apartment_copy


@pytest.fixture(scope="session")
def tiago_apartment_world(_tiago_world_setup, _apartment_world_setup):
    apartment_copy = deepcopy(_apartment_world_setup)
    tiago_copy = deepcopy(_tiago_world_setup)
    apartment_copy.merge_world(other=tiago_copy)

    return apartment_copy, Tiago.from_world(world=apartment_copy)


###############################
######## World with reset #####
###############################


@pytest.fixture
def pr2_world_state_reset(_pr2_world_setup):
    world = deepcopy(_pr2_world_setup)
    state = world.state._data.copy()
    yield world
    world.state._data[:] = state


@pytest.fixture
def pr2_apartment_state_reset(pr2_apartment_world):
    world = deepcopy(pr2_apartment_world)
    state = deepcopy(world.state._data)
    yield world
    world.state._data = state


###############################
######### Utils ###############
###############################


@dataclass(kw_only=True)
class RosPublishers:
    """
    Keeps the ros publishers a test started and stops them when the test ends.

    A publisher stays registered on the world it publishes, so one that is left running
    on a world outliving the test publishes on a node that is already destroyed.
    """

    started: list[Callback] = field(default_factory=list)
    """
    The publishers started so far, in the order they were started.
    """

    def adopt(self, *, publisher: CallbackT) -> CallbackT:
        """
        :param publisher: The publisher whose lifetime ends with the test.
        :return: the publisher itself, so it can be adopted where it is created.
        """
        self.started.append(publisher)
        return publisher

    def stop_all(self) -> None:
        """
        Stop every adopted publisher, latest first.
        """
        for publisher in reversed(self.started):
            publisher.stop()
        self.started.clear()


@pytest.fixture(scope="function")
def ros_publishers():
    """
    Hands out the owner of every publisher a test starts on a world it shares with other
    tests.
    """
    publishers = RosPublishers()
    yield publishers
    publishers.stop_all()


@pytest.fixture(scope="function")
def init_background_node():
    """
    Gives a test the global Giskard ros node.

    ..warning::
        This fixture drives the same global ros context as :func:`rclpy_node`, so the
        two cannot be used together.
    """
    if background_node is None:
        pytest.skip("ROS not installed")

    background_node.init_node("giskard")

    try:
        yield None
    finally:
        # Cleanly reset TF and shutdown ROS2 node/executor
        background_node.shutdown()


@pytest.fixture(scope="function")
def rclpy_node():
    """
    You can use this fixture if you want to use the marker visualizer of semDT and need
    a ros node.

    ..warning::
        This fixture can not be used in multiple tests at once
    """
    if not rclpy_installed():
        pytest.skip("ROS not installed")
    import rclpy
    from rclpy.executors import SingleThreadedExecutor

    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node("test_node")

    executor = SingleThreadedExecutor()
    executor.add_node(node)

    thread = threading.Thread(target=executor.spin, daemon=True, name="rclpy-executor")
    thread.start()
    time.sleep(0.1)
    try:
        yield node
    finally:
        # Stop executor cleanly and wait for the thread to exit
        executor.shutdown()
        thread.join(timeout=2.0)

        # Remove the node from the executor and destroy it
        # (executor.shutdown() takes care of spinning; add_node is safe to keep as-is)
        node.destroy_node()

        # Shut down the ROS client library
        rclpy.shutdown()


@pytest.fixture(scope="session")
def kitchen_environment_fixture():
    world = World()
    all_elements_connections = []
    root = Body(name=PrefixedName(name="root"))

    with world.modify_world():
        world.add_kinematic_structure_entity(kinematic_structure_entity=root)
        fruit_table = Table.create_with_new_body_in_world(
            world=world,
            name="fruit_table",
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1, y=1, z=0
            ),
            scale=Scale(x=2, y=2, z=1),
        )

        vegetable_table = Table.create_with_new_body_in_world(
            world=world,
            name="vegetable_table",
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1, y=1, z=2
            ),
            scale=Scale(x=2, y=2, z=1),
        )

        empty_table = Table.create_with_new_body_in_world(
            world=world,
            name="empty_table",
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1, y=1, z=4
            ),
            scale=Scale(x=2, y=2, z=1),
        )

        empty_table2 = Table.create_with_new_body_in_world(
            world=world,
            name="empty_table2",
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1, y=1, z=6
            ),
            scale=Scale(x=2, y=2, z=1),
        )

        apple = Apple.create_with_new_body_in_world(
            world=world,
            name="apple",
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1, y=1, z=0.55
            ),
            scale=Scale(x=0.10, y=0.10, z=0.10),
        )
        for color in apple.bodies[0].visual.shapes:
            color.color = NamedColor.RED.color

        orange = Orange.create_with_new_body_in_world(
            world=world,
            name="orange",
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1, y=0.5, z=0.55
            ),
            scale=Scale(x=0.10, y=0.10, z=0.10),
        )
        for color in orange.bodies[0].visual.shapes:
            color.color = NamedColor.ORANGE.color

        banana1 = Banana.create_with_new_body_in_world(
            world=world,
            name="banana1",
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1, y=0.6, z=0.75
            ),
            scale=Scale(x=0.10, y=0.10, z=0.60),
        )
        for color in banana1.bodies[0].visual.shapes:
            color.color = NamedColor.YELLOW.color

        carrot = Carrot.create_with_new_body_in_world(
            world=world,
            name="carrot",
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1, y=1, z=2.6
            ),
            scale=Scale(x=0.05, y=0.05, z=0.20),
        )
        for color in carrot.bodies[0].visual.shapes:
            color.color = NamedColor.ORANGE.color

        lettuce = Lettuce.create_with_new_body_in_world(
            world=world,
            name="lettuce",
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=1, y=1.5, z=2.55
            ),
            scale=Scale(x=0.15, y=0.15, z=0.10),
        )
        for color in lettuce.bodies[0].visual.shapes:
            color.color = NamedColor.GREEN.color

        banana = Banana.create_with_new_body_in_world(
            world=world,
            name="banana",
            world_root_T_self=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=10, y=10, z=10
            ),
            scale=Scale(x=0.20, y=0.05, z=0.05),
        )
        for color in banana.bodies[0].visual.shapes:
            color.color = NamedColor.YELLOW.color

    fake_robot = Cylinder(width=0.45, height=1.5)
    shape_geometry = ShapeCollection(shapes=[fake_robot])
    fake_robot_body = Body(
        name=PrefixedName(name="base_link_body"),
        collision=shape_geometry,
        visual=shape_geometry,
    )

    root_C_fake_robot = FixedConnection(
        parent=root,
        child=fake_robot_body,
        parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(),
    )
    all_elements_connections.append(root_C_fake_robot)

    with world.modify_world():
        for conn in all_elements_connections:
            world.add_connection(connection=conn)

    return world
