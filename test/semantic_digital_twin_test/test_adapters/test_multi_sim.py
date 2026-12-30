"""
Tests of the MuJoCo multi-sim adapter: building MuJoCo worlds and simulating them.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from dataclasses import dataclass
from datetime import timedelta

import mujoco
import numpy
import pytest
import trimesh
from physics_simulators.base_simulator import SimulatorState
from physics_simulators.mujoco_simulator import MujocoSimulator
from PIL import Image
from semantic_digital_twin.adapters.mesh import STLParser
from semantic_digital_twin.adapters.mjcf import MJCFParser
from semantic_digital_twin.adapters.multi_sim import (
    ContactCategories,
    MujocoActuator,
    MujocoBuilder,
    MujocoContactDimensionality,
    MujocoGeom,
    MujocoLight,
    MujocoSim,
    MujocoSynchronizer,
)
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import ParsingError, SimulationNotStartedError
from semantic_digital_twin.testing import StateChangeCounter
from semantic_digital_twin.robots.hsrb import HSRB
from semantic_digital_twin.robots.tracy import Tracy
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Vector3Dimensional,
    Pose3Dimensional,
    ScrewAxis,
)
from semantic_digital_twin.semantic_annotations.semantic_annotations import Milk
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.contact import ContactParameters
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedom,
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.geometry import (
    Box,
    Cylinder,
    Mesh,
    MeshFileFormat,
    Scale,
    Texture,
)
from krrood_image.color import Color
from semantic_digital_twin.world_description.inertial_properties import Inertial
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import (
    Actuator,
    Body,
    GravityCompensation,
    Region,
)
from trimesh.visual.material import SimpleMaterial

mjcf_dir = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "..",
    "semantic_digital_twin",
    "resources",
    "mjcf",
)

logger = logging.getLogger(__name__)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
if not logger.handlers:
    logger.addHandler(handler)
logger.setLevel(logging.DEBUG)

headless = os.environ.get("CI", "false").lower() == "true"
only_run_test_in_CI = os.environ.get("CI", "false").lower() == "false"

pytestmark = pytest.mark.skipif(
    only_run_test_in_CI,
    reason="Only run test in CI or multisim could not be imported.",
)

TEST_URDF_1 = "package://iai_objects/urdf/simple_two_arm_robot.urdf"
TEST_URDF_2 = HSRB.get_ros_file_path()
TEST_URDF_TRACY = Tracy.get_ros_file_path()
TEST_MJCF_1 = os.path.normpath(os.path.join(mjcf_dir, "mjx_single_cube_no_mesh.xml"))
TEST_MJCF_2 = os.path.normpath(os.path.join(mjcf_dir, "jeroen_cups.xml"))
STEP_SIZE = 1e-3


def stop_multisim_if_running(multi_sim: MujocoSim) -> None:
    simulator = getattr(multi_sim, "simulator", None)
    if simulator is None:
        return
    if getattr(simulator, "state", None) is SimulatorState.STOPPED:
        return
    multi_sim.stop_simulation()


@pytest.fixture
def test_urdf_1_world():
    return URDFParser.from_file(file_path=TEST_URDF_1).create_world()


@pytest.fixture
def test_mjcf_1_world():
    return MJCFParser(file_path=TEST_MJCF_1).create_world()


@pytest.fixture
def test_mjcf_2_world():
    return MJCFParser(file_path=TEST_MJCF_2).create_world()


def test_every_simulation_saves_its_world_to_a_file_of_its_own(tmp_path):
    """
    Simulations built at the same time, e.g. by parallel test workers, never overwrite
    each other's scene, and a temporary scene goes away with its simulation.
    """
    first = MujocoSim(world=World(), headless=True)
    second = MujocoSim(world=World(), headless=True)
    chosen = MujocoSim(world=World(), headless=True, file_path=tmp_path / "chosen.xml")

    assert first.file_path != second.file_path
    assert first.file_path.is_file() and second.file_path.is_file()
    assert chosen.file_path == tmp_path / "chosen.xml"
    assert chosen.file_path.is_file()

    first_scene_directory = first.file_path.parent
    first._scene_directory.cleanup()
    assert not first_scene_directory.exists()


def test_empty_multi_sim_in_5s():
    world = World()
    multi_sim = MujocoSim(world=world, headless=headless)

    try:
        assert isinstance(multi_sim.simulator, MujocoSimulator)
        assert multi_sim.simulator.file_path == str(multi_sim.file_path)
        assert multi_sim.simulator.headless is headless
        assert multi_sim.simulator.step_size == STEP_SIZE

        multi_sim.start_simulation()
        start_time = time.time()
        time.sleep(5.0)
        multi_sim.stop_simulation()

        assert time.time() - start_time >= 5.0
    finally:
        stop_multisim_if_running(multi_sim)


def test_world_multi_sim_in_5s(test_urdf_1_world):
    multi_sim = MujocoSim(world=test_urdf_1_world, headless=headless)

    try:
        assert isinstance(multi_sim.simulator, MujocoSimulator)
        assert multi_sim.simulator.file_path == str(multi_sim.file_path)
        assert multi_sim.simulator.headless is headless
        assert multi_sim.simulator.step_size == STEP_SIZE

        multi_sim.start_simulation()
        start_time = time.time()
        time.sleep(5.0)
        multi_sim.stop_simulation()

        assert time.time() - start_time >= 5.0
    finally:
        stop_multisim_if_running(multi_sim)


def test_apartment_multi_sim_in_5s():
    try:
        test_urdf_2_world = URDFParser.from_file(file_path=TEST_URDF_2).create_world()
    except ParsingError:
        pytest.skip("Skipping HSRB krrood_test due to URDF parsing error.")

    multi_sim = MujocoSim(world=test_urdf_2_world, headless=headless)

    try:
        assert isinstance(multi_sim.simulator, MujocoSimulator)
        assert multi_sim.simulator.file_path == str(multi_sim.file_path)
        assert multi_sim.simulator.headless is headless
        assert multi_sim.simulator.step_size == STEP_SIZE

        multi_sim.start_simulation()
        start_time = time.time()
        time.sleep(5.0)
        multi_sim.stop_simulation()

        assert time.time() - start_time >= 5.0
    finally:
        stop_multisim_if_running(multi_sim)


def test_world_multi_sim_with_change(test_urdf_1_world):
    multi_sim = MujocoSim(world=test_urdf_1_world, headless=headless)

    try:
        assert isinstance(multi_sim.simulator, MujocoSimulator)
        assert multi_sim.simulator.file_path == str(multi_sim.file_path)
        assert multi_sim.simulator.headless is headless
        assert multi_sim.simulator.step_size == STEP_SIZE

        multi_sim.start_simulation()
        time.sleep(1.0)

        start_time = time.time()

        new_body = Body(name=PrefixedName(name="test_body"))
        box_origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0.2, y=0.4, z=3.0, roll=0, pitch=0.5, yaw=0, reference_frame=new_body
        )
        box = Box(
            origin=box_origin,
            scale=Scale(x=1.0, y=1.5, z=0.5),
            color=Color.from_red_green_blue(red=1.0, green=0.0, blue=0.0, opacity=1.0),
        )
        new_body.collision = ShapeCollection(shapes=[box], reference_frame=new_body)

        logger.debug(f"Time before adding new body: {time.time() - start_time}s")
        with test_urdf_1_world.modify_world():
            test_urdf_1_world.add_connection(
                connection=Connection6DoF.create_with_dofs(
                    world=test_urdf_1_world,
                    parent=test_urdf_1_world.root,
                    child=new_body,
                )
            )
        logger.debug(f"Time after adding new body: {time.time() - start_time}s")

        assert new_body.name.name in multi_sim.simulator.get_all_body_names().result

        time.sleep(0.5)

        region = Region(name=PrefixedName(name="test_region"))
        region_box = Box(
            scale=Scale(x=0.1, y=0.5, z=0.2),
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                reference_frame=region
            ),
            color=Color.from_red_green_blue(red=0.0, green=1.0, blue=0.0, opacity=0.8),
        )
        region.area = ShapeCollection(shapes=[region_box], reference_frame=region)

        logger.debug(f"Time before add adding region: {time.time() - start_time}s")
        with test_urdf_1_world.modify_world():
            test_urdf_1_world.add_connection(
                connection=FixedConnection(
                    parent=test_urdf_1_world.root,
                    child=region,
                    parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        z=0.5
                    ),
                )
            )
        logger.debug(f"Time after add adding region: {time.time() - start_time}s")

        assert region.name.name in multi_sim.simulator.get_all_body_names().result

        time.sleep(0.5)

        T_const = 0.1
        kp = 100
        kv = 10
        actuator = Actuator()
        dof = test_urdf_1_world.get_degree_of_freedom_by_name(name="r_joint_1")
        actuator.add_dof(dof=dof)
        actuator.add_simulator_property(
            simulator_property=MujocoActuator(
                dynamics_type=mujoco.mjtDyn.mjDYN_NONE,
                dynamics_parameters=[T_const] + [0.0] * 9,
                gain_type=mujoco.mjtGain.mjGAIN_FIXED,
                gain_parameters=[kp] + [0.0] * 9,
                bias_type=mujoco.mjtBias.mjBIAS_AFFINE,
                bias_parameters=[0, -kp, -kv] + [0.0] * 7,
            )
        )

        logger.debug(f"Time before adding new actuator: {time.time() - start_time}s")
        with test_urdf_1_world.modify_world():
            test_urdf_1_world.add_actuator(actuator=actuator)
        logger.debug(f"Time after adding new actuator: {time.time() - start_time}s")

        assert actuator.name.name in multi_sim.simulator.get_all_actuator_names().result

        time.sleep(4.0)
        multi_sim.stop_simulation()
    finally:
        stop_multisim_if_running(multi_sim)


def test_multi_sim_in_5s(test_mjcf_1_world):
    multi_sim = MujocoSim(
        world=test_mjcf_1_world,
        headless=headless,
        step_size=STEP_SIZE,
    )

    try:
        assert isinstance(multi_sim.simulator, MujocoSimulator)
        assert multi_sim.simulator.headless is headless
        assert multi_sim.simulator.step_size == STEP_SIZE

        multi_sim.start_simulation()
        start_time = time.time()
        time.sleep(5.0)
        multi_sim.stop_simulation()

        assert time.time() - start_time >= 5.0
    finally:
        stop_multisim_if_running(multi_sim)


def test_mesh_scale_and_equality(test_mjcf_2_world):
    multi_sim = MujocoSim(
        world=test_mjcf_2_world,
        headless=headless,
        step_size=STEP_SIZE,
    )

    try:
        assert isinstance(multi_sim.simulator, MujocoSimulator)
        assert multi_sim.simulator.headless is headless
        assert multi_sim.simulator.step_size == STEP_SIZE

        multi_sim.start_simulation()
        start_time = time.time()
        time.sleep(5.0)
        multi_sim.stop_simulation()

        assert time.time() - start_time >= 5.0
    finally:
        stop_multisim_if_running(multi_sim)


def _write_textured_tetrahedron(directory, texture_color) -> str:
    """
    Writes a minimal textured OBJ+MTL+PNG mesh (a tetrahedron, so its convex hull is
    non-degenerate) into ``directory``, textured with a solid ``texture_color``, and
    returns the OBJ file's path.

    Always named "tetra.obj"/"tetra.mtl"/"wood.png", so callers writing into different
    directories can reproduce a texture basename collision between them.
    """
    directory.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4), color=texture_color).save(directory / "wood.png")
    (directory / "tetra.mtl").write_text("newmtl wood\nmap_Kd wood.png\n")
    mesh_file = directory / "tetra.obj"
    mesh_file.write_text(
        "mtllib tetra.mtl\n"
        "o tetra\n"
        "v 0.0 0.0 0.0\n"
        "v 1.0 0.0 0.0\n"
        "v 0.0 1.0 0.0\n"
        "v 0.0 0.0 1.0\n"
        "vt 0.0 0.0\n"
        "vt 1.0 0.0\n"
        "vt 0.0 1.0\n"
        "vt 0.5 0.5\n"
        "usemtl wood\n"
        "f 1/1 2/2 3/3\n"
        "f 1/1 2/2 4/4\n"
        "f 1/1 3/3 4/4\n"
        "f 2/2 3/3 4/4\n"
    )
    return str(mesh_file)


def _build_world_with_two_textured_bodies(
    tmp_path, mesh_file_a: str, mesh_file_b: str
) -> MujocoBuilder:
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        for name, mesh_file in [("quad_0", mesh_file_a), ("quad_1", mesh_file_b)]:
            mesh_shape = Mesh(filename=mesh_file, scale=Scale(x=1, y=1, z=1))
            body = Body(
                name=PrefixedName(name=name),
                visual=ShapeCollection(shapes=[mesh_shape]),
                collision=ShapeCollection(shapes=[mesh_shape]),
            )
            world.add_kinematic_structure_entity(kinematic_structure_entity=body)
            world.add_connection(connection=FixedConnection(parent=root, child=body))

    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))
    return builder


def test_builder_assigns_material_to_every_geom_sharing_a_texture(tmp_path):
    """
    Regression test: MujocoBuilder._parse_geom used to return early - without ever setting
    geom_props["material"] - whenever a geom's texture was already registered by an earlier
    geom. Since most textures in a scene are shared across many geoms (a real RoboCasa
    kitchen reuses a handful of textures across ~90 meshes), this meant only the first geom
    to use a given texture ever got a material; every later reuse silently rendered with
    MuJoCo's default (untextured, gray) material instead.
    """
    mesh_file = _write_textured_tetrahedron(tmp_path, texture_color=(120, 60, 20))

    builder = _build_world_with_two_textured_bodies(tmp_path, mesh_file, mesh_file)

    materials = {
        body.name: geom.material for body in builder.spec.bodies for geom in body.geoms
    }
    assert materials["quad_0"] == materials["quad_1"]
    assert materials["quad_0"] != ""


def test_builder_does_not_confuse_different_textures_sharing_a_basename(tmp_path):
    """
    Regression test: RoboCasa's asset pipeline reuses generic texture basenames (e.g.
    "T_BC001.png") across many unrelated fixtures' own distinct texture files - a real
    kitchen had 14 different fixtures (sink, stove, fridge, dishwasher, ...) all using a
    texture file named exactly "T_BC001.png" in their own directories. Deduplicating by
    basename alone collapsed all of them onto whichever fixture's texture was registered
    first, so most fixtures rendered with the wrong (borrowed) texture image instead of
    their own.
    """
    mesh_file_a = _write_textured_tetrahedron(
        tmp_path / "fixture_a", texture_color=(200, 0, 0)
    )
    mesh_file_b = _write_textured_tetrahedron(
        tmp_path / "fixture_b", texture_color=(0, 200, 0)
    )

    builder = _build_world_with_two_textured_bodies(tmp_path, mesh_file_a, mesh_file_b)

    materials = {
        body.name: geom.material for body in builder.spec.bodies for geom in body.geoms
    }
    assert materials["quad_0"] != materials["quad_1"]
    texture_files = {texture.name: texture.file for texture in builder.spec.textures}
    assert len(texture_files) == 2


def test_builder_writes_a_light_attached_to_a_body(tmp_path):
    """
    Regression test: MujocoBuilder had no handling for MujocoLight additional properties at
    all, so a world's lights were silently dropped when built into a MuJoCo scene - every
    recorded/simulated world fell back to MuJoCo's minimal default camera headlight instead
    of the scene's own intended lighting.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        root.add_simulator_property(
            simulator_property=MujocoLight(
                name="overview_light",
                body=root,
                directional=True,
                position=[2.0, -2.0, 2.0],
                direction=[0.0, 0.0, -1.0],
                ambient=[0.3, 0.3, 0.3],
                diffuse=[0.5, 0.5, 0.5],
                specular=[0.3, 0.3, 0.3],
            )
        )

    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))

    [light] = [light for body in builder.spec.bodies for light in body.lights]
    assert light.name == "overview_light"
    assert list(light.pos) == pytest.approx([2.0, -2.0, 2.0])
    assert list(light.ambient) == pytest.approx([0.3, 0.3, 0.3])
    assert list(light.diffuse) == pytest.approx([0.5, 0.5, 0.5])


def test_builder_assigns_material_to_a_textured_primitive_shape(tmp_path):
    """
    Regression test: Box/Sphere/Cylinder shapes never carried any texture reference, only a
    flat Color - RoboCasa's countertops and cabinet doors are actual MJCF box geoms with a
    material referencing a marble/wood texture, so this whole texture reference was silently
    discarded on every round-trip and they rendered flat-colored instead of textured.
    """
    texture_directory = tmp_path / "textures"
    texture_directory.mkdir()
    texture_file = texture_directory / "marble.png"
    Image.new("RGB", (4, 4), color=(200, 200, 200)).save(texture_file)

    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        box_shape = Box(
            scale=Scale(x=1, y=1, z=1),
            texture=Texture(
                file_path=str(texture_file), repeat=(3.0, 3.0), uniform=True
            ),
        )
        counter = Body(
            name=PrefixedName(name="counter"),
            visual=ShapeCollection(shapes=[box_shape]),
            collision=ShapeCollection(shapes=[box_shape]),
        )
        world.add_kinematic_structure_entity(kinematic_structure_entity=counter)
        world.add_connection(connection=FixedConnection(parent=root, child=counter))

    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))

    [geom] = [
        geom
        for body in builder.spec.bodies
        for geom in body.geoms
        if body.name == "counter"
    ]
    assert geom.material != ""
    [material] = [
        material
        for material in builder.spec.materials
        if material.name == geom.material
    ]
    assert list(material.texrepeat) == pytest.approx([3.0, 3.0])
    assert bool(material.texuniform) is True
    texture_name = material.textures[0]
    assert texture_name != ""
    [texture] = [
        texture for texture in builder.spec.textures if texture.name == texture_name
    ]
    assert texture.file == str(texture_file)


def test_builder_writes_a_geoms_contact_bitmasks(tmp_path):
    """
    A shape's ``MujocoGeom.contact_type``/``contact_affinity`` must reach the built
    geom, so two geoms can be kept from ever generating a contact (a robot's own
    overlapping links) while each still collides with everything else.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        box_shape = Box(scale=Scale(x=1, y=1, z=1))
        box_shape.add_simulator_property(
            simulator_property=MujocoGeom(
                contact_type=ContactCategories(2), contact_affinity=ContactCategories(4)
            )
        )
        link = Body(
            name=PrefixedName(name="link"),
            visual=ShapeCollection(shapes=[box_shape]),
            collision=ShapeCollection(shapes=[box_shape]),
        )
        world.add_kinematic_structure_entity(kinematic_structure_entity=link)
        world.add_connection(connection=FixedConnection(parent=root, child=link))

    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))

    [geom] = [
        geom
        for body in builder.spec.bodies
        for geom in body.geoms
        if body.name == "link"
    ]
    assert geom.contype == 2
    assert geom.conaffinity == 4


def _world_with_one_cylinder(cylinder: Cylinder) -> World:
    """
    A world whose only link is shaped as ``cylinder``.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        link = Body(
            name=PrefixedName(name="link"), collision=ShapeCollection(shapes=[cylinder])
        )
        world.add_kinematic_structure_entity(kinematic_structure_entity=link)
        world.add_connection(connection=FixedConnection(parent=root, child=link))
    return world


def test_builder_sizes_a_cylinder_by_its_radius_and_half_its_height(tmp_path):
    """
    MuJoCo sizes a cylinder by its radius and half its length, so a cylinder written
    with its whole height stands twice as tall in the simulation as in the world.
    """
    cylinder = Cylinder(width=0.028, height=0.03)
    builder = MujocoBuilder()
    builder.build_world(
        world=_world_with_one_cylinder(cylinder), file_path=str(tmp_path / "scene.xml")
    )

    [geom] = [
        geom
        for body in builder.spec.bodies
        for geom in body.geoms
        if body.name == "link"
    ]
    assert list(geom.size[:2]) == [cylinder.radius, cylinder.height / 2]


def test_a_cylinder_keeps_its_size_through_a_round_trip(tmp_path):
    cylinder = Cylinder(width=0.028, height=0.03)
    builder = MujocoBuilder()
    builder.build_world(
        world=_world_with_one_cylinder(cylinder), file_path=str(tmp_path / "scene.xml")
    )

    parsed_world = MJCFParser(file_path=str(tmp_path / "scene.xml")).create_world()

    [parsed_cylinder] = parsed_world.get_body_by_name(name="link").collision.shapes
    assert (parsed_cylinder.width, parsed_cylinder.height) == pytest.approx(
        (cylinder.width, cylinder.height)
    )


def test_contact_declarations_and_gravity_compensation_survive_a_round_trip(tmp_path):
    """
    A shape's contact parameters and a body's gravity compensation are written into the
    built model under MuJoCo's own attributes, and read back into the same properties
    when that model is parsed again.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        box_shape = Box(scale=Scale(x=1, y=1, z=1))
        contact = ContactParameters.create_for_grasped_object(sliding_friction=0.4)
        link = Body(
            name=PrefixedName(name="link"),
            collision=ShapeCollection(shapes=[box_shape]),
        )
        link.add_simulator_property(
            simulator_property=GravityCompensation(fraction=0.5)
        )
        contact.apply_to(bodies=[link])
        world.add_kinematic_structure_entity(kinematic_structure_entity=link)
        world.add_connection(connection=FixedConnection(parent=root, child=link))

    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))
    parsed_world = MJCFParser(file_path=str(tmp_path / "scene.xml")).create_world()

    parsed_link = parsed_world.get_body_by_name(name="link")
    [parsed_shape] = parsed_link.collision.shapes
    assert parsed_link.get_simulator_property_of_type(
        property_type=GravityCompensation
    ) == (GravityCompensation(fraction=0.5))
    assert (
        parsed_shape.get_simulator_property_of_type(property_type=ContactParameters)
        == contact
    )


def test_a_shape_with_contact_parameters_resolves_all_of_its_friction(tmp_path):
    """
    MuJoCo ignores the torsional and rolling friction of a contact resolved in fewer
    dimensions, which would leave a held object free to pivot between the fingers.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        link = Body(
            name=PrefixedName(name="link"),
            collision=ShapeCollection(shapes=[Box(scale=Scale(x=1, y=1, z=1))]),
        )
        ContactParameters.create_for_grasped_object().apply_to(bodies=[link])
        world.add_kinematic_structure_entity(kinematic_structure_entity=link)
        world.add_connection(connection=FixedConnection(parent=root, child=link))

    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))

    [geom] = [
        geom
        for body in builder.spec.bodies
        for geom in body.geoms
        if body.name == "link"
    ]
    assert geom.condim == MujocoContactDimensionality.SLIDING_TORSIONAL_AND_ROLLING


def test_a_parsed_geom_resolves_its_contacts_in_the_dimensions_it_declared(tmp_path):
    scene = os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "dataset",
        "contact_dimensionality_scene.xml",
    )
    declared = mujoco.MjSpec.from_file(scene)
    builder = MujocoBuilder()
    builder.build_world(
        world=MJCFParser(file_path=scene).create_world(),
        file_path=str(tmp_path / "scene.xml"),
    )

    assert {
        body.name: [geom.condim for geom in body.geoms]
        for body in builder.spec.bodies
        if body.geoms
    } == {
        body.name: [geom.condim for geom in body.geoms]
        for body in declared.bodies
        if body.geoms
    }


def test_a_simulated_body_weighs_what_its_inertial_says_not_what_its_shapes_would():
    """
    A body's mass comes from its inertial; its shapes only stand in for a body that has
    none.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        link = Body(
            name=PrefixedName(name="link"),
            collision=ShapeCollection(shapes=[Box(scale=Scale(x=1, y=1, z=1))]),
            inertial=Inertial(mass=2.0),
        )
        world.add_kinematic_structure_entity(kinematic_structure_entity=link)
        world.add_connection(connection=FixedConnection(parent=root, child=link))

    simulation = MujocoSim(world=world, headless=True)
    simulation.start_stepped_simulation()
    try:
        simulated_mass = simulation.simulator._mj_model.body("link").mass[0]
    finally:
        simulation.stop_simulation()

    assert simulated_mass == pytest.approx(link.inertial.mass)


def test_a_simulated_body_without_an_inertial_weighs_what_its_annotations_density_says():
    """
    A body that states no inertial weighs the middle of its annotation's measured mass
    density times its volume, here milk's.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        carton = Body(
            name=PrefixedName(name="carton"),
            collision=ShapeCollection(shapes=[Box(scale=Scale(x=0.07, y=0.07, z=0.2))]),
        )
        world.add_kinematic_structure_entity(kinematic_structure_entity=carton)
        world.add_connection(connection=FixedConnection(parent=root, child=carton))
        milk = Milk(root=carton)
        world.add_semantic_annotation(semantic_annotation=milk)

    simulation = MujocoSim(world=world, headless=True)
    simulation.start_stepped_simulation()
    try:
        simulated_mass = simulation.simulator._mj_model.body("carton").mass[0]
    finally:
        simulation.stop_simulation()

    assert simulated_mass == pytest.approx(
        milk.mass_density.value.center() * carton.collision[0].volume
    )


def test_builder_keeps_a_visual_only_geom_contactless_despite_its_bitmasks(tmp_path):
    """
    A shape that is visual only never collides, whatever ``MujocoGeom`` bitmasks it
    carries: those describe how a collidable geom pairs up, not whether it collides at
    all.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        box_shape = Box(scale=Scale(x=1, y=1, z=1))
        box_shape.add_simulator_property(
            simulator_property=MujocoGeom(
                contact_type=ContactCategories(2), contact_affinity=ContactCategories(4)
            )
        )
        link = Body(
            name=PrefixedName(name="link"), visual=ShapeCollection(shapes=[box_shape])
        )
        world.add_kinematic_structure_entity(kinematic_structure_entity=link)
        world.add_connection(connection=FixedConnection(parent=root, child=link))

    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))

    [geom] = [
        geom
        for body in builder.spec.bodies
        for geom in body.geoms
        if body.name == "link"
    ]
    assert geom.contype == 0
    assert geom.conaffinity == 0


def test_builder_writes_a_negative_multiplier_mimic_joints_own_range(tmp_path):
    """
    A mimic connection with a negative multiplier is displayed in the opposite direction
    of the raw DOF it shares, so its compiled joint range must be the mirrored one --
    otherwise its own limit and the equality tying it to the raw DOF only agree at 0,
    and the whole linkage is pinned there however hard its actuator pushes.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        knuckle = Body(name=PrefixedName(name="knuckle"))
        mirrored_knuckle = Body(name=PrefixedName(name="mirrored_knuckle"))
        world.add_body(body=knuckle)
        world.add_body(body=mirrored_knuckle)
        degree_of_freedom = DegreeOfFreedom(
            name=PrefixedName(name="knuckle_joint"),
            limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                lower_position=0.0, upper_position=0.8
            ),
        )
        world.add_degree_of_freedom(dof=degree_of_freedom)
        world.add_connection(
            connection=ScrewAxisConnection(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.Z(reference_frame=knuckle)
                ),
                name=PrefixedName(name="knuckle_joint"),
                parent=root,
                child=knuckle,
                raw_dof=degree_of_freedom,
            )
        )
        world.add_connection(
            connection=ScrewAxisConnection(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.Z(reference_frame=mirrored_knuckle)
                ),
                name=PrefixedName(name="mirrored_knuckle_joint"),
                parent=root,
                child=mirrored_knuckle,
                raw_dof=degree_of_freedom,
                multiplier=-1.0,
            )
        )

    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))

    [mirrored_joint] = [
        joint for joint in builder.spec.joints if joint.name == "mirrored_knuckle_joint"
    ]
    assert list(mirrored_joint.range) == pytest.approx([-0.8, 0.0])


def test_builder_starts_a_mimic_joint_where_its_connection_stands(tmp_path):
    """
    The home keyframe puts a mimic joint where its connection stands, its multiplier
    applied, not at the position of the degree of freedom it shares.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        knuckle = Body(name=PrefixedName(name="knuckle"))
        mirrored_knuckle = Body(name=PrefixedName(name="mirrored_knuckle"))
        world.add_body(body=knuckle)
        world.add_body(body=mirrored_knuckle)
        degree_of_freedom = DegreeOfFreedom(
            name=PrefixedName(name="knuckle_joint"),
            limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                lower_position=0.0, upper_position=0.8
            ),
        )
        world.add_degree_of_freedom(dof=degree_of_freedom)
        world.add_connection(
            connection=ScrewAxisConnection(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.Z(reference_frame=knuckle)
                ),
                name=PrefixedName(name="knuckle_joint"),
                parent=root,
                child=knuckle,
                raw_dof=degree_of_freedom,
            )
        )
        mirrored_knuckle_joint = ScrewAxisConnection(
            screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                axis=Vector3Dimensional.Z(reference_frame=mirrored_knuckle)
            ),
            name=PrefixedName(name="mirrored_knuckle_joint"),
            parent=root,
            child=mirrored_knuckle,
            raw_dof=degree_of_freedom,
            multiplier=-1.0,
        )
        world.add_connection(connection=mirrored_knuckle_joint)
    world.state[degree_of_freedom.id].position = 0.5
    world.notify_state_change()

    file_path = tmp_path / "scene.xml"
    MujocoBuilder().build_world(world=world, file_path=str(file_path))
    model = mujoco.MjModel.from_xml_path(str(file_path))
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)

    assert data.joint("mirrored_knuckle_joint").qpos[0] == pytest.approx(
        mirrored_knuckle_joint.position
    )


def _exported_hinge_position(world: World, tmp_path, name: str) -> list[float]:
    """
    :return: The position, in its body's frame, of the joint named ``name`` that
        ``world`` exports to MuJoCo as.
    """
    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / f"{name}.xml"))
    [joint] = [joint for joint in builder.spec.joints if joint.name == "door_hinge"]
    return list(joint.pos)


def test_builder_puts_a_hinge_off_the_connection_origin_on_its_axis(tmp_path):
    """
    MuJoCo turns a hinge about the line through the joint's position, so a hinge whose
    axis misses the connection frame's origin is exported at its axis, in the child's
    frame, and at the same place once the connection frame is moved onto the axis.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        door = Body(name=PrefixedName(name="door"))
        world.add_body(body=root)
        world.add_body(body=door)
        hinge_point = numpy.array([0.4, 0.0, 0.0])
        connection = ScrewAxisConnection.create_with_dofs(
            world=world,
            parent=root,
            child=door,
            name=PrefixedName(name="door_hinge"),
            connection_T_child_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=0.1, y=0.2
            ),
            screw_axis=ScrewAxis(
                rotation_per_unit_position=Vector3Dimensional.Z(),
                translation_per_unit_position=Vector3Dimensional.from_iterable(
                    data=-numpy.cross([0.0, 0.0, 1.0], hinge_point)
                ),
            ),
        )
        world.add_connection(connection=connection)

    off_the_origin = _exported_hinge_position(world, tmp_path, "off_the_origin")
    connection.move_connection_frame_onto_axis()
    on_the_axis = _exported_hinge_position(world, tmp_path, "on_the_axis")

    assert off_the_origin == pytest.approx([0.3, -0.2, 0.0])
    assert on_the_axis == pytest.approx(off_the_origin)


def test_mujoco_with_tracy_dae_files():
    try:
        dae_world = URDFParser.from_file(file_path=TEST_URDF_TRACY).create_world()
    except ParsingError:
        pytest.skip("Skipping tracy test due to URDF parsing error.")

    multi_sim = MujocoSim(world=dae_world, headless=headless)

    try:
        assert isinstance(multi_sim.simulator, MujocoSimulator)
        assert multi_sim.simulator.file_path == str(multi_sim.file_path)
        assert multi_sim.simulator.headless is headless
        assert multi_sim.simulator.step_size == STEP_SIZE

        multi_sim.start_simulation()
        start_time = time.time()
        time.sleep(5.0)
        multi_sim.stop_simulation()

        assert time.time() - start_time >= 5.0
    finally:
        stop_multisim_if_running(multi_sim)


def test_mujocosim_world_with_added_objects(test_urdf_1_world):
    """
    A world with a mesh body merged into it can be simulated in MuJoCo.
    """
    milk_path = "package://iai_objects/objects/milk.stl"
    stl_parser = STLParser(file_path=milk_path)
    mesh_world = stl_parser.create_world()
    transformation = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=0.5, reference_frame=test_urdf_1_world.root
    )

    with test_urdf_1_world.modify_world():
        test_urdf_1_world.merge_world_at_pose(other=mesh_world, pose=transformation)

    multi_sim = MujocoSim(world=test_urdf_1_world, headless=headless)

    try:
        assert isinstance(multi_sim.simulator, MujocoSimulator)
        assert multi_sim.simulator.file_path == str(multi_sim.file_path)
        assert multi_sim.simulator.headless is headless
        assert multi_sim.simulator.step_size == STEP_SIZE

        multi_sim.start_simulation()
        start_time = time.time()
        time.sleep(5.0)
        multi_sim.stop_simulation()

        assert time.time() - start_time >= 5.0
    finally:
        stop_multisim_if_running(multi_sim)


def test_spawn_body_with_connections():
    def spawn_robot_body(spawn_world: World) -> Body:
        spawn_body = Body(name=PrefixedName(name="robot"))
        box_origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=0, y=0, z=0.5, roll=0, pitch=0, yaw=0, reference_frame=spawn_body
        )
        box = Box(
            origin=box_origin,
            scale=Scale(x=0.4, y=0.4, z=1.0),
            color=Color.from_red_green_blue(red=0.9, green=0.9, blue=0.9, opacity=1.0),
        )
        spawn_body.collision = ShapeCollection(shapes=[box], reference_frame=spawn_body)

        with spawn_world.modify_world():
            spawn_world.add_connection(
                connection=FixedConnection(parent=spawn_world.root, child=spawn_body)
            )

        return spawn_body

    def spawn_shoulder_bodies(spawn_world: World, root_body: Body) -> tuple[Body, Body]:
        spawn_left_shoulder_body = Body(name=PrefixedName(name="left_shoulder"))
        cylinder = Cylinder(
            width=0.2,
            height=0.1,
            color=Color.from_red_green_blue(red=0.9, green=0.1, blue=0.1, opacity=1.0),
        )
        spawn_left_shoulder_body.collision = ShapeCollection(
            shapes=[cylinder], reference_frame=spawn_left_shoulder_body
        )
        dof = DegreeOfFreedom(name=PrefixedName(name="left_shoulder_joint"))
        left_shoulder_origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
                pos_x=0,
                pos_y=0.3,
                pos_z=0.9,
                quat_w=0.707,
                quat_x=0.707,
                quat_y=0,
                quat_z=0,
            )
        )

        with spawn_world.modify_world():
            spawn_world.add_degree_of_freedom(dof=dof)
            spawn_world.add_connection(
                connection=ScrewAxisConnection(
                    screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                        axis=Vector3Dimensional.Z(
                            reference_frame=spawn_left_shoulder_body
                        )
                    ),
                    name=dof.name,
                    parent=root_body,
                    child=spawn_left_shoulder_body,
                    raw_dof=dof,
                    parent_T_connection_expression=left_shoulder_origin,
                )
            )

        spawn_right_shoulder_body = Body(name=PrefixedName(name="right_shoulder"))
        cylinder = Cylinder(
            width=0.2,
            height=0.1,
            color=Color.from_red_green_blue(red=0.9, green=0.1, blue=0.1, opacity=1.0),
        )
        spawn_right_shoulder_body.collision = ShapeCollection(
            shapes=[cylinder], reference_frame=spawn_right_shoulder_body
        )
        dof = DegreeOfFreedom(name=PrefixedName(name="right_shoulder_joint"))
        right_shoulder_origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
                pos_x=0,
                pos_y=-0.3,
                pos_z=0.9,
                quat_w=0.707,
                quat_x=0.707,
                quat_y=0,
                quat_z=0,
            )
        )

        with spawn_world.modify_world():
            spawn_world.add_degree_of_freedom(dof=dof)
            spawn_world.add_connection(
                connection=ScrewAxisConnection(
                    screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                        axis=Vector3Dimensional.Z(
                            reference_frame=spawn_right_shoulder_body
                        )
                    ),
                    name=dof.name,
                    parent=root_body,
                    child=spawn_right_shoulder_body,
                    raw_dof=dof,
                    parent_T_connection_expression=right_shoulder_origin,
                )
            )

        return spawn_left_shoulder_body, spawn_right_shoulder_body

    world = World()
    multi_sim = MujocoSim(
        world=world,
        headless=headless,
        step_size=0.001,
    )

    try:
        multi_sim.start_simulation()
        time.sleep(1)

        robot_body = spawn_robot_body(spawn_world=world)
        spawn_shoulder_bodies(spawn_world=world, root_body=robot_body)

        time.sleep(1)

        assert set(multi_sim.simulator.get_all_body_names().result) == {
            "world",
            "robot",
            "left_shoulder",
            "right_shoulder",
        }

        multi_sim.stop_simulation()
    finally:
        stop_multisim_if_running(multi_sim)


def test_body_frame_excludes_joint_state_at_build_time():
    """
    A body's static frame must be built at the reference (zero-joint) pose.

    The joint is non-zero while the simulator is built and is evaluated at a different
    angle, so a frame that baked in the build-time angle would have it applied twice and
    drift away from the world forward kinematics.
    """
    world = World()
    base_body = Body(name=PrefixedName(name="base"))
    rotated_link = Body(name=PrefixedName(name="rotated_link"))
    # A tip offset from the joint axis, so a rotation actually moves its position
    # (the joint child sits on the axis and would not reveal the bug).
    tip_link = Body(name=PrefixedName(name="tip"))
    rotated_origin = HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
        pos_x=0.3,
        pos_y=0.0,
        pos_z=0.9,
        quat_w=0.707,
        quat_x=0.707,
        quat_y=0.0,
        quat_z=0.0,
    )
    tip_offset = HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
        x=0.5, y=0.2, z=0.0
    )
    rotated_joint_dof = DegreeOfFreedom(name=PrefixedName(name="rotated_joint"))
    with world.modify_world():
        world.add_body(body=base_body)
        world.add_degree_of_freedom(dof=rotated_joint_dof)
        world.add_connection(
            connection=ScrewAxisConnection(
                screw_axis=ScrewAxisConnection.create_revolute_screw_axis(
                    axis=Vector3Dimensional.Z(reference_frame=rotated_link)
                ),
                name=rotated_joint_dof.name,
                parent=base_body,
                child=rotated_link,
                raw_dof=rotated_joint_dof,
                parent_T_connection_expression=rotated_origin,
            )
        )
        world.add_connection(
            connection=FixedConnection(
                parent=rotated_link,
                child=tip_link,
                parent_T_connection_expression=tip_offset,
            )
        )

    build_time_angle = 0.7
    with world.modify_world():
        world.state[rotated_joint_dof.id].position = build_time_angle

    multi_sim = MujocoSim(world=world, headless=headless, step_size=0.001)
    try:
        evaluation_angle = 0.3
        with world.modify_world():
            world.state[rotated_joint_dof.id].position = evaluation_angle

        mujoco_model = multi_sim.simulator._mj_model
        mujoco_data = multi_sim.simulator._mj_data
        joint_id = mujoco.mj_name2id(
            mujoco_model, mujoco.mjtObj.mjOBJ_JOINT, rotated_joint_dof.name.name
        )
        mujoco_data.qpos[mujoco_model.jnt_qposadr[joint_id]] = evaluation_angle
        mujoco.mj_forward(mujoco_model, mujoco_data)

        simulated_position = multi_sim.simulator.get_body_position(
            body_name=tip_link.name.name
        ).result[:3]
        world_position = world.compute_forward_kinematics_np(
            root=world.root, tip=tip_link
        )[:3, 3]
        numpy.testing.assert_allclose(simulated_position, world_position, atol=1e-4)
    finally:
        stop_multisim_if_running(multi_sim)


def test_world_sim_state_sync():
    plane_half_thickness = 0.05
    box_half_size = 0.1
    init_pos = numpy.array([0.3, 0.2, 5.0])
    target_pos = numpy.array(
        [init_pos[0], init_pos[1], plane_half_thickness + box_half_size]
    )

    def spawn_state_sync_scene(
        spawn_world: World,
    ) -> tuple[Body, Connection6DoF]:
        plane_body = Body(name=PrefixedName(name="ground_plane"))
        plane_body.collision = ShapeCollection(
            shapes=[
                Box(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        reference_frame=plane_body
                    ),
                    scale=Scale(x=2.0, y=2.0, z=plane_half_thickness * 2),
                    color=Color.from_red_green_blue(
                        red=1.0, green=1.0, blue=0.0, opacity=1.0
                    ),
                )
            ],
            reference_frame=plane_body,
        )

        falling_box = Body(name=PrefixedName(name="falling_box"))
        falling_box.collision = ShapeCollection(
            shapes=[
                Box(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        reference_frame=falling_box
                    ),
                    scale=Scale(
                        x=box_half_size * 2, y=box_half_size * 2, z=box_half_size * 2
                    ),
                    color=Color.from_red_green_blue(
                        red=1.0, green=0.0, blue=0.0, opacity=1.0
                    ),
                )
            ],
            reference_frame=falling_box,
        )

        with spawn_world.modify_world():
            spawn_world.add_connection(
                connection=FixedConnection(parent=spawn_world.root, child=plane_body)
            )
            box_connection = Connection6DoF.create_with_dofs(
                world=spawn_world,
                parent=spawn_world.root,
                child=falling_box,
            )
            spawn_world.add_connection(connection=box_connection)
        return falling_box, box_connection

    world = World()
    multi_sim = MujocoSim(
        world=world,
        headless=headless,
        step_size=STEP_SIZE,
    )

    try:
        multi_sim.start_simulation()
        time.sleep(1)

        falling_box, box_connection = spawn_state_sync_scene(world)

        body_names = multi_sim.simulator.get_all_body_names().result
        assert {"ground_plane", "falling_box"}.issubset(body_names), (
            f"scene bodies were not spawned in the simulator; bodies={body_names}"
        )

        box_connection.origin = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=float(init_pos[0]),
                y=float(init_pos[1]),
                z=float(init_pos[2]),
                reference_frame=falling_box,
            )
        )
        time.sleep(2.5)

        final_pos = numpy.asarray(
            multi_sim.simulator.get_body_position(body_name="falling_box").result[:3],
            dtype=float,
        )

        multi_sim.stop_simulation()

        assert numpy.allclose(final_pos, target_pos, atol=1e-1), (
            f"Box did not settle at target: final_pos={final_pos}, "
            f"expected≈{target_pos}"
        )
    finally:
        stop_multisim_if_running(multi_sim)


def _write_thin_slab_mesh(directory) -> str:
    """
    Writes a minimal OBJ mesh for a closed box thin enough (1e-5 units) that MuJoCo's.

    default ("legacy") volume-based inertia estimator used to reject it as "mesh volume
    is too small" (fixed upstream as of MuJoCo 3.11) - the shape of real CAD furniture
    panels (a door slab, a backing panel), reproduced with an actual ArtVIP dataset
    object.
    """
    directory.mkdir(parents=True, exist_ok=True)
    mesh_file = directory / "slab.obj"
    thickness = 1e-5
    mesh_file.write_text(
        "o slab\n"
        "v 0.0 0.0 0.0\n"
        "v 1.0 0.0 0.0\n"
        "v 1.0 1.0 0.0\n"
        "v 0.0 1.0 0.0\n"
        f"v 0.0 0.0 {thickness}\n"
        f"v 1.0 0.0 {thickness}\n"
        f"v 1.0 1.0 {thickness}\n"
        f"v 0.0 1.0 {thickness}\n"
        "f 1 2 3\nf 1 3 4\n"
        "f 5 6 7\nf 5 7 8\n"
        "f 1 2 6\nf 1 6 5\n"
        "f 2 3 7\nf 2 7 6\n"
        "f 3 4 8\nf 3 8 7\n"
        "f 4 1 5\nf 4 5 8\n"
    )
    return str(mesh_file)


def test_builder_compiles_a_body_with_thin_panel_geometry(tmp_path):
    # Before MuJoCo 3.11, the default inertia estimator rejected a mesh this thin with
    # "ValueError: mesh volume is too small", so this raised instead of compiling.
    mesh_file = _write_thin_slab_mesh(tmp_path)
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        mesh_shape = Mesh(filename=mesh_file, scale=Scale(x=1, y=1, z=1))
        panel = Body(
            name=PrefixedName(name="panel"),
            visual=ShapeCollection(shapes=[mesh_shape]),
            collision=ShapeCollection(shapes=[mesh_shape]),
        )
        world.add_kinematic_structure_entity(kinematic_structure_entity=panel)
        world.add_connection(connection=FixedConnection(parent=root, child=panel))

    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))

    [mesh_spec] = builder.spec.meshes
    assert mesh_spec.name.startswith("slab")


def _write_flat_quad_mesh(directory) -> str:
    """
    Writes a minimal OBJ mesh for a single-sided, exactly flat quad (zero thickness,
    every vertex exactly coplanar) - the shape of a door or cover panel modelled as a
    single sheet rather than a closed solid, reproduced with a real ArtVIP object.
    """
    directory.mkdir(parents=True, exist_ok=True)
    mesh_file = directory / "panel.obj"
    mesh_file.write_text(
        "o panel\n"
        "v 0.0 0.0 0.0\n"
        "v 1.0 0.0 0.0\n"
        "v 1.0 1.0 0.0\n"
        "v 0.0 1.0 0.0\n"
        "f 1 2 3\nf 1 3 4\n"
    )
    return str(mesh_file)


def test_builder_compiles_a_body_with_an_exactly_flat_panel(tmp_path):
    # Before the fix, MuJoCo rejected a mesh with exactly coplanar vertices as
    # "ValueError: mesh ... has coplanar vertices, cannot compute convex hull" - a
    # different failure than a thin-but-closed mesh (test above), since there is no
    # volume-based inertia estimate to fall back on at all: there is no volume.
    mesh_file = _write_flat_quad_mesh(tmp_path)
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        mesh_shape = Mesh(filename=mesh_file, scale=Scale(x=1, y=1, z=1))
        panel = Body(
            name=PrefixedName(name="panel"),
            visual=ShapeCollection(shapes=[mesh_shape]),
            collision=ShapeCollection(shapes=[mesh_shape]),
        )
        world.add_kinematic_structure_entity(kinematic_structure_entity=panel)
        world.add_connection(connection=FixedConnection(parent=root, child=panel))

    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))

    [mesh_spec] = builder.spec.meshes
    assert mesh_spec.name == "panel_thickened"


def _write_flat_quad_mesh_at_scale(directory, scale: float) -> str:
    """
    Writes a minimal OBJ mesh for a single-sided, exactly flat quad ``scale`` units
    across - large enough that a fixed, furniture-scale thickening offset would be
    below STL's float32 export precision at this magnitude and get rounded back to
    exactly zero, reproduced with a real ArtVIP object (one ~24000-unit panel).
    """
    directory.mkdir(parents=True, exist_ok=True)
    mesh_file = directory / "large_panel.obj"
    mesh_file.write_text(
        "o large_panel\n"
        f"v 0.0 0.0 0.0\n"
        f"v {scale} 0.0 0.0\n"
        f"v {scale} {scale} 0.0\n"
        f"v 0.0 {scale} 0.0\n"
        "f 1 2 3\nf 1 3 4\n"
    )
    return str(mesh_file)


def test_builder_compiles_a_body_with_a_large_flat_panel(tmp_path):
    # Before scaling the thickening offset to the mesh's own extent, this reproduced
    # "ValueError: mesh ... has coplanar vertices, cannot compute convex hull" even
    # after the fixed-offset fix above: the fixed offset survived Python-side but was
    # rounded back to exactly zero by STL's float32 precision at this magnitude.
    mesh_file = _write_flat_quad_mesh_at_scale(tmp_path, scale=24000.0)
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        mesh_shape = Mesh(filename=mesh_file, scale=Scale(x=1, y=1, z=1))
        panel = Body(
            name=PrefixedName(name="panel"),
            visual=ShapeCollection(shapes=[mesh_shape]),
            collision=ShapeCollection(shapes=[mesh_shape]),
        )
        world.add_kinematic_structure_entity(kinematic_structure_entity=panel)
        world.add_connection(connection=FixedConnection(parent=root, child=panel))

    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))

    [mesh_spec] = builder.spec.meshes
    assert mesh_spec.name == "large_panel_thickened"


def test_builder_compiles_a_body_with_a_flat_coloured_untextured_mesh(tmp_path):
    # Before the fix, MujocoMeshConverter._resolve_texture_file_path assumed a
    # TextureVisuals material always has a backing image and crashed with
    # "AttributeError: 'NoneType' object has no attribute 'info'" on a material with
    # only a flat diffuse colour and no image (e.g. a painted wall with no texture map).
    flat_colour_mesh = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    flat_colour_mesh.visual = trimesh.visual.TextureVisuals(
        material=SimpleMaterial(diffuse=(120, 80, 40, 255))
    )
    mesh_file = str(tmp_path / "painted_box.obj")
    flat_colour_mesh.export(mesh_file)

    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        mesh_shape = Mesh(filename=mesh_file, scale=Scale(x=1, y=1, z=1))
        panel = Body(
            name=PrefixedName(name="panel"),
            visual=ShapeCollection(shapes=[mesh_shape]),
            collision=ShapeCollection(shapes=[mesh_shape]),
        )
        world.add_kinematic_structure_entity(kinematic_structure_entity=panel)
        world.add_connection(connection=FixedConnection(parent=root, child=panel))

    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))

    [mesh_spec] = builder.spec.meshes
    assert mesh_spec.name == "painted_box"


def test_thicken_if_near_planar_regenerates_instead_of_reusing_a_stale_file(tmp_path):
    # Before the fix, the thickened output was only (re)written if it didn't already
    # exist on disk, keyed by the source mesh's basename alone - two different meshes
    # sharing a basename across builds into the same asset folder (e.g. two objects each
    # containing a "cover.stl") silently reused whichever one happened to be written
    # first, reproduced here with a stale file left directly in the asset folder.
    mesh_file = _write_flat_quad_mesh(tmp_path)  # "panel.obj" -> "panel_thickened.stl"
    builder = MujocoBuilder()
    builder._asset_folder_path = str(tmp_path)

    stale_triangle = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]], process=False
    )
    stale_triangle.export(str(tmp_path / "panel_thickened.stl"))

    thickened_path = builder._thicken_if_near_planar(mesh_file_path=mesh_file)

    # A correctly thickened quad has its 4 corners duplicated (front/back), not the
    # stale triangle's 3.
    assert len(trimesh.load(thickened_path, force="mesh").vertices) == 8


# %% meshes sharing a file name


def _write_box_mesh(directory, file_name: str, edge_length: float) -> str:
    """
    Writes a cube mesh into its own directory.

    :param directory: The directory to write the mesh into.
    :param file_name: The mesh file's name; its extension picks the format.
    :param edge_length: The length of the cube's edges, in metres.
    :return: The path of the written mesh.
    """
    directory.mkdir(parents=True, exist_ok=True)
    mesh_file = str(directory / file_name)
    trimesh.creation.box(extents=(edge_length,) * 3).export(mesh_file)
    return mesh_file


def _world_with_meshes(visual_file: str, collision_file: str) -> World:
    """
    :return: A world with one body showing one mesh and colliding with another.
    """
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        body = Body(
            name=PrefixedName(name="body"),
            visual=ShapeCollection(
                shapes=[Mesh(filename=visual_file, scale=Scale(x=1, y=1, z=1))]
            ),
            collision=ShapeCollection(
                shapes=[Mesh(filename=collision_file, scale=Scale(x=1, y=1, z=1))]
            ),
        )
        world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        world.add_connection(connection=FixedConnection(parent=root, child=body))
    return world


def _compiled_mesh_extents(builder: MujocoBuilder) -> list[list[float]]:
    """
    :return: The extents of the mesh file each geom of the built body compiles from, in
        the order the geoms were added.
    """
    body = next(body for body in builder.spec.bodies if body.name == "body")
    return [
        list(trimesh.load(builder.spec.mesh(geom.meshname).file, force="mesh").extents)
        for geom in body.geoms
    ]


def test_a_visual_and_a_collision_mesh_sharing_a_file_stem_each_compile_from_their_own_file(
    tmp_path,
):
    world = _world_with_meshes(
        visual_file=_write_box_mesh(tmp_path / "visual", "base.obj", edge_length=1.0),
        collision_file=_write_box_mesh(
            tmp_path / "collision", "base.stl", edge_length=0.1
        ),
    )

    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))

    assert _compiled_mesh_extents(builder) == [
        pytest.approx([1.0] * 3),
        pytest.approx([0.1] * 3),
    ]


def test_two_collada_meshes_sharing_a_file_name_each_compile_from_their_own_file(
    tmp_path,
):
    world = _world_with_meshes(
        visual_file=_write_box_mesh(tmp_path / "visual", "base.dae", edge_length=1.0),
        collision_file=_write_box_mesh(
            tmp_path / "collision", "base.dae", edge_length=0.1
        ),
    )

    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))

    assert _compiled_mesh_extents(builder) == [
        pytest.approx([1.0] * 3),
        pytest.approx([0.1] * 3),
    ]


def test_a_collada_mesh_converted_by_an_earlier_build_is_not_reused_for_another_file_of_the_same_name(
    tmp_path,
):
    """
    Two robots built into the same asset folder, one after the other, may both ship a
    Collada mesh called ``base.dae``.
    """
    large_base = _write_box_mesh(tmp_path / "large", "base.dae", edge_length=1.0)
    small_base = _write_box_mesh(tmp_path / "small", "base.dae", edge_length=0.1)
    MujocoBuilder().build_world(
        world=_world_with_meshes(visual_file=large_base, collision_file=large_base),
        file_path=str(tmp_path / "first_scene.xml"),
    )

    builder = MujocoBuilder()
    builder.build_world(
        world=_world_with_meshes(visual_file=small_base, collision_file=small_base),
        file_path=str(tmp_path / "second_scene.xml"),
    )

    assert _compiled_mesh_extents(builder) == [pytest.approx([0.1] * 3)] * 2


def _collada_resource(file_name: str) -> str:
    """
    :param file_name: The name of a COLLADA file among semantic_digital_twin's resources.
    :return: The absolute path of that file.
    """
    return os.path.join(mjcf_dir, "..", "collada", file_name)


def test_a_collada_mesh_declaring_its_unit_compiles_in_metres(tmp_path):
    """
    A Collada file measuring its cube as 100 across in centimetres compiles as a cube of
    one metre, as the world reads it; MuJoCo reads the STL copy made of it, which states
    no unit.
    """
    centimeter_cube = _collada_resource("centimeter_cube.dae")
    world = _world_with_meshes(
        visual_file=centimeter_cube, collision_file=centimeter_cube
    )

    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))

    assert _compiled_mesh_extents(builder) == [pytest.approx([1.0] * 3)] * 2


def test_a_collada_mesh_declaring_no_unit_compiles_as_it_is_written(tmp_path):
    """
    A Collada file stating no unit has nothing to convert from, so its copy keeps the
    numbers it is written in.
    """
    unitless_cube = _collada_resource("unitless_cube.dae")
    world = _world_with_meshes(visual_file=unitless_cube, collision_file=unitless_cube)

    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))

    assert _compiled_mesh_extents(builder) == [pytest.approx([100.0] * 3)] * 2


@dataclass(kw_only=True)
class BoxOnPlaneWorld:
    """
    A world holding a ground plane and one free-floating box, together with the pieces
    of it a test needs to address afterwards.
    """

    world: World
    """
    The world itself, ready for a simulator to be built from it.
    """

    box: Body
    """
    The free-floating box, used as the reference frame for poses written to it.
    """

    box_connection: Connection6DoF
    """
    The box's 6DoF connection to the world root, whose origin the tests set.
    """


def _build_box_on_plane_world() -> BoxOnPlaneWorld:
    """
    Build a ground plane plus a single free-floating box, authored directly into a
    :class:`World` so a simulator can be built from it without spawning.

    :return: The world and the box handles the caller needs.
    """
    world = World()
    root = Body(name=PrefixedName(name="world"))
    with world.modify_world():
        world.add_body(body=root)

        ground_plane = Body(name=PrefixedName(name="ground_plane"))
        ground_plane.collision = ShapeCollection(
            shapes=[
                Box(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        reference_frame=ground_plane
                    ),
                    scale=Scale(x=2.0, y=2.0, z=0.1),
                    color=Color.from_red_green_blue(
                        red=1.0, green=1.0, blue=0.0, opacity=1.0
                    ),
                )
            ],
            reference_frame=ground_plane,
        )
        world.add_connection(
            connection=FixedConnection(parent=root, child=ground_plane)
        )

        box = Body(name=PrefixedName(name="free_box"))
        box.collision = ShapeCollection(
            shapes=[
                Box(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        reference_frame=box
                    ),
                    scale=Scale(x=0.2, y=0.2, z=0.2),
                    color=Color.from_red_green_blue(
                        red=1.0, green=0.0, blue=0.0, opacity=1.0
                    ),
                )
            ],
            reference_frame=box,
        )
        box_connection = Connection6DoF.create_with_dofs(
            world=world, parent=root, child=box
        )
        world.add_connection(connection=box_connection)
    return BoxOnPlaneWorld(world=world, box=box, box_connection=box_connection)


def test_pose_written_during_sim_to_world_pull_reaches_the_simulator():
    """
    A pose written from another thread while the physics thread is inside its
    *sim → world* pull must still reach MuJoCo.

    The pull overwrites ``world.state`` from ``qpos`` and pauses the sibling
    state-change callback while it does so. A write that lands inside that
    window is therefore overwritten with the pre-write pose *and* has its
    notification swallowed by the pause, so it never reaches ``qpos`` and no
    error is raised anywhere -- the pose is simply lost. Under load this is
    what made ``test_world_sim_state_sync`` fail, with the box settling at the
    origin instead of the pose it was teleported to.

    Rather than wait for that interleaving to happen by chance, this drives it:
    the pull is held open inside ``_read_6dof_from_qpos`` while a second thread
    writes a new pose.
    """
    target_xyz = numpy.array([0.4, -0.3, 1.25])

    scene = _build_box_on_plane_world()
    box, box_connection = scene.box, scene.box_connection
    multi_sim = MujocoSim(world=scene.world, headless=headless, step_size=STEP_SIZE)
    synchronizer = multi_sim.synchronizer
    # The pull is wall-clock throttled; this test calls it explicitly and must
    # not have the call skipped.
    synchronizer.sync_rate_hz = MujocoSynchronizer.UNTHROTTLED_SYNC_RATE_HZ

    pull_is_inside = threading.Event()
    let_pull_finish = threading.Event()
    original_read = synchronizer._read_6dof_from_qpos

    def blocking_read(*, connection, qpos_address):
        pull_is_inside.set()
        assert let_pull_finish.wait(timeout=10), (
            "test did not release the sim → world pull"
        )
        return original_read(connection=connection, qpos_address=qpos_address)

    write_failed = []

    def write_new_pose():
        try:
            box_connection.origin = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=float(target_xyz[0]),
                    y=float(target_xyz[1]),
                    z=float(target_xyz[2]),
                    reference_frame=box,
                )
            )
        except BaseException as error:  # surfaced on the main thread below
            write_failed.append(error)

    try:
        synchronizer._read_6dof_from_qpos = blocking_read

        # The physics thread is never started: _sim_to_world is what the
        # physics thread would call after each mj_step, and calling it directly
        # keeps the interleaving deterministic.
        puller = threading.Thread(target=synchronizer._sim_to_world, daemon=True)
        puller.start()
        assert pull_is_inside.wait(timeout=10), "sim → world pull never started"

        writer = threading.Thread(target=write_new_pose, daemon=True)
        writer.start()
        # Give the writer every chance to slip into the middle of the pull.
        time.sleep(0.2)

        let_pull_finish.set()
        puller.join(timeout=10)
        writer.join(timeout=10)
        assert not puller.is_alive(), "sim → world pull did not finish"
        assert not writer.is_alive(), "pose write did not finish"
        assert not write_failed, f"pose write raised: {write_failed[0]!r}"

        qpos_address = synchronizer._resolve_qpos_address(connection=box_connection)
        assert qpos_address is not None, "free joint is missing from the MuJoCo model"
        written_xyz = numpy.asarray(
            multi_sim.simulator._mj_data.qpos[qpos_address : qpos_address + 3],
            dtype=float,
        )
        assert numpy.allclose(written_xyz, target_xyz, atol=1e-6), (
            "pose written during the sim → world pull never reached MuJoCo: "
            f"qpos={written_xyz}, expected={target_xyz}"
        )
    finally:
        synchronizer._read_6dof_from_qpos = original_read
        let_pull_finish.set()
        synchronizer.stop()


def test_pose_write_waits_for_the_running_physics_step():
    """
    The *world → sim* push must write ``qpos`` under the simulator's model lock, the
    same lock :meth:`MujocoSimulator.step_callback` holds across ``mj_step``.

    The scene integrates with RK4, which saves the state at the top of the step
    and writes the integrated ``qpos`` back at the end. A pose written into
    ``qpos`` while a step is in flight is therefore overwritten by that final
    write and disappears -- the body carries on from its old pose and nothing
    reports an error. Under CI load the physics thread spends most of its wall
    time inside ``mj_step``, which is what made ``test_world_sim_state_sync``
    fail there while passing on an idle machine.

    Holding the model lock from another thread stands in for a step in flight:
    the push must block until it is released, and must land afterwards.
    """
    target_xyz = numpy.array([-0.25, 0.45, 1.75])

    scene = _build_box_on_plane_world()
    box, box_connection = scene.box, scene.box_connection
    multi_sim = MujocoSim(world=scene.world, headless=headless, step_size=STEP_SIZE)
    synchronizer = multi_sim.synchronizer

    model_lock_held = threading.Event()
    release_model_lock = threading.Event()
    write_returned = threading.Event()
    write_failed = []

    def hold_model_lock():
        with multi_sim.simulator._model_lock:
            model_lock_held.set()
            release_model_lock.wait(timeout=10)

    def write_new_pose():
        try:
            box_connection.origin = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    x=float(target_xyz[0]),
                    y=float(target_xyz[1]),
                    z=float(target_xyz[2]),
                    reference_frame=box,
                )
            )
        except BaseException as error:  # surfaced on the main thread below
            write_failed.append(error)
        finally:
            write_returned.set()

    try:
        holder = threading.Thread(target=hold_model_lock, daemon=True)
        holder.start()
        assert model_lock_held.wait(timeout=10), "could not take the model lock"

        writer = threading.Thread(target=write_new_pose, daemon=True)
        writer.start()

        assert not write_returned.wait(timeout=1.0), (
            "the world → sim push completed while another thread held the "
            "model lock, so it can also run in the middle of an mj_step, "
            "where RK4 overwrites the pose it just wrote"
        )

        release_model_lock.set()
        writer.join(timeout=10)
        holder.join(timeout=10)
        assert write_returned.is_set(), "pose write never finished"
        assert not write_failed, f"pose write raised: {write_failed[0]!r}"

        qpos_address = synchronizer._resolve_qpos_address(connection=box_connection)
        assert qpos_address is not None, "free joint is missing from the MuJoCo model"
        written_xyz = numpy.asarray(
            multi_sim.simulator._mj_data.qpos[qpos_address : qpos_address + 3],
            dtype=float,
        )
        assert numpy.allclose(written_xyz, target_xyz, atol=1e-6), (
            "pose never reached MuJoCo once the model lock was free: "
            f"qpos={written_xyz}, expected={target_xyz}"
        )
    finally:
        release_model_lock.set()
        synchronizer.stop()


def test_prebuilt_world_multiple_free_bodies_start_at_authored_poses():
    """
    Several free-jointed bodies in a prebuilt World must each keep their own authored
    ``parent_T_connection_expression`` pose when MujocoSim builds and starts the
    simulation, rather than all collapsing to the world origin.

    A single mis-set index in the keyframe qpos array (e.g. from an off-by-DOF-count
    error) could still make one body land at the wrong spot while others happen to be
    correct, so this checks four bodies at once.
    """
    box_half_size = 0.02
    ground_z = box_half_size
    offsets = {
        "cube_pos_pos": numpy.array([0.3, 0.3, ground_z]),
        "cube_neg_pos": numpy.array([-0.3, 0.3, ground_z]),
        "cube_pos_neg": numpy.array([0.3, -0.3, ground_z]),
        "cube_neg_neg": numpy.array([-0.3, -0.3, ground_z]),
    }

    world = World()
    root = Body(name=PrefixedName(name="world"))
    with world.modify_world():
        world.add_body(body=root)

        ground_plane = Body(name=PrefixedName(name="ground_plane"))
        ground_plane.collision = ShapeCollection(
            shapes=[
                Box(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        reference_frame=ground_plane
                    ),
                    scale=Scale(x=2.0, y=2.0, z=0.1),
                    color=Color.from_red_green_blue(
                        red=1.0, green=1.0, blue=0.0, opacity=1.0
                    ),
                )
            ],
            reference_frame=ground_plane,
        )
        world.add_connection(
            connection=FixedConnection(
                parent=root,
                child=ground_plane,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=-0.05, reference_frame=root
                ),
            )
        )

        for cube_name, cube_offset in offsets.items():
            cube = Body(name=PrefixedName(name=cube_name))
            cube.collision = ShapeCollection(
                shapes=[
                    Box(
                        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                            reference_frame=cube
                        ),
                        scale=Scale(
                            x=box_half_size * 2,
                            y=box_half_size * 2,
                            z=box_half_size * 2,
                        ),
                        color=Color.from_red_green_blue(
                            red=0.9, green=0.3, blue=0.3, opacity=1.0
                        ),
                    )
                ],
                reference_frame=cube,
            )
            world.add_connection(
                connection=Connection6DoF.create_with_dofs(
                    world=world,
                    parent=root,
                    child=cube,
                    parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        x=float(cube_offset[0]),
                        y=float(cube_offset[1]),
                        z=float(cube_offset[2]),
                        reference_frame=root,
                    ),
                )
            )

    multi_sim = MujocoSim(world=world, headless=headless, step_size=STEP_SIZE)
    try:
        multi_sim.start_simulation()
        time.sleep(1.0)

        positions = {
            cube_name: numpy.asarray(
                multi_sim.simulator.get_body_position(body_name=cube_name).result[:3],
                dtype=float,
            )
            for cube_name in offsets
        }

        multi_sim.stop_simulation()

        for cube_name, cube_offset in offsets.items():
            assert numpy.allclose(positions[cube_name], cube_offset, atol=1e-2), (
                f"{cube_name} did not start/settle at its authored pose: "
                f"got {positions[cube_name]}, expected {cube_offset}."
            )
    finally:
        stop_multisim_if_running(multi_sim)


# %% meshes written as glb


def _textured_tetrahedron_as_glb(directory, texture_color: tuple[int, int, int]) -> str:
    """
    Writes a tetrahedron painted with a one-coloured texture as a GLB file.

    :param directory: The directory to write the mesh and its texture into.
    :param texture_color: The colour of the texture image.
    :return: The path of the written mesh.
    """
    texture_file = directory / "wood.png"
    Image.new("RGB", (4, 4), color=texture_color).save(texture_file)
    tetrahedron = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
        faces=[[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]],
        process=False,
    )
    corner_uv = numpy.tile([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], (4, 1))
    return Mesh.from_trimesh(
        mesh=tetrahedron,
        uv=corner_uv,
        texture_file_path=str(texture_file),
        directory=directory,
        file_type=MeshFileFormat.GLB,
    ).filename


def test_meshes_written_as_glb_compile(tmp_path):
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    glb_file = Mesh.from_trimesh(
        mesh=box, directory=tmp_path, file_type=MeshFileFormat.GLB
    ).filename
    world = _world_with_meshes(visual_file=glb_file, collision_file=glb_file)
    builder = MujocoBuilder()
    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))

    model = builder.spec.compile()

    assert model.nmesh == len(builder.spec.meshes)


def test_a_textured_mesh_written_as_glb_keeps_its_texture(tmp_path):
    texture_color = (120, 60, 20)
    glb_file = _textured_tetrahedron_as_glb(tmp_path, texture_color=texture_color)
    world = _world_with_meshes(visual_file=glb_file, collision_file=glb_file)
    builder = MujocoBuilder()

    builder.build_world(world=world, file_path=str(tmp_path / "scene.xml"))

    [texture] = builder.spec.textures
    assert Image.open(texture.file).convert("RGB").getpixel((0, 0)) == texture_color


def test_textured_glb_meshes_in_one_directory_each_keep_their_own_texture(tmp_path):
    """
    Two GLB meshes whose materials have no name, lying in one directory, are each
    textured with their own image in the scene MuJoCo loads.
    """
    texture_colors = {"milk_carton": (250, 250, 250), "cereal_box": (200, 120, 0)}
    shared_directory = tmp_path / "objects"
    shared_directory.mkdir()
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        for mesh_name, texture_color in texture_colors.items():
            written_file = _textured_tetrahedron_as_glb(
                tmp_path, texture_color=texture_color
            )
            glb_file = shared_directory / f"{mesh_name}.{MeshFileFormat.GLB}"
            os.replace(written_file, glb_file)
            body = Body(
                name=PrefixedName(name=mesh_name),
                visual=ShapeCollection(
                    shapes=[Mesh(filename=str(glb_file), scale=Scale(x=1, y=1, z=1))]
                ),
            )
            world.add_kinematic_structure_entity(kinematic_structure_entity=body)
            world.add_connection(connection=FixedConnection(parent=root, child=body))
    builder = MujocoBuilder()
    scene_file = tmp_path / "scene.xml"

    builder.build_world(world=world, file_path=str(scene_file))

    model = mujoco.MjModel.from_xml_path(str(scene_file))
    rendered_colors = {}
    for mesh_name in texture_colors:
        [geom] = builder.spec.body(mesh_name).geoms
        texture_id = model.mat_texid[model.material(geom.material).id][
            mujoco.mjtTextureRole.mjTEXROLE_RGB
        ]
        texture_pixels = model.tex_data[model.tex_adr[texture_id] :]
        rendered_colors[mesh_name] = tuple(int(value) for value in texture_pixels[:3])
    assert rendered_colors == texture_colors


# %% stepped simulation


@pytest.fixture
def falling_box_world() -> World:
    world = World()
    with world.modify_world():
        root = Body(name=PrefixedName(name="root"))
        world.add_body(body=root)
        box = Body(name=PrefixedName(name="box"))
        geometry = ShapeCollection(
            shapes=[
                Box(
                    origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                        reference_frame=box
                    ),
                    scale=Scale(x=0.1, y=0.1, z=0.1),
                )
            ],
            reference_frame=box,
        )
        box.collision, box.visual = geometry, geometry
        world.add_connection(
            connection=Connection6DoF.create_with_dofs(
                world=world,
                parent=root,
                child=box,
                parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                    z=1.0, reference_frame=root
                ),
            )
        )
    return world


def test_stepping_before_start_raises(falling_box_world):
    multi_sim = MujocoSim(world=falling_box_world, headless=headless)

    with pytest.raises(SimulationNotStartedError):
        multi_sim.step_simulation(duration=timedelta(milliseconds=100))


def test_a_stepped_simulation_advances_exactly_the_requested_time(falling_box_world):
    """
    A box dropped from a metre falls under gravity exactly as far as the requested steps
    add up to, and no physics thread advances it in between.
    """
    multi_sim = MujocoSim(world=falling_box_world, headless=headless)
    duration = timedelta(milliseconds=500)

    multi_sim.start_stepped_simulation()
    try:
        multi_sim.step_simulation(duration=duration)
        height = multi_sim.simulator.get_body_position(body_name="box").result[2]
    finally:
        stop_multisim_if_running(multi_sim)

    fallen = 0.5 * 9.81 * duration.total_seconds() ** 2
    assert height == pytest.approx(1.0 - fallen, abs=0.01)


def test_a_stepped_simulation_hands_its_state_to_the_world_once_per_step(
    falling_box_world,
):
    multi_sim = MujocoSim(world=falling_box_world, headless=headless)
    multi_sim.start_stepped_simulation()
    counter = StateChangeCounter(_world=falling_box_world)
    try:
        multi_sim.step_simulation(duration=timedelta(milliseconds=100))
    finally:
        counter.stop()
        stop_multisim_if_running(multi_sim)

    assert counter.count == 1


def test_the_world_holds_the_state_a_stepped_simulation_reached(falling_box_world):
    multi_sim = MujocoSim(world=falling_box_world, headless=headless)
    multi_sim.start_stepped_simulation()
    try:
        multi_sim.step_simulation(duration=timedelta(milliseconds=100))
        simulated_height = multi_sim.simulator.get_body_position(
            body_name="box"
        ).result[2]
    finally:
        stop_multisim_if_running(multi_sim)

    box = falling_box_world.get_body_by_name(name="box")
    assert box.global_pose.to_np()[2, 3] == pytest.approx(simulated_height)


# %% meshes over MuJoCo's face limit


def _build_body_with_meshes(tmp_path, visual_mesh: str, collision_mesh: str):
    """
    :return: The model compiled from :func:`_world_with_meshes`.
    """
    builder = MujocoBuilder()
    builder.build_world(
        world=_world_with_meshes(
            visual_file=visual_mesh, collision_file=collision_mesh
        ),
        file_path=str(tmp_path / "scene.xml"),
    )
    return builder.spec.compile()


def _write_sphere_mesh(directory, file_name: str, subdivisions: int) -> str:
    """
    :return: The path of a sphere mesh with ``20 * 4 ** subdivisions`` faces.
    """
    directory.mkdir(parents=True, exist_ok=True)
    mesh_file = str(directory / file_name)
    trimesh.creation.icosphere(subdivisions=subdivisions).export(mesh_file)
    return mesh_file


def test_a_visual_mesh_over_mujocos_face_limit_is_decimated_below_it(tmp_path):
    """
    MuJoCo refuses an STL file with more faces than its limit; a visual mesh that has
    more is drawn from a decimated copy, its collision mesh stays as it is.
    """
    visual = _write_sphere_mesh(tmp_path / "visual", "dense.stl", subdivisions=7)
    collision = _write_sphere_mesh(tmp_path / "collision", "coarse.stl", 2)

    model = _build_body_with_meshes(tmp_path, visual, collision)

    face_counts = sorted(int(count) for count in model.mesh_facenum)
    assert face_counts[0] == len(trimesh.load(collision).faces)
    assert face_counts[1] <= MujocoBuilder.mesh_face_limit
    assert face_counts[1] > MujocoBuilder.mesh_face_limit // 2


def test_a_visual_mesh_within_mujocos_face_limit_is_left_as_it_is(tmp_path):
    visual = _write_sphere_mesh(tmp_path / "visual", "fine.stl", subdivisions=5)
    collision = _write_sphere_mesh(tmp_path / "collision", "coarse.stl", 2)

    model = _build_body_with_meshes(tmp_path, visual, collision)

    assert sorted(int(count) for count in model.mesh_facenum) == sorted(
        [len(trimesh.load(collision).faces), len(trimesh.load(visual).faces)]
    )
