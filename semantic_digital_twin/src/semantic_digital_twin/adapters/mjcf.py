"""
Parsing of MuJoCo MJCF files into a world.
"""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass, field
from datetime import timedelta
from functools import cached_property

import mujoco
import numpy
import trimesh
from scipy.spatial.transform import Rotation
from typing_extensions import Self
from xml.etree import ElementTree as ET

from semantic_digital_twin.adapters.multi_sim import (
    ContactCategories,
    MujocoActuator,
    GeomVisibilityAndCollisionType,
    MujocoCamera,
    MujocoContactDimensionality,
    MujocoEquality,
    MujocoGeom,
    MujocoBody,
    MujocoJoint,
    MujocoLight,
    MujocoTendon,
)
from semantic_digital_twin.adapters.package_resolver import PackageUriResolver
from semantic_digital_twin.world_source import WorldModelParser
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import WorldEntityNotFoundError
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    RotationMatrix,
    Point3Dimensional,
    Vector3Dimensional,
)
from semantic_digital_twin.world import World, Body
from semantic_digital_twin.world_description.connection_properties import JointDynamics
from semantic_digital_twin.world_description.connections import (
    ScrewAxisConnection,
    FixedConnection,
    Connection6DoF,
)
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedom,
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.contact import (
    ContactFriction,
    ContactImpedance,
    ContactParameters,
    ContactStiffness,
)
from semantic_digital_twin.world_description.geometry import (
    Box,
    Sphere,
    Cylinder,
    Scale,
    Shape,
    Mesh,
    Texture,
)
from krrood_image.color import Color
from semantic_digital_twin.world_description.inertial_properties import (
    Inertial,
    InertiaTensor,
    PrincipalMoments,
    PrincipalAxes,
)
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import (
    Actuator,
    GravityCompensation,
)

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class MJCFParser(WorldModelParser):
    """
    Class to parse an MJCF file and convert it into a World object.
    """

    file_path: str
    """
    The file path of the scene.
    """

    mimic_joints: dict[str, str] = field(default_factory=dict)
    """
    A dictionary mapping joint names to the names of the joints they mimic.
    """

    prefix: str | None = None
    """
    The prefix for every name used in this world.
    """

    default_joint_velocity_limit: float = 1.0
    """
    Velocity magnitude every limited joint is parsed with, in radian or meter per
    second.

    MJCF describes no velocity limit on a joint, so one is supplied here, applied
    symmetrically about zero the way :mod:`semantic_digital_twin.adapters.urdf` reads
    the URDF limit.
    """

    def __post_init__(self) -> None:
        """
        Resolves the package URIs of the file and its meshes and loads the MuJoCo spec.
        """
        package_uri_resolver = PackageUriResolver()
        if package_uri_resolver.supports(uri=self.file_path):
            self.file_path = package_uri_resolver.resolve(uri=self.file_path)
        if self.prefix is None:
            self.prefix = os.path.basename(self.file_path).split(".")[0]
        self.spec: mujoco.MjSpec = mujoco.MjSpec.from_file(self.file_path)
        for mesh in self.spec.meshes:
            # MuJoCo 4 shortens the ``//`` of a ``package://`` URI in a file path to ``/``.
            if mesh.file.startswith("package:/"):
                mesh.file = package_uri_resolver.resolve(
                    uri="package://" + mesh.file.removeprefix("package:").lstrip("/")
                )

    @cached_property
    def resolved_document(self) -> ET.Element:
        """
        The scene's XML document with its includes and defaults resolved, as MuJoCo
        writes it back out.

        .. warning:: Building it compiles the whole scene, loading every mesh and
            texture the scene refers to.
        """
        return ET.fromstring(self.spec.to_xml())

    @classmethod
    def from_file(
        cls,
        *,
        file_path: str,
        prefix: str | None = None,
        mimic_joints: dict[str, str] | None = None,
        use_visual_as_collision_backup: bool = False,
    ) -> Self:
        """
        Creates a parser for a scene file.

        :param file_path: The path of the file to parse.
        :param prefix: The prefix for every name used in this world.
        :param mimic_joints: A mapping of joint names to the names of the joints they
            mimic.
        :param use_visual_as_collision_backup: Whether a body with no geom that takes
            part in contact collides with the geoms it does have.
        :return: A parser for the world described by that file.
        """
        return cls(
            file_path=file_path,
            mimic_joints=mimic_joints or {},
            prefix=prefix,
            use_visual_as_collision_backup=use_visual_as_collision_backup,
        )

    @classmethod
    def from_xml_string(
        cls, *, xml_string: str, use_visual_as_collision_backup: bool = False
    ) -> Self:
        """
        Creates a parser for a scene held in memory, by way of a temporary file.

        :param xml_string: The MJCF document to parse.
        :param use_visual_as_collision_backup: Whether a body with no geom that takes
            part in contact collides with the geoms it does have.
        :return: A parser for the world described by that document.
        """
        # A file of its own, so that parsers created at the same time, e.g. by parallel
        # test workers, never overwrite each other's scene.
        file_descriptor, file_path = tempfile.mkstemp(prefix="scene_", suffix=".xml")
        with os.fdopen(file_descriptor, "w") as f:
            f.write(xml_string)
        return cls(
            file_path=file_path,
            use_visual_as_collision_backup=use_visual_as_collision_backup,
        )

    def create_world(self) -> World:
        self.world = World()
        worldbody: mujoco.MjsBody = self.spec.worldbody
        self._name_unnamed_bodies()
        with self.world.modify_world():
            self.parse_equalities()
            self.parse_tendons()

            root = Body(name=PrefixedName(name=worldbody.name))
            self.world.add_body(body=root)
            self._apply_geoms_to_body(mujoco_body=worldbody, body=root)

            for mujoco_body in worldbody.bodies:
                self.parse_body(mujoco_body=mujoco_body)

            for mujoco_body in self.spec.bodies[1:]:
                self.parse_joints(mujoco_body=mujoco_body)

            for mujoco_camera in self.spec.cameras:
                self.parse_camera(mujoco_camera=mujoco_camera)

            for mujoco_light in self.spec.lights:
                self.parse_light(mujoco_light=mujoco_light)

            for mujoco_actuator in self.spec.actuators:
                self.parse_actuator(mujoco_actuator=mujoco_actuator)

        return self.world

    def _name_unnamed_bodies(self) -> None:
        """
        Name every unnamed body of the scene after its parent, uniquely, since the world
        tells its bodies apart by name.
        """
        taken = {mujoco_body.name for mujoco_body in self.spec.bodies}
        for mujoco_body in self.spec.bodies[1:]:
            if mujoco_body.name:
                continue
            index = 0
            while f"{mujoco_body.parent.name}_body_{index}" in taken:
                index += 1
            mujoco_body.name = f"{mujoco_body.parent.name}_body_{index}"
            taken.add(mujoco_body.name)

    @staticmethod
    def _compose_frame_chain(
        *,
        entity: mujoco.MjsBody | mujoco.MjsGeom,
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Compose the transform from the entity's enclosing body down through any nested
        MJCF ``<frame>`` wrappers to the entity's own local frame.

        MJCF ``<frame>`` elements add an extra coordinate system between a body
        and its children without creating a new body. ``mujoco.MjSpec`` preserves
        them: ``geom.frame`` / ``body.frame`` is the immediate parent frame (or
        ``None``), and ``geom.pos`` / ``body.pos`` are expressed relative to that
        frame. The returned matrix is therefore ``body_T_leafFrame`` (identity if
        the entity is not inside any frame).

        MuJoCo folds frames into their children while compiling, so this composition is
        only needed because the parser reads the editable ``MjSpec`` rather than the
        compiled ``MjModel``.
        """
        chain = []
        frame = entity.frame
        while frame is not None:
            chain.append(frame)
            frame = frame.frame
        result = HomogeneousTransformationMatrix3Dimensional()
        for frame in reversed(chain):
            frame_quat = numpy.asarray(frame.quat, dtype=float)
            frame_quat = frame_quat / numpy.linalg.norm(frame_quat)
            frame_transform = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
                    pos_x=frame.pos[0],
                    pos_y=frame.pos[1],
                    pos_z=frame.pos[2],
                    quat_w=frame_quat[0],
                    quat_x=frame_quat[1],
                    quat_y=frame_quat[2],
                    quat_z=frame_quat[3],
                )
            )
            result = result @ frame_transform
        return result

    def _apply_geoms_to_body(self, *, mujoco_body: mujoco.MjsBody, body: Body) -> None:
        """
        Parse geoms of a Mujoco body and attach them as visual/collision shapes to a
        Body.

        A body counts as having no collision geometry when every one of its geoms is
        excluded from contact through ``contype=0`` and ``conaffinity=0``, which is when
        :attr:`use_visual_as_collision_backup` lets those geoms collide instead.

        :param mujoco_body: The Mujoco body whose geoms to parse.
        :param body: The semdt Body to attach the shapes to.
        """
        visuals = []
        contact_shapes = []
        contact_excluded_shapes = []
        for mujoco_geom in mujoco_body.geoms:
            shape = self.parse_geom(mujoco_geom=mujoco_geom)
            shape.origin.reference_frame = body
            sliding, torsional, rolling = mujoco_geom.friction.tolist()
            minimum, maximum, width, midpoint, power = mujoco_geom.solimp.tolist()
            shape.add_simulator_property(
                simulator_property=ContactParameters(
                    friction=MujocoContactDimensionality(
                        mujoco_geom.condim
                    ).acting_friction(
                        friction=ContactFriction(
                            sliding=sliding, torsional=torsional, rolling=rolling
                        )
                    ),
                    stiffness=ContactStiffness(
                        time_constant=timedelta(seconds=mujoco_geom.solref[0]),
                        damping_ratio=mujoco_geom.solref[1],
                    ),
                    impedance=ContactImpedance(
                        minimum=minimum,
                        maximum=maximum,
                        width=width,
                        midpoint=midpoint,
                        power=power,
                    ),
                )
            )
            shape.add_simulator_property(
                simulator_property=MujocoGeom(
                    contact_type=ContactCategories(mujoco_geom.contype),
                    contact_affinity=ContactCategories(mujoco_geom.conaffinity),
                )
            )
            takes_part_in_contact = (
                mujoco_geom.contype != 0 or mujoco_geom.conaffinity != 0
            )
            if takes_part_in_contact:
                contact_shapes.append(shape)
            else:
                contact_excluded_shapes.append(shape)
            if mujoco_geom.group in [
                GeomVisibilityAndCollisionType.VISIBLE_AND_COLLIDABLE_1,
                GeomVisibilityAndCollisionType.VISIBLE_AND_COLLIDABLE_2,
                GeomVisibilityAndCollisionType.ONLY_VISIBLE,
            ]:
                visuals.append(shape)
        collisions = contact_shapes
        if not collisions and self.use_visual_as_collision_backup:
            collisions = contact_excluded_shapes
        body.visual = ShapeCollection(shapes=visuals, reference_frame=body)
        body.collision = ShapeCollection(shapes=collisions, reference_frame=body)

    def parse_body(self, *, mujoco_body: mujoco.MjsBody) -> None:
        """
        Parse a Mujoco body and add it to the world.

        :param mujoco_body: The Mujoco body to parse.
        """
        body = Body(name=PrefixedName(name=mujoco_body.name))
        self._apply_geoms_to_body(mujoco_body=mujoco_body, body=body)
        body.inertial = self.parse_inertial(mujoco_body=mujoco_body)
        if mujoco_body.gravcomp != 0.0:
            body.add_simulator_property(
                simulator_property=GravityCompensation(
                    fraction=float(mujoco_body.gravcomp)
                )
            )
        body.add_simulator_property(
            simulator_property=MujocoBody(motion_capture=mujoco_body.mocap)
        )
        self.world.add_kinematic_structure_entity(kinematic_structure_entity=body)
        for mujoco_child_body in mujoco_body.bodies:
            self.parse_body(mujoco_body=mujoco_child_body)

    def parse_inertial(self, *, mujoco_body: mujoco.MjsBody) -> Inertial | None:
        """
        Parse the inertial properties of a Mujoco body.

        :param mujoco_body: The Mujoco body to parse.
        :return: The Inertial properties of the body, or None if not applicable.
        """
        if numpy.isclose(mujoco_body.mass, 0.0) or numpy.isnan(mujoco_body.ipos).any():
            return None

        full_inertia = mujoco_body.fullinertia
        if not numpy.isnan(full_inertia).any():
            inertia_tensor = InertiaTensor.from_values(
                ixx=full_inertia[0],
                iyy=full_inertia[1],
                izz=full_inertia[2],
                ixy=full_inertia[3],
                ixz=full_inertia[4],
                iyz=full_inertia[5],
            )
        else:
            principal_moments = PrincipalMoments.from_values(
                i1=mujoco_body.inertia[0],
                i2=mujoco_body.inertia[1],
                i3=mujoco_body.inertia[2],
            )
            principal_axes = PrincipalAxes.from_rotation_matrix(
                rotation_matrix=RotationMatrix(
                    data=Rotation.from_quat(
                        mujoco_body.iquat, scalar_first=True
                    ).as_matrix()
                )
            )
            inertia_tensor = InertiaTensor.from_principal_moments_and_axes(
                moments=principal_moments,
                axes=principal_axes,
            )

        return Inertial(
            mass=mujoco_body.mass,
            center_of_mass=Point3Dimensional.from_iterable(data=mujoco_body.ipos),
            inertia=inertia_tensor,
        )

    def parse_joints(self, *, mujoco_body: mujoco.MjsBody) -> None:
        """
        Parse the joints of a Mujoco body and add them to the world.

        :param mujoco_body: The Mujoco body whose joints to parse.
        """
        for mujoco_joint in mujoco_body.joints:
            self.parse_joint(
                parent_name=mujoco_body.parent.name,
                child_name=mujoco_body.name,
                mujoco_joint=mujoco_joint,
            )
        if len(mujoco_body.joints) == 0:
            body_pos = mujoco_body.pos
            body_quat = mujoco_body.quat
            body_quat /= numpy.linalg.norm(body_quat)
            frame_to_body_transform = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
                    pos_x=body_pos[0],
                    pos_y=body_pos[1],
                    pos_z=body_pos[2],
                    quat_w=body_quat[0],
                    quat_x=body_quat[1],
                    quat_y=body_quat[2],
                    quat_z=body_quat[3],
                )
            )
            parent_body_to_child_body_transform = (
                self._compose_frame_chain(entity=mujoco_body) @ frame_to_body_transform
            )
            parent_body = self.world.get_kinematic_structure_entity_by_name(
                name=mujoco_body.parent.name
            )
            child_body = self.world.get_kinematic_structure_entity_by_name(
                name=mujoco_body.name
            )
            self.world.add_connection(
                connection=FixedConnection(
                    parent=parent_body,
                    child=child_body,
                    parent_T_connection_expression=parent_body_to_child_body_transform,
                )
            )

    def _resolve_primitive_texture(
        self, *, mujoco_geom: mujoco.MjsGeom
    ) -> Texture | None:
        """
        Resolves the texture a primitive (box/sphere/cylinder/plane) geom's ``material``
        references, if any. Mesh geoms resolve their texture separately, as part of
        their own trimesh visual (see the ``mjGEOM_MESH`` case in :meth:`parse_geom`).

        :param mujoco_geom: The Mujoco geometry whose material to resolve a texture
            from.
        :return: The resolved texture, or ``None`` if the geom has no material, its
            material has no texture, or the texture file cannot be found on disk.
        """
        if not mujoco_geom.material:
            return None
        mujoco_material: mujoco.MjsMaterial | None = self.spec.material(
            mujoco_geom.material
        )
        if mujoco_material is None or not mujoco_material.textures[1]:
            return None
        mujoco_texture: mujoco.MjsTexture | None = self.spec.texture(
            mujoco_material.textures[1]
        )
        if mujoco_texture is None:
            return None
        texturedir = os.path.join(os.path.dirname(self.file_path), self.spec.texturedir)
        texture_file_path = os.path.join(texturedir, mujoco_texture.file)
        if not os.path.isfile(texture_file_path):
            return None
        return Texture(
            file_path=texture_file_path,
            repeat=tuple(mujoco_material.texrepeat.tolist()),
            uniform=bool(mujoco_material.texuniform),
        )

    def parse_geom(self, *, mujoco_geom: mujoco.MjsGeom) -> Shape:
        """
        Parse a Mujoco geometry and convert it into a Shape object.

        :param mujoco_geom: The Mujoco geometry to parse.
        :return: The Shape object representing the geometry.
        """
        geom_pos = mujoco_geom.pos
        geom_quat = mujoco_geom.quat
        geom_quat /= numpy.linalg.norm(geom_quat)
        frame_to_geom_transform = (
            HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
                pos_x=geom_pos[0],
                pos_y=geom_pos[1],
                pos_z=geom_pos[2],
                quat_w=geom_quat[0],
                quat_x=geom_quat[1],
                quat_y=geom_quat[2],
                quat_z=geom_quat[3],
            )
        )
        origin_transform = (
            self._compose_frame_chain(entity=mujoco_geom) @ frame_to_geom_transform
        )
        size = mujoco_geom.size * 2
        for i in range(len(size)):
            if numpy.isclose(size[i], 0.0):
                size[i] = 100.0  # Handle infinite size
        red, green, blue, opacity = mujoco_geom.rgba
        color = Color.from_red_green_blue(
            red=red, green=green, blue=blue, opacity=opacity
        )
        match mujoco_geom.type:
            case mujoco.mjtGeom.mjGEOM_PLANE:
                return Box(
                    origin=origin_transform,
                    scale=Scale(x=size[0], y=size[1], z=0.0),
                    color=color,
                    texture=self._resolve_primitive_texture(mujoco_geom=mujoco_geom),
                )
            case mujoco.mjtGeom.mjGEOM_BOX:
                return Box(
                    origin=origin_transform,
                    scale=Scale(x=size[0], y=size[1], z=size[2]),
                    color=color,
                    texture=self._resolve_primitive_texture(mujoco_geom=mujoco_geom),
                )
            case mujoco.mjtGeom.mjGEOM_SPHERE:
                return Sphere(
                    origin=origin_transform,
                    radius=size[0] / 2,
                    color=color,
                    texture=self._resolve_primitive_texture(mujoco_geom=mujoco_geom),
                )
            case mujoco.mjtGeom.mjGEOM_CYLINDER:
                return Cylinder(
                    origin=origin_transform,
                    width=size[0],
                    height=size[1],
                    color=color,
                    texture=self._resolve_primitive_texture(mujoco_geom=mujoco_geom),
                )
            case mujoco.mjtGeom.mjGEOM_ELLIPSOID:
                # No dedicated Shape exists for an ellipsoid (unlike a sphere, its
                # three semi-axes need not be equal), so it is approximated by a unit
                # sphere mesh stretched to the geom's three diameters instead.
                unit_sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.5)
                unit_sphere.apply_scale(size)
                ellipsoid = Mesh.from_trimesh(mesh=unit_sphere, origin=origin_transform)
                ellipsoid.color = color
                return ellipsoid
            case mujoco.mjtGeom.mjGEOM_MESH:
                mujoco_mesh: mujoco.MjsMesh = self.spec.mesh(mujoco_geom.meshname)
                meshdir = os.path.join(
                    os.path.dirname(self.file_path), self.spec.meshdir
                )
                filename = str(os.path.join(meshdir, mujoco_mesh.file))
                mujoco_material: mujoco.MjsMaterial = self.spec.material(
                    mujoco_geom.material
                )
                meshscale = Scale(
                    x=mujoco_mesh.scale[0],
                    y=mujoco_mesh.scale[1],
                    z=mujoco_mesh.scale[2],
                )
                reference_orientation = mujoco_mesh.refquat / numpy.linalg.norm(
                    mujoco_mesh.refquat
                )
                file_T_mesh = (
                    HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
                        pos_x=mujoco_mesh.refpos[0],
                        pos_y=mujoco_mesh.refpos[1],
                        pos_z=mujoco_mesh.refpos[2],
                        quat_w=reference_orientation[0],
                        quat_x=reference_orientation[1],
                        quat_y=reference_orientation[2],
                        quat_z=reference_orientation[3],
                    )
                )
                if mujoco_material is None:
                    return Mesh(
                        filename=filename,
                        origin=origin_transform,
                        color=color,
                        scale=meshscale,
                        file_T_mesh=file_T_mesh,
                    )
                else:
                    texture_name = mujoco_material.textures[1]
                    mujoco_texture: mujoco.MjsTexture = self.spec.texture(texture_name)
                    if mujoco_texture is None:
                        red, green, blue, opacity = mujoco_material.rgba
                        color = Color.from_red_green_blue(
                            red=red, green=green, blue=blue, opacity=opacity
                        )
                        return Mesh(
                            filename=filename,
                            origin=origin_transform,
                            color=color,
                            scale=meshscale,
                            file_T_mesh=file_T_mesh,
                        )
                    texturedir = os.path.join(
                        os.path.dirname(self.file_path), self.spec.texturedir
                    )
                    texture_file_path = os.path.join(texturedir, mujoco_texture.file)
                    if os.path.isfile(texture_file_path):
                        return Mesh.from_file(
                            file_path=filename,
                            origin=origin_transform,
                            color=color,
                            texture_file_path=texture_file_path,
                            scale=meshscale,
                            file_T_mesh=file_T_mesh,
                        )
                    else:
                        return Mesh(
                            filename=filename,
                            origin=origin_transform,
                            color=color,
                            scale=meshscale,
                            file_T_mesh=file_T_mesh,
                        )

        raise NotImplementedError(f"Geometry type {mujoco_geom.type} not implemented.")

    def parse_joint(
        self,
        *,
        parent_name: str,
        child_name: str,
        mujoco_joint: mujoco.MjsJoint | None = None,
    ):
        """
        Parse a Mujoco joint and add it to the world.

        :param parent_name: The name of the parent body.
        :param child_name: The name of the child body.
        :param mujoco_joint: The Mujoco joint to parse. If None, a fixed connection is
            created.
        """
        parent_body = self.world.get_kinematic_structure_entity_by_name(
            name=parent_name
        )
        child_body = self.world.get_kinematic_structure_entity_by_name(name=child_name)
        if mujoco_joint is None:
            connection = FixedConnection(parent=parent_body, child=child_body)
        else:
            mujoco_child_body = self.spec.body(child_name)
            child_body_pos = mujoco_child_body.pos
            child_body_quat = mujoco_child_body.quat
            child_body_quat /= numpy.linalg.norm(child_body_quat)
            frame_to_child_body_transform = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
                    pos_x=child_body_pos[0],
                    pos_y=child_body_pos[1],
                    pos_z=child_body_pos[2],
                    quat_w=child_body_quat[0],
                    quat_x=child_body_quat[1],
                    quat_y=child_body_quat[2],
                    quat_z=child_body_quat[3],
                )
            )
            parent_body_to_child_body_transform = (
                self._compose_frame_chain(entity=mujoco_child_body)
                @ frame_to_child_body_transform
            )
            child_body_to_joint_transform = (
                HomogeneousTransformationMatrix3Dimensional.from_xyz_quaternion(
                    pos_x=mujoco_joint.pos[0],
                    pos_y=mujoco_joint.pos[1],
                    pos_z=mujoco_joint.pos[2],
                )
            )
            parent_body_to_joint_transform = (
                parent_body_to_child_body_transform @ child_body_to_joint_transform
            )
            if mujoco_joint.type == mujoco.mjtJoint.mjJNT_FREE:
                connection = Connection6DoF.create_with_dofs(
                    world=self.world,
                    parent=parent_body,
                    child=child_body,
                    parent_T_connection_expression=parent_body_to_joint_transform,
                )
            else:
                joint_to_child_body_transform = child_body_to_joint_transform.inverse()
                joint_axis = Vector3Dimensional(
                    mujoco_joint.axis[0], mujoco_joint.axis[1], mujoco_joint.axis[2]
                )
                # MuJoCo scales the axis to unit length when it compiles the model.
                joint_axis.scale(a=1)
                dof = self.parse_dof(mujoco_joint=mujoco_joint)
                joint_dynamics = JointDynamics(
                    armature=mujoco_joint.armature,
                    dry_friction=mujoco_joint.frictionloss,
                    damping=(
                        mujoco_joint.damping
                        if mujoco.mj_version() < 3007000
                        else mujoco_joint.damping[0]
                    ),
                )
                if mujoco_joint.type == mujoco.mjtJoint.mjJNT_HINGE:
                    screw_axis = ScrewAxisConnection.create_revolute_screw_axis(
                        axis=joint_axis
                    )
                elif mujoco_joint.type == mujoco.mjtJoint.mjJNT_SLIDE:
                    screw_axis = ScrewAxisConnection.create_prismatic_screw_axis(
                        axis=joint_axis
                    )
                else:
                    raise NotImplementedError(
                        f"Joint type {mujoco_joint.type} not implemented yet."
                    )
                connection = ScrewAxisConnection(
                    name=PrefixedName(name=mujoco_joint.name),
                    parent=parent_body,
                    child=child_body,
                    parent_T_connection_expression=parent_body_to_joint_transform,
                    connection_T_child_expression=joint_to_child_body_transform,
                    raw_dof=dof,
                    dynamics=joint_dynamics,
                    screw_axis=screw_axis,
                )
                connection.add_simulator_property(
                    simulator_property=MujocoJoint(
                        stiffness=(
                            [mujoco_joint.stiffness]
                            if mujoco.mj_version() < 3007000
                            else mujoco_joint.stiffness.tolist()
                        ),
                        actuator_force_range=mujoco_joint.actfrcrange.tolist(),
                    )
                )
        self.world.add_connection(connection=connection)

    def parse_dof(self, *, mujoco_joint: mujoco.MjsJoint) -> DegreeOfFreedom:
        """
        Parse a Mujoco joint and return the corresponding DegreeOfFreedom.

        :param mujoco_joint: The Mujoco joint to parse.
        :return: The DegreeOfFreedom corresponding to the joint.
        """
        dof_name = mujoco_joint.name
        try:
            return self.world.get_degree_of_freedom_by_name(name=dof_name)
        except WorldEntityNotFoundError:
            if dof_name in self.mimic_joints:
                dof_name = self.mimic_joints[dof_name]
            if (
                mujoco_joint.range is None
                or mujoco_joint.range[0] == 0
                and mujoco_joint.range[1] == 0
            ):
                dof = DegreeOfFreedom(
                    name=PrefixedName(name=dof_name),
                )
            else:
                dof = DegreeOfFreedom(
                    name=PrefixedName(name=dof_name),
                    # MJCF has no velocity limit on a joint, so a default is supplied.
                    limits=DegreeOfFreedomLimits.from_position_range_and_speed(
                        lower_position=float(mujoco_joint.range[0]),
                        upper_position=float(mujoco_joint.range[1]),
                        maximum_speed=self.default_joint_velocity_limit,
                    ),
                )
            self.world.add_degree_of_freedom(dof=dof)
            return dof

    def parse_actuator(self, *, mujoco_actuator: mujoco.MjsActuator) -> None:
        """
        Parse a Mujoco actuator and add it to the world.

        :param mujoco_actuator: The Mujoco actuator to parse.
        """
        actuator_name = mujoco_actuator.name
        if mujoco_actuator.trntype not in [
            mujoco.mjtTrn.mjTRN_JOINT,
            mujoco.mjtTrn.mjTRN_TENDON,
        ]:
            print(
                f"Warning: Actuator {actuator_name} has trntype {mujoco_actuator.trntype}, which is not supported. Skipping actuator."
            )
            return
        actuator = Actuator(name=PrefixedName(name=actuator_name))
        if mujoco_actuator.trntype == mujoco.mjtTrn.mjTRN_JOINT:
            joint_name = mujoco_actuator.target
            connection = self.world.get_connection_by_name(name=joint_name)
            dofs = list(connection.dofs)
            assert len(dofs) == 1, (
                f"Actuator {actuator_name} is associated with joint {joint_name} which has {len(connection.dofs)} DOFs, but only single-DOF joints are supported for actuators."
            )
            actuator.add_dof(dof=dofs[0])
        else:
            actuator.add_dof(
                dof=self.world.get_degree_of_freedom_by_name(
                    name=mujoco_actuator.target
                )
            )
        actuator.add_simulator_property(
            simulator_property=MujocoActuator(
                activation_limited=mujoco_actuator.actlimited,
                activation_range=[*mujoco_actuator.actrange],
                control_limited=mujoco_actuator.ctrllimited,
                control_range=[*mujoco_actuator.ctrlrange],
                force_limited=mujoco_actuator.forcelimited,
                force_range=[*mujoco_actuator.forcerange],
                bias_parameters=[*mujoco_actuator.biasprm],
                bias_type=mujoco_actuator.biastype,
                dynamics_parameters=[*mujoco_actuator.dynprm],
                dynamics_type=mujoco_actuator.dyntype,
                gain_parameters=[*mujoco_actuator.gainprm],
                gain_type=mujoco_actuator.gaintype,
            )
        )
        self.world.add_actuator(actuator=actuator)

    def parse_camera(self, *, mujoco_camera: mujoco.MjsCamera) -> None:
        """
        Attach the MuJoCo camera to its parent body as a simulator property.
        """
        camera_name = mujoco_camera.name
        resolution = (
            [1, 1]
            if numpy.isnan(mujoco_camera.resolution).any()
            else mujoco_camera.resolution.tolist()
        )
        focal_length = (
            [0, 0]
            if numpy.isnan(mujoco_camera.focal_length).any()
            else mujoco_camera.focal_length.tolist()
        )
        focal_pixel = (
            [0, 0]
            if numpy.isnan(mujoco_camera.focal_pixel).any()
            else mujoco_camera.focal_pixel.astype(int).tolist()
        )
        principal_length = (
            [0, 0]
            if numpy.isnan(mujoco_camera.principal_length).any()
            else mujoco_camera.principal_length.tolist()
        )
        principal_pixel = (
            [0, 0]
            if numpy.isnan(mujoco_camera.principal_pixel).any()
            else mujoco_camera.principal_pixel.astype(int).tolist()
        )
        sensor_size = (
            [0, 0]
            if numpy.isnan(mujoco_camera.sensor_size).any()
            else mujoco_camera.sensor_size.tolist()
        )
        pos = (
            [0, 0, 0]
            if numpy.isnan(mujoco_camera.pos).any()
            else mujoco_camera.pos.tolist()
        )
        quat = (
            [1, 0, 0, 0]
            if numpy.isnan(mujoco_camera.quat).any()
            else mujoco_camera.quat.tolist()
        )

        body_name = mujoco_camera.parent.name
        body = self.world.get_body_by_name(name=body_name)
        body.add_simulator_property(
            simulator_property=MujocoCamera(
                body=body,
                name=camera_name,
                mode=mujoco_camera.mode,
                orthographic=(
                    mujoco_camera.orthographic
                    if mujoco.mj_version() < 3005000
                    else False
                ),
                fovy=mujoco_camera.fovy,
                resolution=resolution,
                focal_length=focal_length,
                focal_pixel=focal_pixel,
                principal_length=principal_length,
                principal_pixel=principal_pixel,
                sensor_size=sensor_size,
                inter_pupilary_distance=mujoco_camera.ipd,
                position=pos,
                quaternion=quat,
            )
        )

    def parse_light(self, *, mujoco_light: mujoco.MjsLight) -> None:
        """
        Parse a Mujoco light and attach it to its parent body.

        :param mujoco_light: The Mujoco light to parse.
        """
        body_name = mujoco_light.parent.name
        body = self.world.get_body_by_name(name=body_name)
        body.add_simulator_property(
            simulator_property=MujocoLight(
                body=body,
                name=mujoco_light.name,
                mode=mujoco_light.mode,
                directional=mujoco_light.type
                == mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
                active=bool(mujoco_light.active),
                cast_shadow=bool(mujoco_light.castshadow),
                position=mujoco_light.pos.tolist(),
                direction=mujoco_light.dir.tolist(),
                ambient=mujoco_light.ambient.tolist(),
                diffuse=mujoco_light.diffuse.tolist(),
                specular=mujoco_light.specular.tolist(),
                attenuation=mujoco_light.attenuation.tolist(),
                cutoff=mujoco_light.cutoff,
                exponent=mujoco_light.exponent,
                bulb_radius=mujoco_light.bulbradius,
            )
        )

    def parse_equalities(self) -> None:
        """
        Record the joint equalities of the MuJoCo model as mimic joints, and add its
        weld and connect equalities to the world as simulator properties; skip any other
        kind.
        """
        self.mimic_joints = {}
        equality: mujoco.MjsEquality
        for equality in self.spec.equalities:
            match equality.type:
                case mujoco.mjtEq.mjEQ_JOINT:
                    self.mimic_joints[equality.name2] = equality.name1
                case mujoco.mjtEq.mjEQ_WELD:
                    self.world.add_simulator_property(
                        simulator_property=MujocoEquality(
                            type=mujoco.mjtEq.mjEQ_WELD,
                            object_type=mujoco.mjtObj.mjOBJ_BODY,
                            name_1=equality.name1,
                            name_2=equality.name2,
                            data=equality.data.tolist(),
                        )
                    )
                case mujoco.mjtEq.mjEQ_CONNECT:
                    self.world.add_simulator_property(
                        simulator_property=MujocoEquality(
                            type=mujoco.mjtEq.mjEQ_CONNECT,
                            object_type=mujoco.mjtObj.mjOBJ_BODY,
                            name_1=equality.name1,
                            name_2=equality.name2,
                            data=equality.data.tolist(),
                        )
                    )
                case _:
                    logger.warning(
                        f"Equality of type {equality.type} not supported yet. Skipping."
                    )

    def parse_tendons(self) -> None:
        """
        Add a degree of freedom for every tendon of the scene, carrying the tendon's
        MuJoCo properties and the coefficient of every joint a fixed tendon couples.
        """
        tendon: mujoco.MjsTendon
        for tendon in self.spec.tendons:
            joints = {
                joint.get("joint"): float(joint.get("coef"))
                for joint in self.resolved_document.findall(
                    f".//tendon/fixed[@name='{tendon.name}']/joint"
                )
            }
            dof = DegreeOfFreedom(
                name=PrefixedName(name=tendon.name),
            )
            red, green, blue, opacity = tendon.rgba
            self.world.add_degree_of_freedom(dof=dof)
            self.world.add_simulator_property(
                simulator_property=MujocoTendon(
                    name=tendon.name,
                    actuator_force_limited=tendon.actfrclimited,
                    actuator_force_range=tendon.actfrcrange.tolist(),
                    armature=tendon.armature,
                    damping=(
                        [tendon.damping]
                        if mujoco.mj_version() < 3007000
                        else tendon.damping.tolist()
                    ),
                    frictionloss=tendon.frictionloss,
                    group=tendon.group,
                    limited=tendon.limited,
                    margin=tendon.margin,
                    material=tendon.material,
                    range=tendon.range.tolist(),
                    rgba=Color.from_red_green_blue(
                        red=red, green=green, blue=blue, opacity=opacity
                    ),
                    solver_impedance_friction=tendon.solimp_friction.tolist(),
                    solver_impedance_limit=tendon.solimp_limit.tolist(),
                    solver_reference_friction=tendon.solref_friction.tolist(),
                    solver_reference_limit=tendon.solref_limit.tolist(),
                    spring_length=tendon.springlength.tolist(),
                    stiffness=(
                        [tendon.stiffness]
                        if mujoco.mj_version() < 3007000
                        else tendon.stiffness.tolist()
                    ),
                    width=tendon.width,
                    joints=joints,
                )
            )
