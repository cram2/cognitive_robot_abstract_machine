"""
A parser of Gazebo SDF files into worlds, and the errors it raises.
"""

from __future__ import annotations, absolute_import

import logging
import os
import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass, field
from enum import StrEnum

from krrood.patterns.classproperty import classproperty

from semantic_digital_twin.adapters.package_resolver import (
    CompositePathResolver,
    FileUriResolver,
    ModelUriResolver,
    PackageUriResolver,
    PathResolver,
    SearchPathFileResolver,
)
from semantic_digital_twin.world_source import WorldModelParser
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import (
    NegativeConnectionVelocity,
    PathResolutionError,
    ParsingError,
)
from semantic_digital_twin.world_description.connections import ScrewAxisConnection
from semantic_digital_twin.specifications.connections import (
    ActiveConnection1DOFSpecification,
    ConnectionSpecification,
    FixedConnectionSpecification,
    ConnectionSpecificationWithEndpoints,
    ScrewAxisConnectionSpecification,
)
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
    Vector3Dimensional,
    ScrewAxis,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connection_properties import (
    JointDynamics,
)
from semantic_digital_twin.world_description.connections import (
    Connection6DoF,
    FixedConnection,
)
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.geometry import (
    Box,
    Cylinder,
    Mesh,
    Scale,
    Shape,
    Sphere,
)
from krrood_image.color import Color
from semantic_digital_twin.world_description.inertial_properties import (
    Inertial,
    InertiaTensor,
)
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

logger = logging.getLogger(__name__)


class SdfJointType(StrEnum):
    """
    The SDF joint types this parser builds a connection for.
    """

    REVOLUTE = "revolute"
    CONTINUOUS = "continuous"
    PRISMATIC = "prismatic"
    FIXED = "fixed"

    @property
    def connection_specification_type(self) -> type[ConnectionSpecification]:
        """
        :return: The specification of the connection this joint type becomes.
        """
        return {
            SdfJointType.REVOLUTE: ScrewAxisConnectionSpecification,
            SdfJointType.CONTINUOUS: ScrewAxisConnectionSpecification,
            SdfJointType.PRISMATIC: ScrewAxisConnectionSpecification,
            SdfJointType.FIXED: FixedConnectionSpecification,
        }[self]

    def create_screw_axis(self, *, direction: Vector3Dimensional) -> ScrewAxis:
        """
        :param direction: The unit vector this movable joint moves along or about.
        :return: The screw axis of the connection this movable joint type becomes.
        """
        if self is SdfJointType.PRISMATIC:
            return ScrewAxisConnection.create_prismatic_screw_axis(axis=direction)
        return ScrewAxisConnection.create_revolute_screw_axis(axis=direction)


@dataclass(kw_only=True)
class GazeboParser(WorldModelParser):
    """
    Parses Gazebo SDF model and world descriptions into worlds.

    Files of SDF 1.4 through 1.8 are accepted: both the pre-1.7 ``frame`` and the
    post-1.7 ``relative_to`` pose syntax are read, and both are only supported with
    default frame semantics. Constructs outside the supported subset, such as named
    frame references, axes expressed in another frame, and joint or geometry types
    without a counterpart, raise a :class:`ParsingError` subclass naming the construct.
    The declared version is never branched on.

    .. note:: A model declared ``static`` is attached rigidly, but joints inside it stay
        movable.
    """

    sdf: str
    """
    The SDF document.
    """

    prefix: str | None = None
    """
    The prefix for every name used in this world.
    """

    path_resolver: PathResolver = field(default_factory=CompositePathResolver)
    """
    The path resolver used for the URIs referenced by this document.
    """

    model_element_cache: dict = field(default_factory=dict)
    """
    Maps a model description file path to its already parsed ``model`` element, so that
    a world instantiating the same model many times parses its file only once.
    """

    def __post_init__(self):
        self.root_element = ElementTree.fromstring(self.sdf)

    @classproperty
    def world_link_name(cls) -> str:
        """
        :return: The reserved link name that refers to the simulation world rather than
            a model link.
        """
        return "world"

    @classproperty
    def truthy_values(cls) -> tuple[str, ...]:
        """
        :return: The texts that SDF accepts for a boolean element that is set.
        """
        return "1", "true"

    @classproperty
    def interpreted_elements(cls) -> tuple[str, ...]:
        """
        :return: The child elements of a world or model that carry into the parsed
            world.
        """
        return "model", "include", "link", "joint", "pose", "static"

    # %% construction

    @classmethod
    def from_file(
        cls,
        *,
        file_path: str,
        prefix: str | None = None,
        path_resolver: PathResolver | None = None,
    ) -> GazeboParser:
        """
        Creates a parser for a description file.

        Unless a resolver is given, one is built that finds ``model://`` URIs relative
        to the file, so that a world shipped next to its models parses without further
        configuration.

        :param file_path: The path of the file to parse.
        :param prefix: The prefix for every name used in this world.
        :param path_resolver: The resolver for the URIs referenced by the file.
        :return: A parser for the described world.
        """
        file_locator = path_resolver or CompositePathResolver()
        resolved_path = file_locator.resolve(uri=file_path)
        path_resolver = path_resolver or cls.resolver_for_file(file_path=resolved_path)
        with open(resolved_path, "r") as file:
            sdf = file.read()
        parser = cls(sdf=sdf, prefix=prefix)
        parser.path_resolver = path_resolver
        return parser

    @staticmethod
    def resolver_for_file(*, file_path: str) -> CompositePathResolver:
        """
        Builds a resolver that searches for models and assets in the usual places
        relative to a description file, covering both flat and nested world directory
        layouts.

        Models are looked up in a ``models`` directory at or above the file, and the
        directories holding those are also searched for the relative paths that
        descriptions written for a resource search path use.

        :param file_path: The path of the file whose location is used for the search.
        :return: The resolver for the URIs referenced by that file.
        """
        directory = os.path.dirname(os.path.abspath(file_path))
        root_directories = [
            directory,
            os.path.normpath(os.path.join(directory, "..")),
            os.path.normpath(os.path.join(directory, "..", "..")),
        ]
        return CompositePathResolver(
            resolvers=[
                ModelUriResolver(
                    model_directories=[
                        os.path.join(root, "models") for root in root_directories
                    ]
                ),
                SearchPathFileResolver(root_directories=root_directories),
                FileUriResolver(base_directory=directory),
                PackageUriResolver(),
            ]
        )

    # %% entry point

    def create_world(self) -> World:
        """
        Differs from
        :meth:`~semantic_digital_twin.world_source.WorldSource.create_world` in what
        is created from a document without a ``world`` element.

        :return: The world described by a ``world`` element, or by a single ``model``
            element if the document describes one model.
        """
        logger.debug("Parsing SDF version %s.", self.root_element.get("version"))

        world_element = self.root_element.find("world")
        if world_element is not None:
            return self.parse_world(element=world_element)

        model_element = self.root_element.find("model")
        if model_element is None:
            raise MissingRootElement(expected_elements=["world", "model"])

        return self.parse_model(
            element=model_element,
            instance_name=self.prefix or model_element.get("name"),
        )

    # %% worlds

    def parse_world(self, *, element: ElementTree.Element) -> World:
        """
        Parses a ``world`` element into a world with an explicit root body that all
        contained models are attached to.

        :param element: The ``world`` element to parse.
        :return: The world holding every model the element contains.
        """
        world_name = self.prefix or element.get("name")
        world = World()
        world.name = world_name
        with world.modify_world():
            world.add_kinematic_structure_entity(
                kinematic_structure_entity=Body(name=PrefixedName(name=world_name))
            )

        self.attach_contained_models(world=world, container=element)
        return world

    def attach_contained_models(
        self, *, world: World, container: ElementTree.Element
    ) -> None:
        """
        Attaches every model the container references to the root of the world, whether
        it is included by URI or written inline.

        Gazebo's non-canonical idiom of wrapping an ``include`` in a ``model`` element
        is supported alongside the canonical form; the wrapper supplies the instance
        name and a pose that composes with the pose of the include.

        :param world: The world the models are attached to.
        :param container: The ``world`` or ``model`` element holding the references.
        """
        for include_element in container.findall("include"):
            self.attach_included_model(
                world=world, include_element=include_element, instance_name=None
            )

        for model_element in container.findall("model"):
            instance_name = model_element.get("name")
            include_element = model_element.find("include")
            if include_element is not None:
                self.attach_included_model(
                    world=world,
                    include_element=include_element,
                    instance_name=instance_name,
                    wrapper_pose=self.parse_pose(element=model_element.find("pose")),
                )
                continue

            sub_world = self.parse_model(
                element=model_element, instance_name=instance_name
            )
            self.merge_at_pose(
                world=world,
                sub_world=sub_world,
                pose=self.parse_pose(element=model_element.find("pose")),
                is_static=self.parse_boolean(element=model_element.find("static")),
            )

        for skipped_element in container:
            if skipped_element.tag in self.interpreted_elements:
                continue
            logger.debug("Skipping unsupported element <%s>.", skipped_element.tag)

    def attach_included_model(
        self,
        *,
        world: World,
        include_element: ElementTree.Element,
        instance_name: str | None,
        wrapper_pose: HomogeneousTransformationMatrix3Dimensional | None = None,
    ) -> None:
        """
        Resolves an ``include`` to its model file and attaches an instance of it.

        :param world: The world the instance is attached to.
        :param include_element: The ``include`` element to resolve.
        :param instance_name: The name of the instance, taken from a wrapping ``model``
            element if there is one.
        :param wrapper_pose: The pose of the wrapping ``model`` element, which the pose
            of the include is expressed in.
        """
        uri = include_element.findtext("uri").strip()
        model_element = self.load_model_element(uri=uri)
        name = (
            include_element.findtext("name")
            or instance_name
            or model_element.get("name")
        )

        pose = self.parse_pose(element=include_element.find("pose"))
        if wrapper_pose is not None:
            pose = wrapper_pose @ pose

        static_element = include_element.find("static")
        if static_element is None:
            static_element = model_element.find("static")

        sub_world = self.parse_model(element=model_element, instance_name=name.strip())
        self.merge_at_pose(
            world=world,
            sub_world=sub_world,
            pose=pose,
            is_static=self.parse_boolean(element=static_element),
        )

    def merge_at_pose(
        self,
        *,
        world: World,
        sub_world: World,
        pose: HomogeneousTransformationMatrix3Dimensional,
        is_static: bool,
    ) -> None:
        """
        Merges a model into the world at a pose relative to the world root.

        A static model is attached rigidly, so that it does not gain the degrees of
        freedom a free-floating model would.

        :param world: The world the model is merged into.
        :param sub_world: The world holding the model.
        :param pose: The pose of the model relative to the root of the world.
        :param is_static: Whether the model is declared static.
        """
        if not is_static:
            world.merge_world_at_pose(other=sub_world, pose=pose)
            return

        root_connection = FixedConnection(
            name=PrefixedName(name="root", prefix=sub_world.root.name.prefix),
            parent=world.root,
            child=sub_world.root,
            parent_T_connection_expression=pose,
        )
        world.merge_world(other=sub_world, root_connection=root_connection)

    # %% model files

    def load_model_element(self, *, uri: str) -> ElementTree.Element:
        """
        Loads the ``model`` element a ``model://`` URI refers to.

        Documents are cached, because a world typically instantiates the same model many
        times.

        :param uri: The URI of the model directory.
        :return: The ``model`` element of the model's description file.
        """
        model_directory = self.path_resolver.resolve(uri=uri)
        model_file = self.model_file_of_directory(model_directory=model_directory)
        if model_file in self.model_element_cache:
            return self.model_element_cache[model_file]

        root_element = ElementTree.parse(model_file).getroot()
        model_element = root_element.find("model")
        if model_element is None:
            raise MissingRootElement(file_path=model_file, expected_elements=["model"])

        self.model_element_cache[model_file] = model_element
        return model_element

    def model_file_of_directory(self, *, model_directory: str) -> str:
        """
        Reads the ``model.config`` of a model directory and returns the description file
        it points at, preferring the highest declared version.

        The version only selects between the files a model ships; whether the parser
        supports the file's contents is decided per construct while parsing.

        :param model_directory: The directory holding the model.
        :return: The path of the model's description file.
        """
        config_path = os.path.join(model_directory, "model.config")
        if not os.path.isfile(config_path):
            raise PathResolutionError(
                uri=model_directory, details="no model.config in model directory"
            )

        candidates = [
            (
                self.version_of(version=sdf_element.get("version", "0")),
                "-" not in os.path.basename(sdf_element.text.strip()),
                sdf_element.text.strip(),
            )
            for sdf_element in ElementTree.parse(config_path).getroot().iter("sdf")
            if sdf_element.text
        ]
        if not candidates:
            raise PathResolutionError(
                uri=config_path, details="model.config declares no sdf file"
            )

        return os.path.join(model_directory, max(candidates)[2])

    @staticmethod
    def version_of(*, version: str) -> tuple[int, ...]:
        """
        :param version: A dotted version such as ``1.6``.
        :return: The version as a tuple that orders like the version does.
        """
        return tuple(int(part) for part in version.split(".") if part.isdigit())

    # %% models

    def parse_model(self, *, element: ElementTree.Element, instance_name: str) -> World:
        """
        Parses a ``model`` element into a world of its own, whose root is the model's
        root link.

        Link poses in SDF are relative to the model rather than to the parent link, so
        the kinematic tree is reconstructed from the joints.

        :param element: The ``model`` element to parse.
        :param instance_name: The name that prefixes every name in the model, which
            distinguishes several instances of the same model.
        :return: The world holding the model.
        """
        bodies = {}
        model_T_link = {}
        for link_element in element.findall("link"):
            link_name = link_element.get("name")
            bodies[link_name] = self.parse_link(
                element=link_element, prefix=instance_name
            )
            model_T_link[link_name] = self.parse_pose(element=link_element.find("pose"))

        joint_elements = [
            joint_element
            for joint_element in element.findall("joint")
            if self.is_attached_to_a_link(joint_element=joint_element)
        ]
        child_link_names = {
            joint_element.findtext("child").strip() for joint_element in joint_elements
        }
        is_static = self.parse_boolean(element=element.find("static"))

        connection_specifications_with_endpoints = [
            self.parse_joint(
                element=joint_element, bodies=bodies, model_T_link=model_T_link
            )
            for joint_element in joint_elements
        ]

        world = World()
        world.name = instance_name
        root_body = self.root_body_of(
            bodies=bodies,
            child_link_names=child_link_names,
            instance_name=instance_name,
        )

        with world.modify_world():
            world.add_kinematic_structure_entity(kinematic_structure_entity=root_body)
            for (
                connection_specification_with_endpoints
            ) in connection_specifications_with_endpoints:
                connection_specification_with_endpoints.connect(world=world)

            model_T_root = model_T_link[root_body.name.name]
            for link_name, body in bodies.items():
                if body is root_body or link_name in child_link_names:
                    continue
                self.attach_unjointed_link(
                    world=world,
                    root_body=root_body,
                    body=body,
                    root_T_link=model_T_root.inverse() @ model_T_link[link_name],
                    is_static=is_static,
                )

        self.attach_contained_models(world=world, container=element)
        return world

    @staticmethod
    def root_body_of(
        *, bodies: dict[str, Body], child_link_names: set, instance_name: str
    ) -> Body:
        """
        Determines the root link of a model, which is the first link no joint moves.

        :param bodies: The bodies of the model, by link name.
        :param child_link_names: The names of the links that are the child of a joint.
        :param instance_name: The name of the model instance, used when it has no links.
        :return: The body that roots the model.
        """
        for link_name, body in bodies.items():
            if link_name not in child_link_names:
                return body
        return Body(name=PrefixedName(name=instance_name))

    def attach_unjointed_link(
        self,
        *,
        world: World,
        root_body: Body,
        body: Body,
        root_T_link: HomogeneousTransformationMatrix3Dimensional,
        is_static: bool,
    ) -> None:
        """
        Attaches a link that no joint connects to the root of its model.

        Such a link is a free body, unless the model is static, in which case it is
        fixed in place like the rest of the model.

        :param world: The world the link is added to.
        :param root_body: The root of the model.
        :param body: The body of the unjointed link.
        :param root_T_link: The pose of the link relative to the root of the model.
        :param is_static: Whether the model is declared static.
        """
        if is_static:
            world.add_connection(
                connection=FixedConnection(
                    name=PrefixedName(name=body.name.name, prefix=body.name.prefix),
                    parent=root_body,
                    child=body,
                    parent_T_connection_expression=root_T_link,
                )
            )
            return

        connection = Connection6DoF.create_with_dofs(
            parent=root_body, child=body, world=world
        )
        world.add_connection(connection=connection)
        connection.origin = root_T_link

    def is_attached_to_a_link(self, *, joint_element: ElementTree.Element) -> bool:
        """
        :param joint_element: The ``joint`` element to check.
        :return: Whether both ends of the joint are links of the model rather than the
            simulation world.
        """
        endpoints = (
            joint_element.findtext("parent", "").strip(),
            joint_element.findtext("child", "").strip(),
        )
        if self.world_link_name not in endpoints:
            return True

        logger.debug(
            "Skipping joint <%s>, which attaches a model to the world.",
            joint_element.get("name"),
        )
        return False

    # %% links

    def parse_link(self, *, element: ElementTree.Element, prefix: str) -> Body:
        """
        Parses a ``link`` element into a body with its shapes and inertial properties.

        :param element: The ``link`` element to parse.
        :param prefix: The prefix of the name of the body.
        :return: The body describing the link.
        """
        body = Body(name=PrefixedName(name=element.get("name"), prefix=prefix))
        body.visual = self.parse_shapes(elements=element.findall("visual"), body=body)
        body.collision = self.parse_shapes(
            elements=element.findall("collision"), body=body
        )

        inertial = self.parse_inertial(element=element.find("inertial"), body=body)
        if inertial is not None:
            body.inertial = inertial
        return body

    def parse_inertial(
        self, *, element: ElementTree.Element | None, body: Body
    ) -> Inertial | None:
        """
        Parses an ``inertial`` element.

        SDF expresses the inertia tensor in the inertial frame of the link, so it is
        rotated into the link frame, which is the frame :class:`Inertial` expects.

        :param element: The ``inertial`` element to parse.
        :param body: The body the properties belong to, used as their reference frame.
        :return: The inertial properties, or ``None`` if the link declares none.
        """
        if element is None:
            return None

        link_T_inertial = self.parse_pose(element=element.find("pose")).to_np()
        inertia_element = element.find("inertia")
        inertia_in_inertial_frame = InertiaTensor.from_values(
            ixx=self.parse_float(element=inertia_element, name="ixx", default=0.0),
            iyy=self.parse_float(element=inertia_element, name="iyy", default=0.0),
            izz=self.parse_float(element=inertia_element, name="izz", default=0.0),
            ixy=self.parse_float(element=inertia_element, name="ixy", default=0.0),
            ixz=self.parse_float(element=inertia_element, name="ixz", default=0.0),
            iyz=self.parse_float(element=inertia_element, name="iyz", default=0.0),
        )

        link_R_inertial = link_T_inertial[:3, :3]
        inertia = link_R_inertial @ inertia_in_inertial_frame.data @ link_R_inertial.T

        return Inertial(
            mass=self.parse_float(element=element, name="mass", default=1.0),
            center_of_mass=Point3Dimensional(
                *link_T_inertial[:3, 3], reference_frame=body
            ),
            inertia=InertiaTensor(data=inertia),
        )

    # %% shapes

    def parse_shapes(
        self, *, elements: list[ElementTree.Element], body: Body
    ) -> ShapeCollection:
        """
        Parses the ``visual`` or ``collision`` elements of a link.

        :param elements: The elements to parse.
        :param body: The body the shapes belong to, used as their reference frame.
        :return: The shapes of the link.
        """
        shapes = [
            self.parse_geometry(
                element=element.find("geometry"),
                origin=self.parse_pose(
                    element=element.find("pose"), reference_frame=body
                ),
                color=self.parse_color(element=element.find("material")),
            )
            for element in elements
            if element.find("geometry") is not None
        ]
        return ShapeCollection(shapes=shapes, reference_frame=body)

    def parse_geometry(
        self,
        *,
        element: ElementTree.Element,
        origin: HomogeneousTransformationMatrix3Dimensional,
        color: Color,
    ) -> Shape:
        """
        Parses a ``geometry`` element into the shape it describes.

        :param element: The ``geometry`` element to parse.
        :param origin: The pose of the shape relative to its link.
        :param color: The color of the shape.
        :return: The shape described by the element.
        """
        box_element = element.find("box")
        if box_element is not None:
            x, y, z = self.parse_vector(text=box_element.findtext("size"))
            return Box(origin=origin, scale=Scale(x=x, y=y, z=z), color=color)

        sphere_element = element.find("sphere")
        if sphere_element is not None:
            radius = self.parse_float(
                element=sphere_element, name="radius", default=0.5
            )
            return Sphere(origin=origin, radius=radius, color=color)

        cylinder_element = element.find("cylinder")
        if cylinder_element is not None:
            radius = self.parse_float(
                element=cylinder_element, name="radius", default=0.5
            )
            return Cylinder(
                origin=origin,
                width=radius * 2,
                height=self.parse_float(
                    element=cylinder_element, name="length", default=0.5
                ),
                color=color,
            )

        mesh_element = element.find("mesh")
        if mesh_element is not None:
            scale = mesh_element.findtext("scale")
            mesh_scale = Scale()
            if scale:
                x, y, z = self.parse_vector(text=scale)
                mesh_scale = Scale(x=x, y=y, z=z)
            return Mesh(
                origin=origin,
                filename=self.path_resolver.resolve(
                    uri=mesh_element.findtext("uri").strip()
                ),
                scale=mesh_scale,
                color=color,
            )

        declared_types = [child.tag for child in element]
        raise UnsupportedGeometryType(
            geometry_type=declared_types[0] if declared_types else "none",
            supported_types=["box", "cylinder", "mesh", "sphere"],
        )

    def parse_color(self, *, element: ElementTree.Element | None) -> Color:
        """
        Parses the diffuse color of a ``material`` element.

        :param element: The ``material`` element to parse.
        :return: The color of the material, white if it declares none, and opaque if its
            diffuse color gives no opacity.
        """
        if element is None:
            return Color()

        diffuse = element.findtext("diffuse")
        if diffuse is None:
            return Color()

        red, green, blue, *opacity = (float(value) for value in diffuse.split())
        if not opacity:
            return Color.from_red_green_blue(red=red, green=green, blue=blue)
        return Color.from_red_green_blue(
            red=red, green=green, blue=blue, opacity=opacity[0]
        )

    # %% joints

    def parse_joint(
        self,
        *,
        element: ElementTree.Element,
        bodies: dict[str, Body],
        model_T_link: dict[str, HomogeneousTransformationMatrix3Dimensional],
    ) -> ConnectionSpecificationWithEndpoints:
        """
        Parses a ``joint`` element into the specification of the joint it states.

        The pose of an SDF joint is relative to its child link, so the connection is
        placed at the joint and the child is offset back to its own frame.

        :param element: The ``joint`` element to parse.
        :param bodies: The bodies of the model, by link name.
        :param model_T_link: The poses of the links relative to the model.
        :return: The specification of the joint.
        :raises UnsupportedJointType: If the joint type has no connection counterpart.
        """
        joint_name = element.get("name")
        declared_type = element.get("type")
        if declared_type not in SdfJointType:
            raise UnsupportedJointType(
                joint_name=joint_name,
                joint_type=declared_type,
                supported_types=list(SdfJointType),
            )
        joint_type = SdfJointType(declared_type)
        specification_type = joint_type.connection_specification_type

        parent_name = element.findtext("parent").strip()
        child_name = element.findtext("child").strip()
        child_T_connection = self.parse_pose(element=element.find("pose"))
        parent_T_connection = (
            model_T_link[parent_name].inverse()
            @ model_T_link[child_name]
            @ child_T_connection
        )

        if issubclass(specification_type, ActiveConnection1DOFSpecification):
            specification = specification_type(
                name=joint_name,
                connection_T_child=child_T_connection.inverse(),
                screw_axis=joint_type.create_screw_axis(
                    direction=self.parse_axis(
                        element=element,
                        joint_name=joint_name,
                        parent_body=bodies[parent_name],
                    )
                ),
                dof_limits=self.parse_limits(
                    element=element, joint_type=joint_type, joint_name=joint_name
                ),
                dynamics=self.parse_dynamics(element=element.find("axis/dynamics")),
            )
        else:
            specification = specification_type(
                name=joint_name, connection_T_child=child_T_connection.inverse()
            )
        return ConnectionSpecificationWithEndpoints(
            connection_specification=specification,
            parent=bodies[parent_name],
            child=bodies[child_name],
            parent_T_connection=parent_T_connection,
        )

    def parse_axis(
        self, *, element: ElementTree.Element, joint_name: str, parent_body: Body
    ) -> Vector3Dimensional:
        """
        Parses the axis of a ``joint`` element.

        The axis is expressed in the frame of the joint, which is the frame the
        connection places its motion in, so it is taken as it is written.

        :param element: The ``joint`` element to parse.
        :param joint_name: The name of the joint, used to report an unsupported frame.
        :param parent_body: The parent of the joint, used as the reference frame.
        :return: The axis the joint moves along, scaled to unit length as SDF defines
            it.
        :raises UnsupportedAxisReference: If the axis is expressed in another frame.
        """
        axis_element = element.find("axis")
        if axis_element is None:
            return Vector3Dimensional(0, 0, 1, reference_frame=parent_body)

        uses_model_frame = axis_element.findtext("use_parent_model_frame", "0")
        if uses_model_frame.strip().lower() in self.truthy_values:
            raise UnsupportedAxisReference(
                joint_name=joint_name, reference="the parent model frame"
            )

        xyz_element = axis_element.find("xyz")
        if xyz_element is None:
            return Vector3Dimensional(0, 0, 1, reference_frame=parent_body)

        expressed_in = xyz_element.get("expressed_in", "")
        if expressed_in:
            raise UnsupportedAxisReference(
                joint_name=joint_name, reference=expressed_in
            )

        axis = Vector3Dimensional(
            *self.parse_vector(text=xyz_element.text), reference_frame=parent_body
        )
        axis.scale(a=1)
        return axis

    def parse_limits(
        self, *, element: ElementTree.Element, joint_type: SdfJointType, joint_name: str
    ) -> DegreeOfFreedomLimits:
        """
        Parses the limits of a ``joint`` element.

        A continuous joint turns without end, so it is given no position limits.

        :param element: The ``joint`` element to parse.
        :param joint_type: The declared type of the joint.
        :param joint_name: The name of the joint, used to report a negative velocity.
        :return: The limits of the joint's degree of freedom.
        """
        limit_element = element.find("axis/limit")
        if limit_element is None:
            return DegreeOfFreedomLimits()

        lower_position = None
        upper_position = None
        if joint_type != SdfJointType.CONTINUOUS:
            lower_position = self.parse_optional_float(
                element=limit_element, name="lower"
            )
            upper_position = self.parse_optional_float(
                element=limit_element, name="upper"
            )

        velocity = self.parse_optional_float(element=limit_element, name="velocity")
        if velocity is not None and velocity < 0:
            raise NegativeConnectionVelocity(
                connection_name=joint_name, velocity=velocity
            )

        return DegreeOfFreedomLimits.from_position_range_and_speed(
            lower_position=lower_position,
            upper_position=upper_position,
            maximum_speed=velocity,
        )

    def parse_dynamics(self, *, element: ElementTree.Element | None) -> JointDynamics:
        """
        Parses a ``dynamics`` element.

        Properties the joint leaves undeclared keep their default.

        :param element: The ``dynamics`` element to parse.
        :return: The dynamic properties of the joint.
        """
        if element is None:
            return JointDynamics()

        return JointDynamics(
            damping=self.parse_float(element=element, name="damping", default=0.0),
            dry_friction=self.parse_float(
                element=element, name="friction", default=0.0
            ),
        )

    # %% primitives

    def parse_pose(
        self,
        *,
        element: ElementTree.Element | None,
        reference_frame: Body | None = None,
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Parses a ``pose`` element.

        Both the ``frame`` attribute of SDF below 1.7 and the ``relative_to`` attribute
        of later versions are read, and both are only supported when they are empty,
        which is the default frame of the element the pose belongs to.

        :param element: The ``pose`` element to parse.
        :param reference_frame: The frame the pose is expressed in.
        :return: The pose, or the identity if the element is absent.
        :raises UnsupportedPoseReference: If the pose refers to a named frame.
        :raises MalformedPose: If the pose does not hold 6 values.
        """
        if element is None:
            return HomogeneousTransformationMatrix3Dimensional(
                reference_frame=reference_frame
            )

        for attribute in ("frame", "relative_to"):
            reference = element.get(attribute, "").strip()
            if reference:
                raise UnsupportedPoseReference(attribute=attribute, reference=reference)

        text = element.text or ""
        values = text.split()
        if len(values) != 6:
            raise MalformedPose(text=text)

        return HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
            x=float(values[0]),
            y=float(values[1]),
            z=float(values[2]),
            roll=float(values[3]),
            pitch=float(values[4]),
            yaw=float(values[5]),
            reference_frame=reference_frame,
        )

    @staticmethod
    def parse_vector(*, text: str | None) -> list[float]:
        """
        :param text: Whitespace separated numbers.
        :return: The numbers the text holds.
        """
        return [float(value) for value in (text or "").split()]

    @classmethod
    def parse_boolean(cls, *, element: ElementTree.Element | None) -> bool:
        """
        :param element: The element holding the flag.
        :return: Whether the element is present and set.
        """
        if element is None:
            return False
        return (element.text or "").strip().lower() in cls.truthy_values

    @staticmethod
    def parse_float(
        *, element: ElementTree.Element | None, name: str, default: float
    ) -> float:
        """
        :param element: The element holding the value as a child.
        :param name: The name of the child element.
        :param default: The value to use when the child is absent.
        :return: The value of the child element.
        """
        if element is None:
            return default
        text = element.findtext(name)
        return float(text) if text is not None else default

    @staticmethod
    def parse_optional_float(
        *, element: ElementTree.Element, name: str
    ) -> float | None:
        """
        :param element: The element holding the value as a child.
        :param name: The name of the child element.
        :return: The value of the child element, or ``None`` if it is absent.
        """
        text = element.findtext(name)
        return float(text) if text is not None else None


@dataclass(kw_only=True)
class MissingRootElement(ParsingError):
    """
    Raised when a description file contains none of the expected root elements.
    """

    expected_elements: list[str] = field(kw_only=True, default_factory=list)
    """
    The element names that were searched for.
    """

    def error_message(self) -> str:
        return f"None of the expected root elements {', '.join(self.expected_elements)} were found."

    def suggest_correction(self) -> str:
        return ""


@dataclass(kw_only=True)
class MalformedPose(ParsingError):
    """
    Raised when a pose does not consist of a position and roll-pitch-yaw triple.
    """

    text: str = field(kw_only=True)
    """
    The pose text that could not be interpreted.
    """

    def error_message(self) -> str:
        return f"Pose '{self.text}' does not contain 6 values."

    def suggest_correction(self) -> str:
        return "Write the pose as 'x y z roll pitch yaw'."


@dataclass(kw_only=True)
class UnsupportedJointType(ParsingError):
    """
    Raised when a parsed joint uses a type that has no connection counterpart.
    """

    joint_name: str = field(kw_only=True)
    """
    The name of the joint that could not be mapped.
    """

    joint_type: str = field(kw_only=True)
    """
    The joint type that is not supported.
    """

    supported_types: list[str] = field(kw_only=True, default_factory=list)
    """
    The joint types that can be mapped to connections.
    """

    def error_message(self) -> str:
        return f"Joint '{self.joint_name}' has unsupported type '{self.joint_type}'."

    def suggest_correction(self) -> str:
        if not self.supported_types:
            return ""
        return f"Use one of the supported types: {', '.join(sorted(self.supported_types))}."


@dataclass(kw_only=True)
class UnsupportedGeometryType(ParsingError):
    """
    Raised when a parsed geometry uses a shape that has no counterpart.
    """

    geometry_type: str = field(kw_only=True)
    """
    The geometry type that is not supported.
    """

    supported_types: list[str] = field(kw_only=True, default_factory=list)
    """
    The geometry types that can be mapped to shapes.
    """

    def error_message(self) -> str:
        return f"Unsupported geometry type '{self.geometry_type}'."

    def suggest_correction(self) -> str:
        if not self.supported_types:
            return ""
        return f"Use one of the supported types: {', '.join(sorted(self.supported_types))}."


@dataclass(kw_only=True)
class UnsupportedPoseReference(ParsingError):
    """
    Raised when a pose is expressed relative to a named frame.

    Poses are only supported with their default reference, which is the frame of the
    element the pose belongs to.
    """

    attribute: str = field(kw_only=True)
    """
    The attribute carrying the frame reference, ``frame`` or ``relative_to``.
    """

    reference: str = field(kw_only=True)
    """
    The referenced frame.
    """

    def error_message(self) -> str:
        return (
            f"Pose is expressed relative to frame '{self.reference}' via "
            f"'{self.attribute}', but only default frame semantics are supported."
        )

    def suggest_correction(self) -> str:
        return f"Express the pose in its default frame and drop the '{self.attribute}' attribute."


@dataclass(kw_only=True)
class UnsupportedAxisReference(ParsingError):
    """
    Raised when a joint axis is expressed in a frame other than the joint frame.
    """

    joint_name: str = field(kw_only=True)
    """
    The name of the joint whose axis could not be interpreted.
    """

    reference: str = field(kw_only=True)
    """
    The frame the axis is expressed in.
    """

    def error_message(self) -> str:
        return (
            f"Axis of joint '{self.joint_name}' is expressed in '{self.reference}', "
            f"but only the joint frame is supported."
        )

    def suggest_correction(self) -> str:
        return "Express the axis in the joint frame."
