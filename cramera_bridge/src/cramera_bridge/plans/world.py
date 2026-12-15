"""
The world a plan runs in: its environment, an empty floor when it names none, and the
free objects it places, each a mesh or a library model's URDF, annotated by how it is
grasped or by the annotation its library's collection names.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from types import MappingProxyType

import numpy as np
from typing_extensions import Dict, List, Optional, Type

from cramera_bridge.scenes.bundle_world import ColorText, PoseText
from cramera_bridge.scenes.environment import SceneEnvironment
from cramera_bridge.plans.object_annotations import ContributedAnnotations
from cramera_bridge.plans.object_bodies import ObjectBodies
from cramera_bridge.plans.object_types import ObjectType
from cramera_bridge.plans.objects import ObjectGrasp, ObjectLibraries
from cramera_bridge.exceptions import ObjectMeshesNotInstalled
from cramera_bridge.plans.workspace import OBJECT_DIRECTORY, OBJECT_PACKAGE_URI
from cramera_protocol.plan_builder import PlannedObject
from cramera_protocol.robot_profile import GraspClosingAxis
from semantic_digital_twin.adapters.package_resolver import (
    CompositePathResolver,
    PackageUriResolver,
    SearchPathFileResolver,
)
from krrood_spatial_math.spatial_types import (
    Point3Dimensional,
    Pose3Dimensional,
    RotationMatrix,
    Vector3Dimensional,
)
from semantic_digital_twin.adapters.urdf import URDFParser
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.exceptions import NoGraspGeometry
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from semantic_digital_twin.semantic_annotations.mixins import HasRootBody, IsGraspable
from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
)
from semantic_digital_twin.world import World
from semantic_digital_twin.world_description.connections import Connection6DoF
from semantic_digital_twin.world_description.world_entity import Body

URDF_SUFFIX = ".urdf"
"""
The suffix of a library model's description.
"""

PREFIX_SEPARATOR = "_"
"""
Joins an object's identity to the names of the links its URDF brings.
"""

# %% environment


@dataclass
class EmptyFloor(SceneEnvironment):
    """
    The environment of a plan that names none: nothing but the world's root.
    """

    def populate(self, world: World) -> None:
        """
        Add nothing.

        :param world: The world.
        """


# %% objects


@dataclass(eq=False)
class PlannedGraspable(IsGraspable):
    """
    A free object of a plan, which coraplex's actions take hold of and put down: grasped
    around its own origin, as nothing more is known of its shape.
    """

    @classmethod
    def of(cls, body: Body) -> PlannedGraspable:
        """
        :param body: The body of an object the plan placed.
        :return: The object's annotation.
        """
        (annotation,) = [
            annotation
            for annotation in body._world.get_semantic_annotations_by_type(
                semantic_annotation_type=cls
            )
            if annotation.root is body
        ]
        return annotation


@dataclass(eq=False)
class PlannedGraspableFromAbove(PlannedGraspable):
    """
    A free object of a plan that is taken from straight above, at the top of its
    collision geometry, as a small block standing on a table is.
    """

    grasp_depth: float = 0.0
    """
    How far, in metres, below the top of its collision geometry the object is held.

    The grasp is the point the fingertips' middles meet at, so held at its top the
    object stays clear of the gripper's knuckles, which push it away while the gripper
    opens, and the lower half of the fingertips still holds it. Tracy's Robotiq tips
    then overlap a 5 cm cube by 2.5 cm and stay 2.5 cm above the table it stands on,
    so the grasp keeps clear of its workspace floor even where its arm sags 1 cm in
    physics.
    """

    closing_axis: GraspClosingAxis = GraspClosingAxis.X
    """
    The axis of the object's own frame the hand closes along, as the robot profile
    says.
    """

    def default_grasp_candidates(self) -> List[GraspCandidate]:
        """
        :return: The grasp approaching straight down along the object's own z-axis to
            the middle of its collision geometry's footprint, :attr:`grasp_depth` below
            its top, closing along the object's :attr:`closing_axis`.
        :raises NoGraspGeometry: When the object has no collision geometry.
        """
        if not self.root.has_collision():
            raise NoGraspGeometry(graspable=self)
        bounding_box = self.root.collision.bounding_box_collection_in_frame(
            reference_frame=self.root
        ).bounding_box()
        return [
            GraspCandidate(
                graspable=self,
                grasp_pose=Pose3Dimensional(
                    position=Point3Dimensional(
                        (bounding_box.min_x + bounding_box.max_x) / 2,
                        (bounding_box.min_y + bounding_box.max_y) / 2,
                        bounding_box.max_z - self.grasp_depth,
                        reference_frame=self.root,
                    ),
                    orientation=RotationMatrix.from_vectors(
                        x=Vector3Dimensional.NEGATIVE_Z(),
                        y=(
                            Vector3Dimensional.Y()
                            if self.closing_axis is GraspClosingAxis.Y
                            else Vector3Dimensional.X()
                        ),
                    ).quaternion,
                    reference_frame=self.root,
                ),
            )
        ]


@dataclass(eq=False)
class PlannedGraspableAtFrame(PlannedGraspable):
    """
    A free object of a plan held at a frame its model names for a gripper, such as the
    rail across the top of a tote: from straight above the frame, the fingers closing
    along the frame's x-axis.
    """

    grasp_frame: str = ""
    """
    The name of the frame's link in the model's description, below the object's
    identity.
    """

    def frame_body(self) -> Body:
        """
        :return: The link of :attr:`grasp_frame` of this object.
        :raises NoGraspGeometry: When the object has no such link.
        """
        prefix = f"{self.root.name.name}{PREFIX_SEPARATOR}"
        for body in self.root._world.bodies:
            if body.name.name == self.grasp_frame and body.name.prefix == prefix:
                return body
        raise NoGraspGeometry(graspable=self)

    def default_grasp_candidates(self) -> List[GraspCandidate]:
        """
        :return: The grasp approaching straight down the frame's z-axis to its origin,
            closing along its x-axis, relative to the object's root, which closes to the
            width of the part held there, see :class:`FrameGraspCandidate`.
        :raises NoGraspGeometry: When the object has no link of :attr:`grasp_frame`.
        """
        frame = self.frame_body()
        frame_T_grasp = Pose3Dimensional(
            orientation=RotationMatrix.from_vectors(
                x=Vector3Dimensional.NEGATIVE_Z(), y=Vector3Dimensional.X()
            ).quaternion,
            reference_frame=frame,
        )
        grasp_pose = self.root._world.transform(spatial_object=frame_T_grasp, target_frame=self.root)
        return [
            FrameGraspCandidate(
                graspable=self,
                grasp_pose=grasp_pose,
                held_width=self.held_width(grasp_pose.to_np()),
            )
        ]

    def held_width(self, root_T_grasp: np.ndarray) -> Optional[float]:
        """
        :param root_T_grasp: The grasp in the object's root frame.
        :return: How wide, along the axis the fingers close along, the collision shapes
            reaching to within :data:`GRASPED_PART_MARGIN` of the grasp point stand
            together, such as a tote's rail; None where none does.
        """
        point = root_T_grasp[:3, 3]
        closing = np.abs(root_T_grasp[:3, 1])
        held = [
            box
            for box in ObjectBodies(self.root).boxes_in_frame(self.root)
            if np.all(
                point
                >= np.array([box.min_x, box.min_y, box.min_z]) - GRASPED_PART_MARGIN
            )
            and np.all(
                point
                <= np.array([box.max_x, box.max_y, box.max_z]) + GRASPED_PART_MARGIN
            )
        ]
        if not held:
            return None
        low = np.min([[box.min_x, box.min_y, box.min_z] for box in held], axis=0)
        high = np.max([[box.max_x, box.max_y, box.max_z] for box in held], axis=0)
        return float(closing @ (high - low))


GRASPED_PART_MARGIN = 0.01
"""
How far, in metres, a collision shape of an object held at a grip frame may lie from the
grasp point to count as the part the fingers close on.
"""


@dataclass(eq=False)
class FrameGraspCandidate(GraspCandidate):
    """
    A grasp at a grip frame, whose fingers close on the part of the object at the frame,
    such as a tote's rail, rather than across the whole object.
    """

    held_width: Optional[float] = None
    """
    How wide the part held stands along the closing axis, in metres; None for the
    whole object's width.
    """

    @property
    def width_along_closing_axis(self) -> float:
        """
        Differs from :attr:`GraspCandidate.width_along_closing_axis` in measuring the
        part held, where it is known.
        """
        if self.held_width is None:
            return super().width_along_closing_axis
        return self.held_width


GRASPABLE_TYPES: MappingProxyType[ObjectGrasp, Type[PlannedGraspable]] = (
    MappingProxyType(
        {
            ObjectGrasp.ANY_SIDE: PlannedGraspable,
            ObjectGrasp.FROM_ABOVE: PlannedGraspableFromAbove,
        }
    )
)
"""
The annotation a free object of a plan gets, by how its model is taken hold of.
"""

OBJECT_TYPE_ANNOTATIONS: MappingProxyType[ObjectType, Type[PlannedGraspable]] = (
    MappingProxyType(
        {
            ObjectType.OBJECT: PlannedGraspable,
            ObjectType.BLOCK: PlannedGraspableFromAbove,
        }
    )
)
"""
The annotation of each kind of free object.
"""


@dataclass(frozen=True)
class PlannedObjects:
    """
    The free objects of a plan, each a copy of an object mesh or of a library model that
    moves on its own.
    """

    objects: List[PlannedObject]
    """
    The objects.
    """

    directory: Optional[Path] = field(default=OBJECT_DIRECTORY)
    """
    The directory of the object meshes, None where their package is not installed.
    """

    libraries: ObjectLibraries = field(default_factory=ObjectLibraries.of_environment)
    """
    The object libraries the plan's models may come from.
    """

    grasp_closing_axis: GraspClosingAxis = GraspClosingAxis.X
    """
    The axis of an object taken from above the robot profile's hand closes along.
    """

    annotations: ContributedAnnotations = field(default_factory=ContributedAnnotations)
    """
    The object annotations a library's collection may name for its models.
    """

    def spawn(self, world: World) -> Dict[str, Body]:
        """
        :param world: The world receiving the objects at their start poses, below its
            root, each annotated as its library's collection names, else as graspable as
            its model is taken hold of.
        :return: Each object's body, a library model's root link, by its identity.
        :raises ObjectMeshesNotInstalled: For a mesh where the object meshes are not
            installed.
        """
        bodies = {
            planned.identifier: self.spawn_one(world, planned)
            for planned in self.objects
        }
        with world.modify_world():
            for planned in self.objects:
                world.add_semantic_annotation(
                    semantic_annotation=self.annotation(planned=planned, body=bodies[planned.identifier])
                )
        return bodies

    def annotation(self, *, planned: PlannedObject, body: Body) -> HasRootBody:
        """
        :param planned: An object of the plan.
        :param body: Its body.
        :return: A new annotation of the body: the one its library's collection names,
            else the graspable one held at the frame the collection names for a
            gripper, else the graspable one of how its model is taken hold of.
        """
        contributed = self.libraries.contributed_annotation(model=planned.model)
        if contributed is not None:
            return self.annotations.named(contributed)(root=body)
        grasp_frame = self.libraries.grasp_frame_of(planned.model)
        if grasp_frame is not None:
            return PlannedGraspableAtFrame(root=body, grasp_frame=grasp_frame)
        graspable = GRASPABLE_TYPES[self.libraries.grasp_of(planned.model)](root=body)
        if isinstance(graspable, PlannedGraspableFromAbove):
            graspable.closing_axis = self.grasp_closing_axis
        return graspable

    @staticmethod
    def object_annotation(*, body: Body) -> HasRootBody:
        """
        :param body: The body of an object a plan placed or a detection found.
        :return: The one annotation of the object, which :meth:`spawn` or the detection
            gave it.
        """
        (annotation,) = [
            annotation
            for annotation in body._world.get_semantic_annotations_by_type(semantic_annotation_type=HasRootBody)
            if annotation.root is body
        ]
        return annotation

    def spawn_one(self, world: World, planned: PlannedObject) -> Body:
        """
        :param world: The world receiving the object below its root.
        :param planned: The object.
        :return: Its body, free to move and named by the object's identity: the mesh's,
            or the root link of the URDF of a library model, whose other links are named
            below the identity.
        :raises ObjectMeshesNotInstalled: For a mesh where the object meshes are not
            installed.
        """
        path = self.libraries.path_of(planned.model, self.directory)
        if path is None:
            raise ObjectMeshesNotInstalled(OBJECT_PACKAGE_URI)
        pose = PoseText(planned.pose).native(world.root)
        if path.suffix.lower() != URDF_SUFFIX:
            return BodySpecification.mesh(
                name=planned.identifier,
                filename=str(path),
                color=(
                    ColorText(planned.color).native()
                    if planned.color is not None
                    else None
                ),
                connection_specification=Connection6DoFSpecification(),
            ).spawn(world=world, parent_T_self=pose)
        # a library model names its meshes relative to its URDF, not to the process
        resolver = CompositePathResolver(
            resolvers=[
                SearchPathFileResolver(root_directories=[str(path.parent)]),
                PackageUriResolver(),
            ]
        )
        model = URDFParser.from_file(
            file_path=str(path),
            prefix=planned.identifier + PREFIX_SEPARATOR,
            path_resolver=resolver,
        ).create_world()
        # the live world names the object as the plan does, as for a mesh
        model.root.name = PrefixedName(name=planned.identifier)
        root = model.root.id
        with world.modify_world():
            connection = Connection6DoF.create_with_dofs(
                world=world, parent=world.root, child=model.root
            )
            world.merge_world(other=model, root_connection=connection)
        body = world.get_kinematic_structure_entity_by_id(entity_id=root)
        body.parent_connection.origin = pose
        return body
