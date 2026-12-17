"""
Mixins that give semantic annotations a shared trait, such as having a handle or moving
on a joint of their own.

.. seealso::

    Read :ref:`semantic-annotation-design`
    (``semantic_digital_twin/doc/semantic_annotation.md``) before adding or
    changing a semantic annotation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
import dataclasses
from dataclasses import dataclass, field
from typing_extensions import TYPE_CHECKING, Callable, ClassVar, Generic, Self, TypeVar

import numpy as np
import trimesh
from trimesh.util import concatenate
from krrood.entity_query_language.factories import variable_from, entity, variable, an
from krrood.patterns.classproperty import classproperty
from krrood.parametrization.model_registries import ModelRegistry
from krrood.patterns.mixin import Mixin
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.probabilistic_models.distributions.gaussian import GaussianDistribution
from krrood.probabilistic_models.distributions.helper import make_dirac
from krrood.probabilistic_models.probabilistic_circuit.rx.helper import (
    uniform_measure_of_event,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    ProductUnit,
    SumUnit,
    leaf,
)
from krrood.random_events.product_algebra import Event
from krrood.random_events.set import Set as EventSet
from krrood.random_events.variable import Symbolic

from semantic_digital_twin.specifications.connections import (
    Connection6DoFSpecification,
    ScrewAxisConnectionSpecification,
    ConnectionSpecification,
)
from semantic_digital_twin.specifications.kinematic_structure_entities import (
    BodySpecification,
    RegionSpecification,
    KinematicStructureEntitySpecification,
)
from semantic_digital_twin.specifications.semantic_annotations import (
    PartSpecificationBinding,
    SemanticAnnotationWithRootSpecification,
)
from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.datastructures.variables import SpatialVariables
from semantic_digital_twin.exceptions import (
    MissingMovableJointError,
    NoGraspGeometry,
    NoSupportingSurfaceError,
)
from semantic_digital_twin.grasping.grasp_candidates import GraspCandidate
from krrood.entity_query_language.query.match import Match
from semantic_digital_twin.grasping.grasp_strategies import (
    GraspFromAnySide,
    GraspStrategy,
)
from semantic_digital_twin.grasping.object_relative_grasp import draw_grasps
from semantic_digital_twin.reasoning.predicates import SupportedBy
from semantic_digital_twin.semantic_annotations.qualities.exceptions import (
    ConflictingMassDensities,
)
from semantic_digital_twin.semantic_annotations.qualities.mixins import (
    HasMaterialElasticity,
)
from semantic_digital_twin.semantic_annotations.part_whole.relationship_marker import (
    IsPartWholeRelationship,
)
from krrood_spatial_math.spatial_types import (
    LineSegment3Dimensional,
    Point3Dimensional,
    HomogeneousTransformationMatrix3Dimensional,
    Vector3Dimensional,
)
from krrood_spatial_math.spatial_types import Pose3Dimensional, RotationMatrix
from semantic_digital_twin.world_description.connections import (
    FixedConnection,
    ActiveConnection1DOF,
    ScrewAxisConnection,
)
from semantic_digital_twin.world_description.fill_level_connection import (
    FillLevelSource,
    FillLevelConnection,
)
from semantic_digital_twin.world_description.geometry import (
    VolumetricBoundingBox,
    Scale,
)
from krrood_image.color import Color
from semantic_digital_twin.world_description.shape_collection import (
    BoundingBoxCollection,
)
from semantic_digital_twin.world_description.world_entity import (
    SemanticAnnotation,
    Body,
    Region,
    KinematicStructureEntity,
    Connection,
)
from semantic_digital_twin.world_description.world_modification import (
    synchronized_attribute_modification,
)
import krrood.symbolic_math.symbolic_math as sm
from semantic_digital_twin.physics.equations.pouring_equations import PouringEquation
from semantic_digital_twin.semantic_annotations.pouring_stream import PouringStream
from semantic_digital_twin.semantic_annotations.exceptions import (
    FillLevelAlreadyInitializedError,
    MissingFillEquationError,
    ReceiverAlreadyCoupledError,
    ReceiverNotInitializedError,
    SelfPouringError,
    SourceAlreadyCoupledError,
)
from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.derivatives import DerivativeMap

if TYPE_CHECKING:
    from semantic_digital_twin.world_description.inertial_properties import Inertial
    from semantic_digital_twin.grasping.object_relative_grasp import GraspResult
    from semantic_digital_twin.world import World
    from semantic_digital_twin.semantic_annotations.semantic_annotations import (
        Wall,
    )
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.graph_of_convex_sets.boxes import (
        PlanarGraphOfBoundingBoxes,
    )


@dataclass(eq=False, kw_only=True)
class IsPerceivable:
    """
    A mixin class for semantic annotations that can be perceived.
    """

    class_label: str | None = field(default=None, kw_only=True)
    """
    The exact class label of the perceived object.
    """


TKinematicStructureEntity = TypeVar(
    "TKinematicStructureEntity", bound=KinematicStructureEntity
)


@dataclass(eq=False, kw_only=True)
class HasRootKinematicStructureEntity(
    SemanticAnnotation, Generic[TKinematicStructureEntity], SubClassSafeGeneric, Mixin
):
    """
    Base class for shared method for HasRootBody and HasRootRegion.

    Building a specification takes two steps:
    :meth:`get_default_root_kinematic_structure_entity_specification` describes the root entity's geometry,
    and :meth:`get_annotation_specification` wraps that root into the spawnable
    annotation specification.

    .. code-block:: python

        Handle.get_annotation_specification(
            "handle",
            Handle.get_default_root_kinematic_structure_entity_specification(
                scale=Scale(x=0.1, y=0.05, z=0.05), thickness=0.01
            ),
        )

    Every geometry parameter belongs to the first step, so a type's geometry is
    described in exactly one place.
    """

    root: TKinematicStructureEntity = field(kw_only=True)
    """
    The smallest part without which nothing is left that this annotation could describe;
    every other part of the annotation may be missing.
    """

    @property
    def combined_mesh(self) -> trimesh.Trimesh:
        """
        :return: The collision geometry of every body of this annotation, merged into a single
        mesh expressed in the frame of :attr:`root`.

        ..note:: Rebuilt on every access, since the bodies move relative to each other
            with the world state.
        """
        return concatenate(
            [
                shape.mesh_in_frame(target_frame=self.root)
                for body in self.bodies_with_collision
                for shape in body.collision
            ]
        )

    @property
    def scale(self) -> Scale:
        """
        The extent of the root's combined mesh along each axis.
        """
        x, y, z = self.root.combined_mesh.bounds[1] - self.root.combined_mesh.bounds[0]
        return Scale(x=x, y=y, z=z)

    @property
    def min_max_points(
        self,
    ) -> tuple[Point3Dimensional, Point3Dimensional]:
        """
        The lower and the upper corner of the axis-aligned bounds of the root's mesh.
        """
        lower = Point3Dimensional.from_iterable(data=self.root.combined_mesh.bounds[0])
        upper = Point3Dimensional.from_iterable(data=self.root.combined_mesh.bounds[1])
        return lower, upper

    def identifying_entities(self) -> tuple[TKinematicStructureEntity]:
        """
        Unlike :meth:`SemanticAnnotation.identifying_entities`, only the root identifies
        this annotation, so it stays the same annotation while its parts change.
        """
        return (self.root,)

    @classmethod
    @abstractmethod
    def get_default_root_kinematic_structure_entity_specification(
        cls,
        *,
        name: str | None = None,
        scale: Scale | None = None,
        connection_specification: ConnectionSpecification | None = None,
    ) -> KinematicStructureEntitySpecification:
        """
        Build this type's default root entity specification, the geometry only.

        Implemented once per root entity kind (:class:`HasRootBody` yields a body
        specification, :class:`HasRootRegion` a region one) and overridden by types
        whose geometry takes further parameters, such as a handle's ``thickness`` or a
        case's ``wall_thickness``. Those parameters live here and nowhere else, so a
        type's geometry is described in a single place.

        .. warning:: The result carries no annotation. Spawning it directly puts a bare
            body or region into the world; pass it to
            :meth:`get_annotation_specification` to obtain the annotation.

        :param name: The name of entities created from the specification. ``None``
            leaves naming to the spawning annotation, which overrides it with its own
            name.
        :param scale: The scale the geometry is generated from.
        :param connection_specification: Connection attaching the entity to its parent.
            ``None`` defers to the annotation type's default at spawn time.
        :return: The root entity specification.
        """

    @classmethod
    def get_annotation_specification(
        cls,
        *,
        name: str,
        root_specification: KinematicStructureEntitySpecification,
        parent_connection_specification: ConnectionSpecification | None = None,
        annotation_kwargs: dict | None = None,
        part_specifications: dict | None = None,
    ) -> SemanticAnnotationWithRootSpecification[Self]:
        """
        Wrap a root entity specification, typically from
        :meth:`get_default_root_kinematic_structure_entity_specification`, into the spawnable annotation
        specification.

        The root geometry is always supplied by the caller. That builder owns every
        geometry parameter (a scale, a handle's ``thickness``, a case's
        ``wall_thickness``), so geometry is described in exactly one place.

        :param name: The name of the annotation and its root entity.
        :param root_specification: The specification of the annotation's root entity.
        :param parent_connection_specification: Connection attaching the root to its
            parent. When omitted, the root is fixed to its parent.
        :param annotation_kwargs: Inert keyword arguments for the annotation
            constructor.
        :param part_specifications: Nested annotation parts keyed by part-whole
            relationship field name.
        :return: The annotation specification.
        """
        if parent_connection_specification is not None:
            root_specification.connection_specification = (
                parent_connection_specification
            )
        return SemanticAnnotationWithRootSpecification(
            name=name,
            semantic_annotation_type=cls,
            root_specification=root_specification,
            annotation_kwargs=(
                annotation_kwargs if annotation_kwargs is not None else {}
            ),
            part_bindings=cls._to_part_bindings(
                part_specifications=part_specifications
            ),
        )

    @staticmethod
    def _to_part_bindings(
        *,
        part_specifications: dict | None,
    ) -> list[PartSpecificationBinding]:
        """
        Convert the keyword-friendly mapping of parts into the bindings the
        specification stores.

        :param part_specifications: Nested annotation parts keyed by part-whole
            relationship field name, each a single specification or a list of them.
        :return: One binding per named field.
        """
        if part_specifications is None:
            return []
        return [
            PartSpecificationBinding(
                field_name=field_name,
                specifications=(list(value) if isinstance(value, list) else [value]),
            )
            for field_name, value in part_specifications.items()
        ]

    def _mount_strategy(
        self,
        *,
        main_has_root_body_annotation: HasRootBody,
        relationship: IsPartWholeRelationship,
    ) -> None:
        """
        Realize this part's relationship to the whole in the kinematic structure: it
        becomes a kinematic child of the whole, or of the whole's parent when
        :attr:`~IsPartWholeRelationship.mounts_part_on_parent_of_whole` is set, keeping
        its connection type and pose. Parts such as apertures that cut the whole override this.

        :param main_has_root_body_annotation: The annotation (the whole) this one is
            being added to as a part.
        :param relationship: The metadata of the part-whole relationship field being
            mounted into, describing how the mount affects the whole.
        """
        whole_root = main_has_root_body_annotation.root
        new_parent = (
            whole_root.parent_kinematic_structure_entity
            if relationship.mounts_part_on_parent_of_whole
            else whole_root
        )
        main_has_root_body_annotation._world.move_branch(
            branch_root=self.root,
            new_parent=new_parent,
            enable_unsafe_inside_world_block=True,
        )

    def _unmount_strategy(
        self,
        *,
        main_has_root_body_annotation: HasRootBody,
        relationship: IsPartWholeRelationship,
    ) -> None:
        """
        Undo :meth:`_mount_strategy` in the kinematic structure. The part then hangs
        from the world root on a free joint and keeps its pose in the world.

        :param main_has_root_body_annotation: The whole this part is removed from.
        :param relationship: The metadata of the part-whole relationship field the part
            is removed from. It says how the mount changed the whole.
        """
        world = main_has_root_body_annotation._world
        world.move_branch(
            branch_root=self.root,
            new_parent=world.root,
            enable_unsafe_inside_world_block=True,
        )
        Connection6DoFSpecification().reconnect(world=world, child=self.root)

    @property
    def global_transform(self) -> HomogeneousTransformationMatrix3Dimensional:
        """
        The pose of the root in the world's root frame.
        """
        return self.root.global_transform

    @property
    def connections(self) -> list[Connection]:
        """
        The connections in the branch below the root.
        """
        return self._world.get_connections_of_branch(root=self.root)

    def _kinematic_structure_entities(
        self, *, visited: set[int]
    ) -> list[KinematicStructureEntity]:
        """
        :return: The kinematic structure entities in the branch below the root, or none if
            this annotation was visited already.
        """
        if id(self) in visited:
            return []
        visited.add(id(self))
        return self._world.get_kinematic_structure_entities_of_branch(root=self.root)


@dataclass(eq=False, kw_only=True)
class HasRootBody(HasRootKinematicStructureEntity[Body], HasMaterialElasticity, Mixin):
    """
    A semantic annotation whose root is a body: the smallest part without which nothing
    is left that this annotation could describe.

    .. seealso::

        Read :ref:`semantic-annotation-design`
        (``semantic_digital_twin/doc/semantic_annotation.md``) before adding or
        changing a semantic annotation.
    """

    @property
    def mass(self) -> float:
        """
        Differs from :attr:`~semantic_digital_twin.world_description.world_entity.SemanticAnnotation.mass`
        in weighing a body without an inertial by the material of the annotations rooted
        at it, see :meth:`material_of`.
        """
        masses = []
        for body in self._distinct_bodies():
            if body.inertial is not None:
                masses.append(body.inertial.mass)
            elif (material := self.material_of(body=body)) is not None:
                masses.append(material.mass_when_filling(shapes=body.collision))
        return sum(masses)

    @staticmethod
    def material_inertial(*, body: Body) -> Inertial | None:
        """
        :param body: A body.
        :return: Its own inertial; else that of its collision shapes filled with the
            material of :meth:`material_of`; ``None`` if it states neither.
        :raises ConflictingMassDensities: If those annotations state different densities.
        """
        if body.inertial is not None:
            return body.inertial
        material = HasRootBody.material_of(body=body)
        if material is None:
            return None
        return material.inertial_when_filling(shapes=body.collision)

    @staticmethod
    def material_of(*, body: Body) -> HasRootBody | None:
        """
        :param body: A body.
        :return: An annotation rooted at it that states the density of its material;
            ``None`` if none does or its collision shapes enclose no volume to fill.
        :raises ConflictingMassDensities: If those annotations state different densities.
        """
        materials = [
            annotation
            for annotation in body._world.get_semantic_annotations_by_type(
                semantic_annotation_type=HasRootBody
            )
            if annotation.mass_density is not None and annotation.root == body
        ]
        if (
            not materials
            or not body.has_collision()
            or body.collision.combined_mesh.volume <= 0
        ):
            return None
        densities = sorted(
            {material.mass_density.value.center() for material in materials}
        )
        if len(densities) > 1:
            raise ConflictingMassDensities(
                body_name=str(body.name), densities=densities
            )
        return materials[0]

    @classmethod
    def create_with_new_body_in_world(
        cls,
        *,
        name: str,
        world: World,
        world_root_T_self: HomogeneousTransformationMatrix3Dimensional | None = None,
        parent_connection_specification: ConnectionSpecification | None = None,
        scale: Scale | None = None,
    ) -> Self:
        """
        Create a new semantic annotation with a new body in the given world.

        :param name: The name of the semantic annotation.
        :param world: The world to add the annotation and body to.
        :param world_root_T_self: The initial pose of the body in the world root frame.
        :param parent_connection_specification: Connection attaching the body to the
            world root. When omitted, the entity is fixed to the world root.
        :param scale: The scale used to generate the geometry of the body. When omitted,
            the type's default geometry scale applies.
        :return: The created semantic annotation instance.
        """
        return cls.get_annotation_specification(
            name=name,
            root_specification=cls.get_default_root_kinematic_structure_entity_specification(
                scale=scale
            ),
            parent_connection_specification=parent_connection_specification,
        ).spawn(world=world, parent_T_self=world_root_T_self)

    @classmethod
    def get_default_root_kinematic_structure_entity_specification(
        cls,
        *,
        name: str | None = None,
        scale: Scale | None = None,
        connection_specification: ConnectionSpecification | None = None,
    ) -> BodySpecification:
        """
        Build the default body specification whose geometry matches what
        :meth:`create_with_new_body_in_world` generates from ``scale``.

        This is the geometry-extraction counterpart of the factory: instead of
        mutating a world, it returns a reusable, world-independent specification.

        .. warning:: The result carries no annotation. Spawning it directly puts a bare
            body into the world; pass it to :meth:`get_annotation_specification` to
            obtain the annotation.

        :param name: The name of bodies created from the specification. ``None`` leaves
            naming to the spawning annotation, which overrides it with its own name.
        :param scale: The scale used to generate the box geometry. ``None`` yields a
            geometry-less specification, matching a factory call without a scale.
        :param connection_specification: Connection attaching the entity to its parent.
            ``None`` defers to the annotation type's default at spawn time.
        :return: A body specification with a single solid box derived from ``scale``.
        """
        if scale is None:
            return BodySpecification(
                name=name, connection_specification=connection_specification
            )
        return BodySpecification.from_event(
            name=name,
            event=scale.to_simple_event().as_composite_set(),
            connection_specification=connection_specification,
        )


@dataclass(eq=False, kw_only=True)
class IsGraspable(HasRootBody, Mixin):
    """
    A mixin class for semantic annotations that state where they may be grasped, by
    their :attr:`grasp_strategy`, and offer grasp candidates.
    """

    grasp_candidate_count: int = field(default=12, kw_only=True)
    """
    How many grasp candidates the annotation offers.
    """

    @classproperty
    def grasp_strategy(cls) -> GraspStrategy:
        """
        :return: Where the annotation may be grasped.
        """
        return GraspFromAnySide()

    def grasp_candidates(
        self,
        *,
        model_registry: ModelRegistry | None = None,
        result_pattern: Callable[[], Match[GraspResult]] | None = None,
    ) -> list[GraspCandidate]:
        """
        The grasps this annotation offers, in no particular order: those of its
        :meth:`grasped_part` when it is grasped at one of its parts; otherwise
        :meth:`drawn_grasp_candidates`, or the :meth:`default_grasp_candidates` while no
        model is given.

        :param model_registry: Answers the statement of where the object may be grasped.
        :param result_pattern: Builds the pattern of the result the grasps asked of
            ``model_registry`` are to have had, such as
            :meth:`~semantic_digital_twin.grasping.object_relative_grasp.GraspResult.lifting_pattern`;
            any result when ``None``.
        """
        part = self.grasped_part()
        if part is not self:
            return part.grasp_candidates(
                model_registry=model_registry, result_pattern=result_pattern
            )
        if model_registry is None:
            return self.default_grasp_candidates()
        return self.drawn_grasp_candidates(
            model_registry=model_registry, result_pattern=result_pattern
        )

    def default_grasp_candidates(self) -> list[GraspCandidate]:
        """
        :return: The grasps offered while no model is given: the object at its own
            origin, approached from evenly spaced yaws about its
            z-axis, which needs no knowledge of its shape.
        """
        return [
            GraspCandidate(
                graspable=self,
                grasp_pose=Pose3Dimensional(
                    orientation=RotationMatrix.from_rpy(yaw=yaw).quaternion,
                    reference_frame=self.root,
                ),
            )
            for yaw in np.linspace(
                0, 2 * np.pi, self.grasp_candidate_count, endpoint=False
            )
        ]

    def drawn_grasp_candidates(
        self,
        *,
        model_registry: ModelRegistry | None = None,
        result_pattern: Callable[[], Match[GraspResult]] | None = None,
    ) -> list[GraspCandidate]:
        """
        :param model_registry: Answers the statement of :attr:`grasp_strategy`;
            ``None`` draws uniformly from what it allows.
        :param result_pattern: Builds the pattern of the result the grasps are to have
            had; any result when ``None``.
        :return: Grasps drawn from the statement of :attr:`grasp_strategy` that reach the
            surface of the object, at most :attr:`grasp_candidate_count` of them.
        """
        grasps = draw_grasps(
            self.grasp_strategy.statement(
                graspable=self, result_pattern=result_pattern
            ),
            self.grasp_candidate_count,
            model_registry,
        )
        return [
            grasp.grasp_candidate(graspable=self)
            for grasp in grasps
            if grasp.reaches_surface_of(graspable=self)
        ]

    def grasp_surface(self) -> trimesh.Trimesh:
        """
        :return: The surface that grasps are placed on, in the root body's frame:
            that of every body the annotation references, its parts included, each as
            what it looks like, or else what it collides as.
        :raises NoGraspGeometry: If none of the bodies has either.
        """
        surfaces = []
        for body in self._distinct_bodies():
            shapes = body.visual or body.collision
            if not shapes:
                continue
            surface = shapes.combined_mesh
            if body is not self.root:
                surface.apply_transform(
                    self._world.compute_forward_kinematics_np(root=self.root, tip=body)
                )
            surfaces.append(surface)
        if not surfaces:
            raise NoGraspGeometry(graspable=self)
        return trimesh.util.concatenate(surfaces)

    def grasp_axis(self) -> LineSegment3Dimensional:
        """
        :return: The axis an elongated object is grasped around, in the root body's
            frame: through the centre of the bounding box of :meth:`grasp_surface`,
            along its longest extent, from its lower to its upper end.
        :raises NoGraspGeometry: If the object has no grasp surface.
        """
        lowest, highest = self.grasp_surface().bounds
        axis_index = int(np.argmax(highest - lowest))
        start, end = (lowest + highest) / 2, (lowest + highest) / 2
        start[axis_index], end[axis_index] = lowest[axis_index], highest[axis_index]
        return LineSegment3Dimensional(
            start=Point3Dimensional.from_iterable(
                data=start, reference_frame=self.root
            ),
            end=Point3Dimensional.from_iterable(data=end, reference_frame=self.root),
        )

    def grasped_part(self) -> IsGraspable:
        """
        :return: The annotation whose surface the object is grasped at; the object
            itself unless one of its parts is grasped instead.
        """
        return self


@dataclass(eq=False, kw_only=True)
class HasDrawnGraspsByDefault(IsGraspable, Mixin):
    """
    A mixin class for semantic annotations whose shape is known well enough that, while
    no model is given, their grasps are drawn uniformly from where their
    :attr:`grasp_strategy` allows instead of taken at their origin.
    """

    def default_grasp_candidates(self) -> list[GraspCandidate]:
        """
        :return: Grasps drawn uniformly from where :attr:`grasp_strategy` allows.
        """
        return self.drawn_grasp_candidates()


@dataclass(eq=False, kw_only=True)
class HasRootRegion(HasRootKinematicStructureEntity[Region], Mixin):
    """
    A mixin class for semantic annotations that have a region.
    """

    @classmethod
    def create_with_new_region_in_world(
        cls,
        *,
        name: str,
        world: World,
        world_root_T_self: HomogeneousTransformationMatrix3Dimensional | None = None,
        parent_connection_specification: ConnectionSpecification | None = None,
        scale: Scale | None = None,
    ) -> Self:
        """
        Create a new semantic annotation with a new region in the given world.

        :param name: The name of the semantic annotation.
        :param world: The world to add the annotation and region to.
        :param world_root_T_self: The initial pose of the region in the world root
            frame.
        :param parent_connection_specification: Connection attaching the region to the
            world root. When omitted, the entity is fixed to the world root.
        :param scale: The scale used to generate the region area geometry.
        :return: The created semantic annotation instance.
        """
        return cls.get_annotation_specification(
            name=name,
            root_specification=cls.get_default_root_kinematic_structure_entity_specification(
                scale=scale
            ),
            parent_connection_specification=parent_connection_specification,
        ).spawn(world=world, parent_T_self=world_root_T_self)

    @classmethod
    def get_default_root_kinematic_structure_entity_specification(
        cls,
        *,
        name: str | None = None,
        scale: Scale | None = None,
        connection_specification: ConnectionSpecification | None = None,
    ) -> RegionSpecification:
        """
        Build the default region specification whose geometry matches what
        :meth:`create_with_new_region_in_world` generates.

        .. warning:: The result carries no annotation. Spawning it directly puts a bare
            region into the world; pass it to :meth:`get_annotation_specification` to
            obtain the annotation.

        :param name: The name of regions created from the specification. ``None`` leaves
            naming to the spawning annotation, which overrides it with its own name.
        :param scale: The scale used to generate the region area geometry. ``None`` yields a
            geometry-less specification, matching the bare region of the base factory.
        :param connection_specification: Connection attaching the entity to its parent.
            ``None`` defers to the annotation type's default at spawn time.
        :return: A region specification.
        """
        if scale is None:
            return RegionSpecification(
                name=name, connection_specification=connection_specification
            )
        return RegionSpecification.from_event(
            name=name,
            event=scale.to_simple_event().as_composite_set(),
            connection_specification=connection_specification,
        )


@dataclass(eq=False, kw_only=True)
class HasMovableJoint(HasRootBody, Mixin, ABC):
    """
    A mixin class for semantic annotations whose root moves relative to its parent, such
    as a door on its hinge or a drawer on its rails.
    """

    @property
    def movable_joint(self) -> ActiveConnection1DOF | None:
        """
        The connection the root hangs from, which moves the annotation relative to its
        parent.

        ``None`` while the root cannot move, such as a door fixed to its parent before
        it is mounted on a hinge.
        """
        parent_connection = self.root.parent_connection
        return (
            parent_connection
            if isinstance(parent_connection, ActiveConnection1DOF)
            else None
        )

    @property
    def opening_ratio(self) -> float:
        """
        How far the root stands along the travel of :attr:`movable_joint`: ``0`` at its
        lower limit, where a door or drawer stands closed, and ``1`` at its upper limit.
        """
        if self.movable_joint is None:
            raise MissingMovableJointError(semantic_annotation=self)
        limits = self.movable_joint.dof.limits
        return (self.movable_joint.position - limits.lower.position) / (
            limits.upper.position - limits.lower.position
        )

    @abstractmethod
    def calculate_self_T_movable_joint(
        self, *, axis: Vector3Dimensional
    ) -> HomogeneousTransformationMatrix3Dimensional:
        """
        Calculate where the joint that moves this annotation sits, relative to its root.

        :param axis: The axis the joint moves along or about, in the root frame.
        :return: The pose of the joint frame in the root frame.
        """

    def mount_on_movable_joint(
        self, *, connection_specification: ScrewAxisConnectionSpecification
    ) -> ScrewAxisConnection:
        """
        Replace the connection the root hangs from with one built from
        ``connection_specification``, placed where
        :meth:`calculate_self_T_movable_joint` puts the joint, keeping the annotation
        where it is.

        :param connection_specification: The joint to mount on. Its own
            ``connection_T_child`` is ignored, and the specification is left unchanged.
        :return: The connection the root now hangs from.
        """
        placed_specification = dataclasses.replace(
            connection_specification,
            connection_T_child=self.calculate_self_T_movable_joint(
                axis=connection_specification.screw_axis.unit_direction
            ).inverse(),
        )
        return placed_specification.reconnect(world=self._world, child=self.root)


THasRootBody = TypeVar("THasRootBody", bound=HasRootBody)
"""
A type variable for HasRootBody.
"""


@dataclass(eq=False, kw_only=True)
class IsStorageSpace(HasRootBody, Generic[THasRootBody], SubClassSafeGeneric):
    """
    A mixin class for semantic annotations that represent storage spaces.

    Used to afterthefact add object for example to a table, and have those objects move
    with the table when it is moved.
    """

    objects: list[THasRootBody] = field(default_factory=list, hash=False, kw_only=True)
    """
    The occupants currently contained in/on this annotation.
    """

    @synchronized_attribute_modification
    def add_object(self, *, stored_object: HasRootBody) -> None:
        """
        Move ``stored_object`` below the root of this storage space and add it to
        :attr:`objects`; the change is recorded as a world model modification, so it reaches synchronized
        worlds.
        """
        self._world.move_branch(
            branch_root=stored_object.root,
            new_parent=self.root,
            enable_unsafe_inside_world_block=True,
        )
        self.objects.append(stored_object)

    def get_objects_of_type(
        self, *, object_type: type[SemanticAnnotation]
    ) -> list[HasRootBody]:
        """
        Returns all objects of a given type in the semantic annotation.

        ..warning:: object_type does not have to be a subclass of HasRootBody, as some semantic concepts, for example
        Food may not necessarily inherit from HasRootBody, but some objects stored in here may inherit from Food as well
        as HasRootBody.

        :param object_type: The type of the semantic annotations to return.

        :return: A list of HasRootBody objects of the given type.
        """
        return [obj for obj in self.objects if isinstance(obj, object_type)]


@dataclass(eq=False, kw_only=True)
class HasSupportingSurface(IsStorageSpace, Mixin):
    """
    A semantic annotation that represents a supporting surface.
    """

    supporting_surface: Region = field(default=None)
    """
    The supporting surface region of the semantic annotation.
    """

    def calculate_supporting_surface(
        self,
        *,
        upward_threshold: float = 0.95,
        clearance_threshold: float = 0.5,
        min_surface_area: float = 0.0225,  # 15cm x 15cm
    ) -> Region | None:
        """
        Calculate the supporting surface region for the semantic annotation, add it to
        the world, and set it as the supporting surface of self.

        :param upward_threshold: The threshold for the face normal to be considered
            upward-facing.
        :param clearance_threshold: The threshold for the vertical clearance above the
            surface.
        :param min_surface_area: The minimum area for a surface to be considered a
            supporting surface.
        :return: The supporting surface region, or None if no suitable region could be
            found.
        """
        mesh = self.root.combined_mesh
        if mesh is None:
            return None
        # --- Find upward-facing faces ---
        normals = mesh.face_normals
        upward_mask = normals[:, 2] > upward_threshold

        if not upward_mask.any():
            return None

        # --- Find connected upward-facing regions ---
        upward_face_indices = np.nonzero(upward_mask)[0]
        submesh_up = mesh.submesh([upward_face_indices], append=True)
        face_groups = submesh_up.split(only_watertight=False)

        # Compute total area for each group
        large_groups = [g for g in face_groups if g.area >= min_surface_area]

        if not large_groups:
            return None

        # --- Merge qualifying upward-facing submeshes ---
        candidates = trimesh.util.concatenate(large_groups)

        # --- Check vertical clearance using ray casting ---
        face_centers = candidates.triangles_center
        ray_origins = face_centers + np.array([0, 0, 0.01])  # small upward offset
        ray_dirs = np.tile([0, 0, 1], (len(ray_origins), 1))

        locations, index_ray, _ = mesh.ray.intersects_location(
            ray_origins=ray_origins, ray_directions=ray_dirs
        )

        # Compute distances to intersections (if any)
        distances = np.full(len(ray_origins), np.inf)
        distances[index_ray] = np.linalg.norm(
            locations - ray_origins[index_ray], axis=1
        )

        # Filter faces with enough space above
        clear_mask = (distances > clearance_threshold) | np.isinf(distances)

        if not clear_mask.any():
            return None

        candidates_filtered = candidates.submesh([clear_mask], append=True)

        # --- Build the region ---
        # The region is placed where the surface was found, relative to the root's
        # origin, so that it lies on top of the root wherever that origin is
        vertices = candidates_filtered.vertices
        self_P_supporting_surface = vertices.mean(axis=0)
        points_3d = [
            Point3Dimensional(
                x,
                y,
                z,
                reference_frame=self.root,
            )
            for x, y, z in vertices - self_P_supporting_surface
        ]
        supporting_surface = Region.from_3d_points(
            name=PrefixedName(
                name=f"{self.root.name.name}_supporting_surface_region",
                prefix=self.root.name.prefix,
            ),
            points_3d=points_3d,
        )

        x, y, z = self_P_supporting_surface
        self_C_supporting_surface = FixedConnection(
            parent=self.root,
            child=supporting_surface,
            parent_T_connection_expression=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=x, y=y, z=z, reference_frame=self.root
            ),
        )
        self._world.add_region(region=supporting_surface)
        self._world.add_connection(connection=self_C_supporting_surface)
        self.add_supporting_surface(region=supporting_surface)
        return supporting_surface

    def infer_objects_on_surface(self):
        """
        Infer and add objects that are supported by this surface to the storage space.

        This method queries the world for bodies that are supported by this annotation's
        root body, finds their corresponding semantic annotations, and adds them to the
        objects list if they are not already present.
        """
        bodies = variable_from(self._world.bodies_with_collision)
        body = entity(bodies).where(
            SupportedBy(
                supported=bodies,
                supporting=self.root,
            )
        )
        objects = an(
            entity(
                semantic_annotation := variable(
                    HasRootBody, domain=self._world.semantic_annotations
                )
            ).where(semantic_annotation.root == body)
        ).evaluate()
        for obj in objects:
            if obj in self.objects:
                continue
            self.add_object(stored_object=obj)

    @synchronized_attribute_modification
    def add_supporting_surface(self, *, region: Region) -> None:
        """
        Move ``region`` below the root and make it the :attr:`supporting_surface`;
        the change is recorded as a world model modification, so it reaches synchronized
        worlds.
        """
        self._world.move_branch(
            branch_root=region,
            new_parent=self.root,
            enable_unsafe_inside_world_block=True,
        )
        self.supporting_surface = region

    def sample_points_from_surface(
        self,
        *,
        body_to_sample_for: HasRootBody | None = None,
        category_of_interest: type[SemanticAnnotation] | None = None,
        amount: int = 100,
    ) -> list[Point3Dimensional]:
        """
        Samples points from a surface around the semantic annotation.

        The surface is determined by the supporting surface of the semantic annotation and is truncated by the objects on the surface. The points are sampled
        using a Gaussian mixture model.

        ..warning:: Calling this method when the self.supporting_surface is None will cause the method to calculate the
            surface and add it to the world, resulting in model updates being published if the synchronizer is running.

        :param body_to_sample_for: The physical object to sample points for.
        :param category_of_interest: The type of object sample points around.
        :param amount: The number of points to sample.

        :return: A list of sampled points, sorted by distance to the around_object.
        """
        if self.supporting_surface is None:
            with self._world.modify_world():
                supporting_surface = self.calculate_supporting_surface()
            if supporting_surface is None:
                return []

        largest_xy_object_dimension = 0.1
        z_object_dimension = 0.0
        if body_to_sample_for:
            largest_xy_object_dimension = body_to_sample_for.root.combined_mesh.extents[
                :2
            ].max()
            z_object_dimension = body_to_sample_for.root.combined_mesh.extents[2]

        self_max_z = self.supporting_surface.area.max_point.z
        z_coordinate = np.full(
            (amount, 1),
            self_max_z + (z_object_dimension / 2),
        )

        surface_circuit = self._build_surface_sampler(
            category_of_interest=category_of_interest,
            object_bloat=largest_xy_object_dimension,
        )

        if surface_circuit is None:
            return []

        samples = surface_circuit.sample(amount=amount)
        samples = samples[
            np.argsort(surface_circuit.log_likelihood(events=samples))[::-1]
        ]
        samples = np.concatenate((samples, z_coordinate), axis=1)

        if category_of_interest:
            return [
                Point3Dimensional(*s[1:], reference_frame=self.supporting_surface)
                for s in samples
            ]
        return [
            Point3Dimensional(*s, reference_frame=self.supporting_surface)
            for s in samples
        ]

    def _build_surface_sampler(
        self,
        *,
        category_of_interest: type[SemanticAnnotation] | None = None,
        object_bloat: float = 0.1,
    ):
        """
        Build a probabilistic circuit representing the supporting surface, truncated by
        the objects on the surface, and with Gaussian mixtures around the objects of
        interest.

        :param category_of_interest: The type of object sample points around.
        :param object_bloat: The amount of bloat to apply to the object event.
        """
        truncated_event_2d = self._2d_surface_sample_space_excluding_objects(
            object_bloat=object_bloat
        )

        objects_of_interest = (
            self.get_objects_of_type(object_type=category_of_interest)
            if category_of_interest
            else []
        )
        if objects_of_interest:
            return self._2d_gaussian_sampler_from_2d_sample_space(
                objects_of_interest=objects_of_interest,
                # using values too low makes sampling from truncated gaussians very unstable
                variance=1,
                sample_space=truncated_event_2d,
            )
        else:
            return uniform_measure_of_event(truncated_event_2d)

    def _2d_surface_sample_space_excluding_objects(
        self, *, object_bloat: float
    ) -> Event:
        """
        Compute a 2D event representing the supporting surface, truncated by the objects
        on the surface.

        :param object_bloat: The amount of bloat to apply to the object events.
        """
        area_of_self = BoundingBoxCollection.from_shapes(
            shapes=self.supporting_surface.area
        )
        area_of_self.transform_all_shapes_to_own_frame()
        event = area_of_self.event

        event_2d = event.marginal(variables=SpatialVariables.xy)
        for obj in self.objects:
            bounding_box = obj.root.collision.bounding_box_collection_in_frame(
                reference_frame=self.supporting_surface
            ).bounding_box()
            bounding_box.enlarge_all(amount=object_bloat)
            object_event = bounding_box.simple_event.as_composite_set()
            object_event_2d = object_event.marginal(variables=SpatialVariables.xy)
            event_2d = event_2d - object_event_2d
        return event_2d

    def _2d_gaussian_sampler_from_2d_sample_space(
        self,
        *,
        objects_of_interest: list[HasRootBody],
        variance: float,
        sample_space: Event,
    ) -> ProbabilisticCircuit | None:
        """
        Create a Gaussian mixture model from a list of points, truncated by an event.

        :param objects_of_interest: Objects of interest to sample around. The Gaussian
            mixtures will be centered around the positions of these objects on the
            surface.
        :param variance: The standard deviation to use for the Gaussian mixtures.
        :param sample_space: The event to truncate the Gaussian mixture model with.
        :return: A probabilistic circuit representing the Gaussian mixture model
            truncated by the event, or None if the event has zero measure.
        """
        surface_circuit = self._untruncated_2d_gaussian_sampler(
            objects_of_interest=objects_of_interest,
            variance=variance,
        )
        sample_space.fill_missing_variables(variables=surface_circuit.variables)
        surface_circuit.log_truncated_in_place(event=sample_space)

        return surface_circuit

    def _untruncated_2d_gaussian_sampler(
        self,
        *,
        objects_of_interest: list[HasRootBody],
        variance: float,
    ) -> ProbabilisticCircuit:
        """
        Create a Gaussian mixture model from a list of points, without truncation.

        This method is extracted from the `_2d_gaussian_sampler_from_2d_sample_space`
        method so that the generated distribution can be tested properly, which cannot
        be done after truncation.
        """
        surface_circuit = ProbabilisticCircuit()
        surface_circuit_root = SumUnit(probabilistic_circuit=surface_circuit)

        objects_of_interest_variable = Symbolic(
            name="objects_of_interest",
            domain=EventSet.from_iterable(iterable=objects_of_interest),
        )

        for object_of_interest in objects_of_interest:
            surface_P_obj = self._world.transform(
                spatial_object=object_of_interest.root.global_transform,
                target_frame=self.supporting_surface,
            )

            p_object_root = ProductUnit(probabilistic_circuit=surface_circuit)
            surface_circuit_root.add_subcircuit(
                subcircuit=p_object_root, log_weight=1.0
            )

            object_of_interest_p = make_dirac(
                objects_of_interest_variable, object_of_interest
            )

            x_p = GaussianDistribution(
                variable=SpatialVariables.x.value,
                location=float(surface_P_obj.x),
                scale=variance,
            )
            y_p = GaussianDistribution(
                variable=SpatialVariables.y.value,
                location=float(surface_P_obj.y),
                scale=variance,
            )

            p_object_root.add_subcircuit(
                subcircuit=leaf(object_of_interest_p, surface_circuit)
            )
            p_object_root.add_subcircuit(subcircuit=leaf(x_p, surface_circuit))
            p_object_root.add_subcircuit(subcircuit=leaf(y_p, surface_circuit))

        return surface_circuit

    def spawn_bounding_boxes_as_region(
        self,
        *,
        boxes: BoundingBoxCollection[VolumetricBoundingBox, Point3Dimensional],
        name: PrefixedName | None = None,
        color: Color | None = None,
    ) -> Region:
        """
        Spawn a collection of bounding boxes as a region, connected to this
        annotation's root with a fixed connection.

        :param boxes: The bounding boxes to spawn, e.g. the free space of a graph of
            convex sets.
        :param name: The name of the region. Defaults to "region".
        :param color: The color of the region. Defaults to a translucent green.
        :return: The region.
        """
        if name is None:
            name = PrefixedName(name="region")
        if color is None:
            color = Color.from_red_green_blue(red=0.5, green=1.0, blue=0.5, opacity=0.5)

        shapes = boxes.to_shape_collection()
        shapes.dye_shapes(color=color)
        region = Region.from_shape_collection(name=name, shape_collection=shapes)

        with self._world.modify_world():
            self._world.add_region(region=region)
            self._world.add_connection(
                connection=FixedConnection(parent=self.root, child=region)
            )
        return region

    def planar_free_space(
        self,
        *,
        max_height: float = 2.0,
        tolerance: float = 0.001,
        bloat_obstacles: float = 0.0,
        bloat_walls: float = 0.0,
        semantic_wall_annotation: Wall | None = None,
        obstacle_height_clearance: float = 0.01,
    ) -> PlanarGraphOfBoundingBoxes:
        """
        Build a graph of the free space above this supporting surface, from the
        surface's own top up to ``max_height``.

        The search space is derived from :attr:`supporting_surface`'s own area -- its
        x,y extent bounds the navigable region, and the height range determines which
        obstacles in the world count as blocking.

        ..warning:: Calling this method when :attr:`supporting_surface` is None will
            cause the method to calculate the surface and add it to the world, resulting
            in model updates being published if the synchronizer is running.

        :param max_height: The height of the free space above the surface.
        :param tolerance: The tolerance for the intersection when calculating the
            connectivity.
        :param bloat_obstacles: The amount to bloat the obstacles.
        :param bloat_walls: The amount to bloat wall obstacles.
        :param semantic_wall_annotation: An optional wall annotation to be considered
            as an obstacle.
        :param obstacle_height_clearance: The amount every obstacle bounding box gets
            expanded by in z, regardless of ``bloat_obstacles``/``bloat_walls``. The
            search space starts comfortably above that many times over above the
            surface's own top, so the surface's own body never registers as an
            obstacle to the free space built over it.
        :raises NoSupportingSurfaceError: If no surface is attached and none can be
            derived from this annotation's geometry.
        :return: The graph of the free space above this surface.
        """
        return self._world.build_planar_free_space(
            specification=PlanarFreeSpaceSpecification(
                annotation=self,
                max_height=max_height,
                tolerance=tolerance,
                bloat_obstacles=bloat_obstacles,
                bloat_walls=bloat_walls,
                semantic_wall_annotation=semantic_wall_annotation,
                obstacle_height_clearance=obstacle_height_clearance,
            )
        )


@dataclass(frozen=True, kw_only=True)
class PlanarFreeSpaceSpecification:
    """
    Which free space above the supporting surface of an annotation is asked for.
    """

    annotation: HasSupportingSurface
    """
    The annotation whose supporting surface the free space lies above.
    """

    max_height: float
    """
    The height of the free space above the surface.
    """

    tolerance: float
    """
    The tolerance for the intersection when calculating the connectivity.
    """

    bloat_obstacles: float
    """
    The amount to bloat the obstacles.
    """

    bloat_walls: float
    """
    The amount to bloat wall obstacles.
    """

    semantic_wall_annotation: Wall | None
    """
    An optional wall annotation to be considered as an obstacle.
    """

    obstacle_height_clearance: float
    """
    The amount every obstacle bounding box gets expanded by in z.
    """

    def build(self) -> PlanarGraphOfBoundingBoxes:
        """
        :return: The graph of the free space above the supporting surface of
            :attr:`annotation`, see :meth:`HasSupportingSurface.planar_free_space`.
        :raises NoSupportingSurfaceError: If no surface is attached and none can be
            derived from the geometry of :attr:`annotation`.
        """
        from semantic_digital_twin.semantic_annotations.semantic_annotations import (
            SemanticEnvironmentAnnotation,
        )
        from semantic_digital_twin.world_description.graph_of_convex_sets.boxes import (
            PlanarGraphOfBoundingBoxes,
        )

        world = self.annotation._world
        if self.annotation.supporting_surface is None:
            with world.modify_world():
                if self.annotation.calculate_supporting_surface() is None:
                    raise NoSupportingSurfaceError(annotation=self.annotation)

        # The surface's own frame lies on its top, so the free space and the paths
        # through it are expressed relative to what stands on it.
        origin = HomogeneousTransformationMatrix3Dimensional(
            reference_frame=self.annotation.supporting_surface
        )
        surface_box = (
            self.annotation.supporting_surface.area.bounding_box_collection_at_origin(
                origin=origin
            ).bounding_box()
        )

        surface_top = surface_box.max_z + 2 * self.obstacle_height_clearance
        search_space = BoundingBoxCollection(
            shapes=[
                VolumetricBoundingBox(
                    min_x=surface_box.min_x,
                    min_y=surface_box.min_y,
                    min_z=surface_top,
                    max_x=surface_box.max_x,
                    max_y=surface_box.max_y,
                    max_z=surface_top + self.max_height,
                    origin=origin,
                )
            ],
            reference_frame=self.annotation.supporting_surface,
        )

        semantic_obstacle_annotation = SemanticEnvironmentAnnotation(
            root=world.root, _world=world
        )

        return PlanarGraphOfBoundingBoxes.free_space_from_semantic_annotation(
            search_space=search_space,
            semantic_obstacle_annotation=semantic_obstacle_annotation,
            semantic_wall_annotation=self.semantic_wall_annotation,
            tolerance=self.tolerance,
            bloat_obstacles=self.bloat_obstacles,
            bloat_walls=self.bloat_walls,
            obstacle_height_clearance=self.obstacle_height_clearance,
        )


@dataclass(eq=False, kw_only=True)
class HasCaseAsRootBody(HasSupportingSurface, Mixin):
    """
    A mixin class for semantic annotations that have a case as root body.
    """

    @classproperty
    @abstractmethod
    def _hole_direction_axis(cls) -> Vector3Dimensional:
        """
        The unit vector along the direction of the physical hole of the geometry, without
        a reference frame.

        Used to build this type's default geometry before any instance/root body exists to
        serve as a reference frame. Use :attr:`hole_direction` instead once an instance
        exists.
        """

    @property
    def hole_direction(self) -> Vector3Dimensional:
        """
        The direction of the physical hole of the geometry.

        For a drawer for example, this would always be Z.
                ..warning:: This does not describe the axis along, for example, a drawer opens. Its the physical opening where
                you can put something into the drawer.
        """
        return Vector3Dimensional.from_iterable(
            data=self._hole_direction_axis.to_np(), reference_frame=self.root
        )

    @classmethod
    def _create_container_event(cls, *, scale: Scale, wall_thickness: float) -> Event:
        """
        Return an event representing a container with walls of a specified thickness.

        :param scale: The scale of the container.
        :param wall_thickness: The thickness of the walls.
        :return: The event representing the container.
        """
        outer_box = scale.to_simple_event()
        inner_box = Scale(
            x=scale.x - wall_thickness,
            y=scale.y - wall_thickness,
            z=scale.z - wall_thickness,
        ).to_simple_event(
            extend_result_in_direction=cls._hole_direction_axis, amount=wall_thickness
        )

        container_event = outer_box.as_composite_set() - inner_box.as_composite_set()

        return container_event

    @classmethod
    def get_default_root_kinematic_structure_entity_specification(
        cls,
        *,
        name: str | None = None,
        scale: Scale | None = None,
        connection_specification: ConnectionSpecification | None = None,
        wall_thickness: float = 0.01,
    ) -> BodySpecification:
        """
        Build the default body specification for a container/case, matching the hollow
        geometry generated by :meth:`create_with_new_body_in_world`.

        :param name: The name of bodies created from the specification.
        :param scale: The outer scale of the case. Defaults to a unit :class:`Scale`
            when omitted.
        :param wall_thickness: The thickness of the case walls.
        :param connection_specification: Connection attaching the entity to its parent.
            ``None`` defers to the annotation type's default at spawn time.
        :return: A body specification with hollow container geometry.
        """
        scale = scale if scale is not None else Scale()
        return BodySpecification.from_event(
            name=name,
            event=cls._create_container_event(
                scale=scale, wall_thickness=wall_thickness
            ),
            connection_specification=connection_specification,
        )


# %% open container


@dataclass(eq=False, kw_only=True)
class HasContainerOpening(HasRootBody, Mixin):
    """
    Mixin for a container open at the top of its collision bounding box, which a
    substance enters through and leaves over the lip of its wall.
    """

    upright_softening: ClassVar[float] = 1e-2
    """
    Length of the horizontal part of the up axis below which the exit point moves
    smoothly from the rim centre to the rim edge, since the pour side is undefined at
    the upright pose.
    """

    @property
    def tilt(self) -> sm.Scalar:
        """
        Symbolic angle between this container's up axis and the vertical, in radians.
        """
        return sm.safe_acos(self.opening_direction().z)

    @property
    def opening_radius(self) -> float:
        """
        Radius of the circle inscribed in this container's opening, in metres.
        """
        scale = self.root.collision.scale
        return min(scale.x, scale.y) / 2

    @property
    def lip_offset(self) -> sm.Scalar:
        """
        Symbolic horizontal distance from the centre of this container's opening to the
        lip it pours over, on the side it leans to, in metres.
        """
        collision = self.root.collision
        lower = collision.min_point
        upper = collision.max_point
        container_P_rim_exit = self._rim_exit_point()
        return sm.sqrt(
            (container_P_rim_exit.x - (lower.x + upper.x) / 2) ** 2
            + (container_P_rim_exit.y - (lower.y + upper.y) / 2) ** 2
        )

    def opening_direction(self) -> Vector3Dimensional:
        """
        :return: Symbolic world-frame direction the opening faces, the container's up
            axis.
        """
        world_R_container = self._world.compose_forward_kinematics_expression(
            root=self._world.root, tip=self.root
        ).rotation_matrix
        return world_R_container.z_vector()

    def opening_point(self) -> Point3Dimensional:
        """
        :return: Symbolic world-frame centre of this container's opening, where a substance
            enters and leaves: the horizontal centre of the collision bounding box's top
            face.
        """
        lower = self.root.collision.min_point
        upper = self.root.collision.max_point
        container_P_opening = Point3Dimensional(
            x=(lower.x + upper.x) / 2,
            y=(lower.y + upper.y) / 2,
            z=upper.z,
            reference_frame=self.root,
        )
        world_T_container = self._world.compose_forward_kinematics_expression(
            root=self._world.root, tip=self.root
        )
        world_P_opening = world_T_container @ container_P_opening
        world_P_opening.reference_frame = self._world.root
        return world_P_opening

    def substance_exit_point(self) -> Point3Dimensional:
        """
        :return: Symbolic world-frame point on the rim over which the substance pours: the rim
            centre while upright, the rim edge on the pour side once tilted.
        """
        world_T_container = self._world.compose_forward_kinematics_expression(
            root=self._world.root, tip=self.root
        )
        world_P_rim_exit = world_T_container @ self._rim_exit_point()
        world_P_rim_exit.reference_frame = self._world.root
        return world_P_rim_exit

    def _rim_exit_point(self) -> Point3Dimensional:
        """
        :return: Symbolic rim exit point in the container frame: the rim edge opposite
            the horizontal part of the world's up axis seen from the container, reached
            smoothly from the rim centre as the container tilts.
        """
        collision = self.root.collision
        lower = collision.min_point
        upper = collision.max_point
        container_R_world = self._world.compose_forward_kinematics_expression(
            root=self.root, tip=self._world.root
        ).rotation_matrix
        container_V_up = container_R_world.z_vector()
        tilt_magnitude_squared = (
            container_V_up.x * container_V_up.x + container_V_up.y * container_V_up.y
        )
        normalization = sm.sqrt(tilt_magnitude_squared + self.upright_softening**2)
        half_extent_x = (upper.x - lower.x) / 2
        half_extent_y = (upper.y - lower.y) / 2
        return Point3Dimensional(
            x=(lower.x + upper.x) / 2
            - container_V_up.x / normalization * half_extent_x,
            y=(lower.y + upper.y) / 2
            - container_V_up.y / normalization * half_extent_y,
            z=upper.z,
            reference_frame=self.root,
        )

    def substance_exit_velocity(
        self, *, exit_speed: sm.ScalarData
    ) -> Vector3Dimensional:
        """
        A substance leaving over a rim slides off without a vertical launch, so the exit
        speed acts along the horizontal part of the opening direction only: the stream
        is the faster the further the opening leans from vertical.

        :param exit_speed: Speed of the substance leaving the container, in metres per
            second.
        :return: Symbolic world-frame velocity the departing substance travels with.
        """
        world_V_opening = self.opening_direction()
        return Vector3Dimensional(
            x=exit_speed * world_V_opening.x,
            y=exit_speed * world_V_opening.y,
            z=sm.Scalar(0.0),
            reference_frame=self._world.root,
        )


# %% fill-level container


@dataclass(eq=False, kw_only=True)
class HasFillLevel(HasContainerOpening, FillLevelSource, Mixin):
    """
    Mixin that gives a container a fill level in ``[0, 1]``, the position of a virtual
    :class:`FillLevelConnection` below its root created by :meth:`initialize_fill_level`.

    The container drains by :attr:`fill_equation` as it tilts, and pours into another
    container only while the :class:`PouringStream` between them lands in that
    container's opening.
    """

    fill_equation: PouringEquation | None = None
    """
    How this container drains as it tilts.
    """

    measured_capacity: float | None = None
    """
    The volume this container holds at full fill, in cubic metres, where it was
    measured, or ``None`` to read it off the collision geometry.
    """

    @classproperty
    def height_gate_sharpness(cls) -> float:
        """
        Logistic steepness of the gate closing as a source's lip sinks to this
        container's opening, per container height of clearance.
        """
        return 80.0

    @classproperty
    def overlap_gate_sharpness(cls) -> float:
        """
        Logistic steepness of the gate closing as a stream lands away from this
        container's opening, per opening radius of distance.
        """
        return 80.0

    # %% fill level

    @property
    def fill_connection(self) -> FillLevelConnection | None:
        """
        The connection below the root whose position is the fill level; ``None`` until
        :meth:`initialize_fill_level` created it.
        """
        for child in self.root.child_kinematic_structure_entities:
            if isinstance(child.parent_connection, FillLevelConnection):
                return child.parent_connection
        return None

    @property
    def fill_level(self) -> float:
        """
        Current fill level in ``[0, 1]``.
        """
        return float(self.fill_connection.fill_level)

    @property
    def fill_position(self) -> sm.Scalar:
        """
        Symbolic normalized fill level, the position of the fill-level degree of
        freedom.
        """
        return self.fill_connection.fill_dof.variables.position

    @property
    def capacity(self) -> float:
        """
        Volume this container holds at full fill, in cubic metres: the measured capacity
        where there is one, otherwise the box the collision geometry's extents bound.
        """
        if self.measured_capacity is not None:
            return self.measured_capacity
        return self.root.collision.scale.volume

    @synchronized_attribute_modification
    def set_fill_equation(self, *, fill_equation: PouringEquation) -> None:
        """
        :param fill_equation: How this container drains from now on.
        """
        self.fill_equation = fill_equation

    def create_pouring_equation(
        self,
        *,
        outflow_rate_constant: float,
        discharge_coefficient: float,
        repose_angle: float,
    ) -> PouringEquation:
        """
        The contents fill the collision geometry's box and pour over its top edge.

        :param outflow_rate_constant: Outflow rate constant of the drain.
        :param discharge_coefficient: Scales the Torricelli exit speed.
        :param repose_angle: Tilt past the geometric onset before the contents flow, in
            radians.
        :return: The drain of this container.
        """
        return PouringEquation(
            container_height=self.root.collision.scale.z,
            outflow_rate_constant=outflow_rate_constant,
            discharge_coefficient=discharge_coefficient,
            repose_angle=repose_angle,
        )

    def initialize_fill_level(
        self,
        *,
        initial_fill: float = 1.0,
        outflow_rate_constant: float = 1.0,
        discharge_coefficient: float = PouringEquation.discharge_coefficient,
        repose_angle: float = 0.0,
    ) -> None:
        """
        Create the virtual fill-level degree of freedom and the drain; call it after the
        annotation's collision geometry is set.

        :param initial_fill: Starting fill level in ``[0, 1]``.
        :param outflow_rate_constant: Outflow rate constant of the drain.
        :param discharge_coefficient: Scales the Torricelli exit speed to a realistic
            pour range.
        :param repose_angle: Tilt past the geometric onset before the contents flow, in
            radians.
        :raises FillLevelAlreadyInitializedError: If the fill level is already
            initialized.
        """
        if self.fill_connection is not None:
            raise FillLevelAlreadyInitializedError(container=self)
        world = self._world
        fill_level_body = Body(
            name=PrefixedName(name=f"{self.root.name.name}_fill_level_phantom")
        )
        with world.modify_world():
            world.add_body(body=fill_level_body)
            connection = FillLevelConnection.create_with_dofs(
                world=world,
                parent=self.root,
                child=fill_level_body,
                dof_limits=DegreeOfFreedomLimits(
                    lower=DerivativeMap(position=0.0, velocity=-1.0),
                    upper=DerivativeMap(position=1.0, velocity=1.0),
                ),
            )
            world.add_connection(connection=connection)
            self.set_fill_equation(
                fill_equation=self.create_pouring_equation(
                    outflow_rate_constant=outflow_rate_constant,
                    discharge_coefficient=discharge_coefficient,
                    repose_angle=repose_angle,
                )
            )
        connection.fill_level = initial_fill

    # %% liquid transfer

    def receive_outflow_from(self, *, source: HasFillLevel) -> None:
        """
        Let ``source`` pour into this container: from now on this container fills by
        the volume ``source`` loses, and both flow only while the stream lands in this
        container's opening, so the transfer spills nothing over the rim.

        .. warning::
            Pouring on into a full container loses volume: this container stays full
            while ``source`` keeps draining.

        :param source: The container whose outflow pours into this one.
        :raises SelfPouringError: If the source is this container.
        :raises MissingFillEquationError: If the source has no fill level.
        :raises SourceAlreadyCoupledError: If the source already pours into a container.
        :raises ReceiverNotInitializedError: If this container has no fill level.
        :raises ReceiverAlreadyCoupledError: If another container already pours into
            this one.
        """
        if source is self:
            raise SelfPouringError(container=self)
        if source.fill_connection is None:
            raise MissingFillEquationError(source=source)
        if source.outgoing_stream() is not None:
            raise SourceAlreadyCoupledError(source=source)
        if self.fill_connection is None:
            raise ReceiverNotInitializedError(receiver=self)
        if self.incoming_stream() is not None:
            raise ReceiverAlreadyCoupledError(receiver=self)
        with self._world.modify_world():
            self._world.add_semantic_annotation(
                semantic_annotation=PouringStream(source=source, receiver=self)
            )

    def poured_from(self) -> HasFillLevel | None:
        """
        :return: The container that pours into this one, or ``None``.
        """
        incoming_stream = self.incoming_stream()
        if incoming_stream is None:
            return None
        return incoming_stream.source

    def outgoing_stream(self) -> PouringStream | None:
        """
        :return: The stream from this container into another, or ``None``.
        """
        for stream in self._world.get_semantic_annotations_by_type(
            semantic_annotation_type=PouringStream
        ):
            if stream.source is self:
                return stream
        return None

    def incoming_stream(self) -> PouringStream | None:
        """
        :return: The stream from the container pouring into this one, or ``None``.
        """
        for stream in self._world.get_semantic_annotations_by_type(
            semantic_annotation_type=PouringStream
        ):
            if stream.receiver is self:
                return stream
        return None

    def fill_velocity(self) -> sm.Scalar:
        """
        :return: Symbolic rate of the normalized fill level: the drain, gated by the
            outgoing stream, plus the inflow of the incoming stream.
        """
        velocity = self.fill_equation.fill_velocity(
            tilt=self.tilt, fill=self.fill_position, lip_offset=self.lip_offset
        )
        outgoing_stream = self.outgoing_stream()
        if outgoing_stream is not None:
            velocity = outgoing_stream.gate() * velocity
        incoming_stream = self.incoming_stream()
        if incoming_stream is None:
            return velocity
        return velocity + incoming_stream.inflow_velocity()

    def outflow_volume_rate(self) -> sm.Scalar:
        """
        :return: Symbolic volume rate of the drain before any gating, in cubic metres
            per second, positive while pouring.
        """
        return (
            -self.fill_equation.fill_velocity(
                tilt=self.tilt, fill=self.fill_position, lip_offset=self.lip_offset
            )
            * self.capacity
        )

    def exit_speed(self) -> sm.Scalar:
        """
        :return: Symbolic discharge-scaled Torricelli speed of the current pour, in
            metres per second.
        """
        return self.fill_equation.exit_speed(
            tilt=self.tilt, fill=self.fill_position, lip_offset=self.lip_offset
        )
