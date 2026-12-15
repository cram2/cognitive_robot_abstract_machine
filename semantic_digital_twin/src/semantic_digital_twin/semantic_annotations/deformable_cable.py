"""
Cables that bend, twist and stretch, described by their centreline and the material they
are made of; the nodes of the centreline are bodies of the world.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property

import numpy
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Point3Dimensional,
)
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation
from typing_extensions import TYPE_CHECKING, Self

from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.semantic_annotations.exceptions import (
    ArcLengthOutsideCableError,
    TooFewCableSegmentsError,
)
from semantic_digital_twin.world_description.connections import Connection6DoF
from krrood_image.color import Color, NamedColor
from semantic_digital_twin.world_description.geometry import Cylinder, Sphere
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import (
    Body,
    GravityCompensation,
    SemanticAnnotation,
)

if TYPE_CHECKING:
    from semantic_digital_twin.world import World

# %% polyline geometry


@dataclass(kw_only=True)
class Polyline:
    """
    A chain of straight segments through a sequence of corners.
    """

    corners: NDArray[numpy.float64]
    """
    The corners, of shape ``(number of corners, 3)``.
    """

    @cached_property
    def arc_lengths(self) -> NDArray[numpy.float64]:
        """
        The distance of each corner from the first one along the polyline.
        """
        segment_lengths = numpy.linalg.norm(numpy.diff(self.corners, axis=0), axis=1)
        return numpy.concatenate([[0.0], numpy.cumsum(segment_lengths)])

    @property
    def length(self) -> float:
        """
        The length of the polyline.
        """
        return float(self.arc_lengths[-1])

    def point_at(self, *, arc_length: float) -> NDArray[numpy.float64]:
        """
        :param arc_length: The distance along the polyline from its first corner.
        :return: The point at that distance.
        """
        return numpy.array(
            [
                numpy.interp(arc_length, self.arc_lengths, self.corners[:, axis])
                for axis in range(3)
            ]
        )

    def resampled(self, *, number_of_segments: int) -> Polyline:
        """
        :param number_of_segments: How many segments the result has.
        :return: A polyline along this one whose corners are spaced evenly.
        """
        return Polyline(
            corners=numpy.array(
                [
                    self.point_at(arc_length=arc_length)
                    for arc_length in numpy.linspace(
                        0.0, self.length, number_of_segments + 1
                    )
                ]
            )
        )


# %% material


@dataclass(kw_only=True)
class RodMaterial:
    """
    The isotropic, linear elastic material a cable is made of.

    Its moduli set the stiffness of a cable only where none is given, see
    :meth:`RodStiffness.from_solid_rod`.
    """

    young_modulus: float = 5.0e6
    """
    Young's modulus, in pascal.
    """

    poisson_ratio: float = 0.45
    """
    Poisson's ratio, dimensionless.
    """

    density: float = 1200.0
    """
    Mass density, in kilograms per cubic metre.
    """

    stiffness_damping: float = 1.0e-3
    """
    Rayleigh damping coefficient proportional to the stiffness, in seconds.
    """

    friction_coefficient: float = 0.9
    """
    Coulomb friction coefficient of the cable's surface.
    """

    friction_falloff_velocity: float = 1.0e-3
    """
    Sliding speed, in metres per second, at which friction reaches its full Coulomb
    value; below it, friction grows in proportion to the speed, so a held cable creeps
    slowly instead of sticking.
    """

    @property
    def shear_modulus(self) -> float:
        """
        The shear modulus, in pascal.
        """
        return self.young_modulus / (2.0 * (1.0 + self.poisson_ratio))


# %% cross section and stiffness


@dataclass(kw_only=True)
class CircularCrossSection:
    """
    The circular cross section of a cable.
    """

    radius: float
    """
    Radius, in metres.
    """

    @property
    def area(self) -> float:
        """
        Area, in square metres.
        """
        return math.pi * self.radius**2

    @property
    def second_moment_of_area(self) -> float:
        """
        Second moment of area about a diameter, in metres to the fourth.
        """
        return math.pi * self.radius**4 / 4.0

    @property
    def polar_moment_of_area(self) -> float:
        """
        Polar moment of area about the centre, in metres to the fourth; twice the second
        moment of area of a circle.
        """
        return 2.0 * self.second_moment_of_area


@dataclass(kw_only=True)
class RodStiffness:
    """
    How strongly a cable resists stretching, bending and twisting.

    A stranded cable bends far more easily than a solid rod of its jacket material, so
    each stiffness is stated on its own.
    """

    axial: float
    """
    Resistance to stretching, in newtons.
    """

    bending: float
    """
    Resistance to bending, in newton square metres; the lower, the more flexible the
    cable.
    """

    torsional: float
    """
    Resistance to twisting, in newton square metres.
    """

    @classmethod
    def from_solid_rod(
        cls, *, material: RodMaterial, cross_section: CircularCrossSection
    ) -> Self:
        """
        :param material: The material of the rod.
        :param cross_section: The cross section of the rod.
        :return: The stiffness of a solid rod of that material and cross section.
        """
        return cls(
            axial=material.young_modulus * cross_section.area,
            bending=material.young_modulus * cross_section.second_moment_of_area,
            torsional=material.shear_modulus * cross_section.polar_moment_of_area,
        )


# %% cable


@dataclass(eq=False, kw_only=True)
class DeformableCable(SemanticAnnotation):
    """
    A cable with a circular cross section that bends, twists and stretches, described by
    its centreline.

    Each node of the centreline is a body of the world, so a deformable body simulation
    that moves the nodes changes the world's state like any other motion.
    """

    radius: float
    """
    Radius of the cross section, in metres.
    """

    material: RodMaterial = field(default_factory=RodMaterial)
    """
    What the cable is made of.
    """

    stiffness: RodStiffness
    """
    How strongly the cable resists stretching, bending and twisting.
    """

    node_bodies: list[Body] = field(default_factory=list)
    """
    One body per node, from one end of the cable to the other, each on a
    :class:`~semantic_digital_twin.world_description.connections.Connection6DoF` from
    the world root.

    A body's origin is its node and its z axis points along the segment after the node,
    or the one before it at the last node.
    """

    @classmethod
    def along_polyline(
        cls,
        *,
        world: World,
        name: PrefixedName,
        polyline: list[Point3Dimensional],
        number_of_segments: int,
        radius: float,
        material: RodMaterial | None = None,
        stiffness: RodStiffness | None = None,
        color: Color | None = None,
    ) -> Self:
        """
        Add a cable to a world, laid along a polyline with nodes spaced evenly along it.

        Every node body shows a sphere of the cable's radius and, but for the last, a
        cylinder as long as the segment after it; the bodies have no collision shapes,
        and a rigid body simulation carries their weight, as they move only with the
        cable.

        :param world: The world to add the cable to.
        :param name: The name of the cable.
        :param polyline: The corners the cable runs through, from one end to the other,
            in the frame of the world root.
        :param number_of_segments: How many straight segments the centreline has.
        :param radius: Radius of the cross section, in metres.
        :param material: What the cable is made of; the default material if ``None``.
        :param stiffness: How strongly the cable resists stretching, bending and
            twisting; that of a solid rod of ``material`` if ``None``.
        :param color: The colour the cable is drawn in; white if ``None``.
        :return: The cable.
        :raises TooFewCableSegmentsError: If ``number_of_segments`` is below one.
        """
        if number_of_segments < 1:
            raise TooFewCableSegmentsError(number_of_segments=number_of_segments)
        corners = (
            Polyline(corners=numpy.array([point.to_np()[:3] for point in polyline]))
            .resampled(number_of_segments=number_of_segments)
            .corners
        )
        shape_color = color if color is not None else NamedColor.WHITE.color
        segment_lengths = numpy.linalg.norm(numpy.diff(corners, axis=0), axis=1)
        rod_material = material if material is not None else RodMaterial()
        cable = cls(
            name=name,
            radius=radius,
            material=rod_material,
            stiffness=(
                stiffness
                if stiffness is not None
                else RodStiffness.from_solid_rod(
                    material=rod_material,
                    cross_section=CircularCrossSection(radius=radius),
                )
            ),
        )
        root = world.root
        with world.modify_world():
            for index in range(len(corners)):
                shapes = [Sphere(radius=radius, color=shape_color)]
                if index < number_of_segments:
                    shapes.append(
                        Cylinder(
                            width=2.0 * radius,
                            height=segment_lengths[index],
                            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                                z=segment_lengths[index] / 2.0
                            ),
                            color=shape_color,
                        )
                    )
                body = Body(
                    name=PrefixedName(
                        name=f"{name.name}_node_{index}", prefix=name.prefix
                    ),
                    visual=ShapeCollection(shapes=shapes),
                )
                body.add_simulator_property(simulator_property=GravityCompensation())
                world.add_body(body=body)
                world.add_connection(
                    connection=Connection6DoF.create_with_dofs(
                        world=world, parent=root, child=body
                    )
                )
                cable.node_bodies.append(body)
            world.add_semantic_annotation(semantic_annotation=cable)
            cable.move_nodes_to(positions=corners)
        return cable

    def move_nodes_to(self, *, positions: NDArray[numpy.float64]) -> None:
        """
        Move the node bodies to new positions, turning each to point along its segment,
        and announce the new state of the world once.

        :param positions: Where the nodes are, in the frame of the world root, of shape
            ``(number of nodes, 3)``.
        """
        tangents = numpy.diff(positions, axis=0)
        tangents = numpy.vstack([tangents, tangents[-1:]])
        tangents /= numpy.linalg.norm(tangents, axis=1, keepdims=True)
        # The rotation turning the z axis onto each tangent, about their common normal.
        axes = numpy.cross([0.0, 0.0, 1.0], tangents)
        sines = numpy.linalg.norm(axes, axis=1)
        angles = numpy.arctan2(sines, tangents[:, 2])
        rotation_vectors = numpy.where(
            (sines > 1.0e-12)[:, None],
            axes / numpy.maximum(sines, 1.0e-12)[:, None] * angles[:, None],
            numpy.outer(tangents[:, 2] < 0.0, [math.pi, 0.0, 0.0]),
        )
        quaternions = Rotation.from_rotvec(rotation_vectors).as_quat()
        world = self._world
        with world._world_lock:
            for body, position, quaternion in zip(
                self.node_bodies, positions, quaternions
            ):
                for degree_of_freedom, value in zip(
                    body.parent_connection.passive_dofs, [*position, *quaternion]
                ):
                    world.state[degree_of_freedom.id].position = value
            world.notify_state_change()

    @property
    def centreline(self) -> Polyline:
        """
        The polyline through the nodes, in the frame of the world root.
        """
        return Polyline(
            corners=numpy.array(
                [
                    self._world.compute_forward_kinematics_np(
                        root=self._world.root, tip=body
                    )[:3, 3]
                    for body in self.node_bodies
                ]
            )
        )

    @property
    def length(self) -> float:
        """
        The length of the centreline, in metres.
        """
        return self.centreline.length

    @property
    def cross_section(self) -> CircularCrossSection:
        """
        The cross section of the cable.
        """
        return CircularCrossSection(radius=self.radius)

    @property
    def linear_density(self) -> float:
        """
        Mass per length, in kilograms per metre.
        """
        return self.material.density * self.cross_section.area

    @property
    def rotational_inertia_per_length(self) -> float:
        """
        Moment of inertia about the centreline per length, in kilogram metres.
        """
        return self.material.density * self.cross_section.polar_moment_of_area

    def point_at_arc_length(self, *, arc_length: float) -> Point3Dimensional:
        """
        The point on the centreline a given distance from its first node.

        :param arc_length: The distance along the centreline, in metres.
        :return: The point, in the frame of the world root.
        :raises ArcLengthOutsideCableError: If the distance is negative or longer than
            the cable.
        """
        centreline = self.centreline
        if not 0.0 <= arc_length <= centreline.length:
            raise ArcLengthOutsideCableError(
                arc_length=arc_length, cable_length=centreline.length
            )
        return Point3Dimensional.from_iterable(
            data=centreline.point_at(arc_length=arc_length),
            reference_frame=self._world.root,
        )
