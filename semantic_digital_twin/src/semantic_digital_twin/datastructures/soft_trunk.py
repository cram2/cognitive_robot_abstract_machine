"""
Soft trunks and arms, made of sections that bend continuously.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing_extensions import TYPE_CHECKING

from semantic_digital_twin.datastructures.prefixed_name import PrefixedName
from semantic_digital_twin.world_description.world_entity import (
    Body,
    SemanticAnnotation,
)

from semantic_digital_twin.robots.robot_parts import (
    Arm,
    EndEffector,
)

from semantic_digital_twin.world_description.degree_of_freedom import (
    DegreeOfFreedom,
    DegreeOfFreedomLimits,
)
from semantic_digital_twin.world_description.soft_connections import (
    PiecewiseConstantCurvatureConnection,
    CosseratRodConnection,
)
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.geometry import Cylinder
from krrood_image.color import Color
from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
    Vector3Dimensional,
)

if TYPE_CHECKING:
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.world_entity import (
        KinematicStructureEntity,
    )


@dataclass(kw_only=True)
class SoftTrunkSection:
    """
    Encapsulates the physical and visual properties of a single soft section.
    """

    length: float
    """
    The rest length of the section in meters.
    """

    radius: float
    """
    The radius of the cylinder representing the section's volume.
    """

    resolution: int
    """
    The number of discrete rigid segments used to approximate the continuous curve.
    """


@dataclass(kw_only=True)
class PiecewiseConstantCurvatureSection:
    """
    The degrees of freedom one section of a piecewise constant curvature trunk bends
    with.

    Every segment of the section shares them, so the whole section bends as one arc.
    """

    curvature: DegreeOfFreedom
    """
    Curvature of that arc, as the reciprocal of its radius.
    """

    bending_plane: DegreeOfFreedom
    """
    Angle of the plane the section bends in.
    """


@dataclass(kw_only=True)
class CosseratRodSection:
    """
    The strain degrees of freedom one section of a Cosserat rod trunk deforms with.

    Every segment of the section shares them, so the whole section deforms at the same
    rate.
    """

    bending_x: DegreeOfFreedom
    """
    Bending rate around the local x axis.
    """

    bending_y: DegreeOfFreedom
    """
    Bending rate around the local y axis.
    """

    torsion: DegreeOfFreedom
    """
    Twisting rate around the local z axis.
    """

    extension: DegreeOfFreedom
    """
    Stretching rate along the local z axis.
    """


@dataclass(eq=False, kw_only=True)
class SoftEndEffector(EndEffector):
    """
    Concrete implementation of EndEffector for soft robots.
    """

    @property
    def approach_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.X(reference_frame=self.tool_frame)

    @property
    def closing_axis(self) -> Vector3Dimensional:
        return Vector3Dimensional.Y(reference_frame=self.tool_frame)

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> None:
        pass

    def setup_hardware_interfaces(self):
        pass

    def setup_joint_states(self) -> list:
        return []


@dataclass(eq=False, kw_only=True)
class SoftArm(Arm):
    """
    Concrete implementation of Arm for soft robots.
    """

    @classmethod
    def setup_default_configuration_in_world_below_robot_root(
        cls, *, robot_root: KinematicStructureEntity
    ) -> None:
        pass

    def setup_hardware_interfaces(self):
        pass

    def setup_joint_states(self) -> list:
        return []


@dataclass(eq=False, kw_only=True)
class SoftTrunk(SemanticAnnotation):
    """
    A mathematical and semantic representation of a soft continuum manipulator.

    This class enables the construction of soft robotic structures that do not have
    discrete rigid joints. Instead, it uses mathematical continuum models to
    simulate bending and twisting behavior. Two models are supported:

    Piecewise Constant Curvature (PCC): A geometric model assuming sections bend
    into perfect circular arcs.

    Cosserat Rod Theory: A differential model that supports internal twisting
    (torsion) and stretching (extension).
    """

    name: PrefixedName
    """
    The unique prefixed name assigned to this soft trunk instance.
    """

    root: Body
    """
    The base body representing the physical root of the trunk.
    """

    _world: World
    """
    Reference to the parent world containing this robot.
    """

    piecewise_constant_curvature_sections: list[PiecewiseConstantCurvatureSection] = (
        field(default_factory=list)
    )
    """
    The sections of a piecewise constant curvature trunk, ordered from base to tip.
    """

    cosserat_sections: list[CosseratRodSection] = field(default_factory=list)
    """
    The sections of a Cosserat rod trunk, ordered from base to tip.
    """

    arms: list[Arm] = field(default_factory=list)
    """
    List of semantic Arm structures associated with this trunk.
    """

    def __post_init__(self):
        super().__post_init__()

    @classmethod
    def build_piecewise_constant_curvature(
        cls,
        *,
        world: World,
        sections: list[SoftTrunkSection],
    ) -> SoftTrunk:
        """
        Builds a soft robot using the Piecewise Constant Curvature (PCC) model.

        PCC is a geometric approximation that assumes soft segments deform into perfect circular arcs.

        Ref: Robert J Webster III and Bryan A Jones,
            “Design and kinematic modeling of constant curvature continuum robots: A review,”
            The International Journal of Robotics Research, vol. 29, no. 13, pp. 1661-1683,
            2010.

        :param world: The world from which to create the robot view.

        :param sections: A list of section configurations defining the robot's morphology.

        :return: A SoftTrunk robot view.
        """
        prefix = "piecewise_constant_curvature"
        with world.modify_world():
            root_body = Body(name=PrefixedName(name="base", prefix=prefix))
            world.add_body(body=root_body)

            trunk = cls(
                name=PrefixedName(name="robot", prefix=prefix),
                root=root_body,
                _world=world,
            )

            prev_body = root_body
            limits = DegreeOfFreedomLimits.from_position_range_and_speed(
                lower_position=-10.0, upper_position=10.0, maximum_speed=10.0
            )

            for section_index, section in enumerate(sections):
                curvature = DegreeOfFreedom(
                    name=PrefixedName(name=f"kappa_{section_index}", prefix=prefix),
                    limits=limits,
                )
                bending_plane = DegreeOfFreedom(
                    name=PrefixedName(name=f"phi_{section_index}", prefix=prefix),
                    limits=limits,
                )
                world.add_degree_of_freedom(dof=curvature)
                world.add_degree_of_freedom(dof=bending_plane)

                # Store references to preserve order
                trunk.piecewise_constant_curvature_sections.append(
                    PiecewiseConstantCurvatureSection(
                        curvature=curvature, bending_plane=bending_plane
                    )
                )

                segment_length = section.length / section.resolution
                for segment_index in range(section.resolution):
                    color_val = (section_index + 1) / len(sections)
                    visual_shape = Cylinder(
                        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                            z=-segment_length / 2
                        ),
                        width=section.radius * 2,
                        height=segment_length,
                        color=Color.from_red_green_blue(
                            red=0.0, green=color_val, blue=1.0 - color_val, opacity=1.0
                        ),
                    )

                    curr_body = Body(
                        name=PrefixedName(
                            name=f"sec{section_index}_seg{segment_index}", prefix=prefix
                        ),
                        visual=ShapeCollection(shapes=[visual_shape]),
                        collision=ShapeCollection(shapes=[visual_shape]),
                    )
                    world.add_body(body=curr_body)

                    connection = PiecewiseConstantCurvatureConnection(
                        parent=prev_body,
                        child=curr_body,
                        kappa_dof_id=curvature.id,
                        phi_dof_id=bending_plane.id,
                        segment_length=segment_length,
                    )
                    world.add_connection(connection=connection)
                    prev_body = curr_body

            effector = SoftEndEffector(
                name=PrefixedName(name="effector", prefix=prefix),
                root=prev_body,
                tool_frame=prev_body,
                _world=world,
            )
            arm = SoftArm(
                name=PrefixedName(name="arm", prefix=prefix),
                root=root_body,
                tip=prev_body,
                _world=world,
                end_effector=effector,
            )
            trunk.arms.append(arm)
            world.add_semantic_annotation_recursively(semantic_annotation=trunk)

        return trunk

    @classmethod
    def build_cosserat(
        cls,
        *,
        world: World,
        sections: list[SoftTrunkSection],
    ) -> SoftTrunk:
        """
        Builds a soft robot using the differential Cosserat Rod Theory.

        This is a differential model that solves the robot's shape by integrating local
        strain rates. Unlike PCC, it can represent axial torsion (twisting) and
        longitudinal extension (stretching).

        Ref: Kelan Luo, “Modeling of continuum robots: A review,”
            Journal of Physics: Conference Series, vol. 2634, pp.012029,
            Nov. 2023.

        :param world: The world from which to create the robot view.

        :param sections: A list of section configurations defining the morphology.

        :return: A SoftTrunk robot view
        """
        prefix = "cosserat"
        with world.modify_world():
            root_body = Body(name=PrefixedName(name="base", prefix=prefix))
            world.add_body(body=root_body)

            trunk = cls(
                name=PrefixedName(name="robot", prefix=prefix),
                root=root_body,
                _world=world,
            )

            prev_body = root_body
            strain_limits = DegreeOfFreedomLimits.from_position_range_and_speed(
                lower_position=-10.0, upper_position=10.0, maximum_speed=10.0
            )
            extension_limits = DegreeOfFreedomLimits.from_position_range_and_speed(
                lower_position=0.1, upper_position=3.0, maximum_speed=10.0
            )

            for section_index, section in enumerate(sections):
                bending_x = DegreeOfFreedom(
                    name=PrefixedName(name=f"bending_x_{section_index}", prefix=prefix),
                    limits=strain_limits,
                )
                bending_y = DegreeOfFreedom(
                    name=PrefixedName(name=f"bending_y_{section_index}", prefix=prefix),
                    limits=strain_limits,
                )
                torsion = DegreeOfFreedom(
                    name=PrefixedName(name=f"torsion_{section_index}", prefix=prefix),
                    limits=strain_limits,
                )
                extension = DegreeOfFreedom(
                    name=PrefixedName(name=f"extension_{section_index}", prefix=prefix),
                    limits=extension_limits,
                )

                for dof in [bending_x, bending_y, torsion, extension]:
                    world.add_degree_of_freedom(dof=dof)

                world.state[extension.id].position = 1.0

                # Store references to preserve order
                trunk.cosserat_sections.append(
                    CosseratRodSection(
                        bending_x=bending_x,
                        bending_y=bending_y,
                        torsion=torsion,
                        extension=extension,
                    )
                )

                segment_length = section.length / section.resolution
                for segment_index in range(section.resolution):
                    color_val = (section_index + 1) / len(sections)
                    visual_shape = Cylinder(
                        origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                            z=-segment_length / 2
                        ),
                        width=section.radius * 2,
                        height=segment_length,
                        color=Color.from_red_green_blue(
                            red=color_val, green=0.2, blue=1.0 - color_val, opacity=1.0
                        ),
                    )

                    curr_body = Body(
                        name=PrefixedName(
                            name=f"sec{section_index}_seg{segment_index}", prefix=prefix
                        ),
                        visual=ShapeCollection(shapes=[visual_shape]),
                        collision=ShapeCollection(shapes=[visual_shape]),
                    )
                    world.add_body(body=curr_body)

                    connection = CosseratRodConnection(
                        parent=prev_body,
                        child=curr_body,
                        bending_x_dof_id=bending_x.id,
                        bending_y_dof_id=bending_y.id,
                        torsion_dof_id=torsion.id,
                        extension_dof_id=extension.id,
                        segment_length=segment_length,
                    )
                    world.add_connection(connection=connection)
                    prev_body = curr_body

            effector = SoftEndEffector(
                name=PrefixedName(name="effector", prefix=prefix),
                root=prev_body,
                tool_frame=prev_body,
                _world=world,
            )
            arm = SoftArm(
                name=PrefixedName(name="arm", prefix=prefix),
                root=root_body,
                tip=prev_body,
                _world=world,
                end_effector=effector,
            )
            trunk.arms.append(arm)
            world.add_semantic_annotation_recursively(semantic_annotation=trunk)

        return trunk
