"""
The collision spheres of the links of a robot, as its SRDF file saves them.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from lxml import etree
from typing_extensions import Iterable

from semantic_digital_twin.exceptions import WorldEntityNotFoundError
from semantic_digital_twin.world_description.geometry import Sphere
from semantic_digital_twin.world_description.shape_collection import ShapeCollection
from semantic_digital_twin.world_description.world_entity import Body

# %% names the SRDF format uses for spheres


class SphereElement(StrEnum):
    """
    The elements of an SRDF file that describe spheres.
    """

    LINK_SPHERE_APPROXIMATION = "link_sphere_approximation"
    """
    The spheres of one link, as its children.
    """

    SPHERE = "sphere"
    """
    One sphere.
    """


class SphereAttribute(StrEnum):
    """
    The attributes of a :class:`SphereElement`.
    """

    LINK = "link"
    """
    The name of the link the spheres belong to.
    """

    CENTER = "center"
    """
    The x, y and z-coordinate of the center, separated by spaces.
    """

    RADIUS = "radius"
    """
    The radius of the sphere.
    """


# %% spheres saved in an SRDF file


@dataclass(kw_only=True)
class SRDFCollisionSpheres:
    """
    The collision spheres an SRDF file holds for the links of a robot, read onto and
    written from the bodies of those links.
    """

    srdf_file: Path
    """
    The SRDF file that holds the spheres.
    """

    def load_collision_spheres(self, *, bodies: Iterable[Body]) -> None:
        """
        Replace the collision spheres of the bodies by those the file saves for them, in
        the frame of each body. A body the file saves none for has none afterwards.

        :param bodies: The bodies of the robot, matched to the links by name.
        :raises WorldEntityNotFoundError: If the file saves spheres for a link that none
            of them is named like.
        """
        bodies_by_name = {body.name.name: body for body in bodies}
        saved_spheres: dict[str, ShapeCollection] = {}
        for link in (
            etree.parse(self.srdf_file)
            .getroot()
            .iterfind(SphereElement.LINK_SPHERE_APPROXIMATION)
        ):
            link_name = link.attrib[SphereAttribute.LINK]
            if link_name not in bodies_by_name:
                raise WorldEntityNotFoundError(name_or_hash=link_name)
            saved_spheres[link_name] = ShapeCollection(
                shapes=[
                    self._sphere_from_element(element=sphere)
                    for sphere in link.iterfind(SphereElement.SPHERE)
                ]
            )
        for link_name, body in bodies_by_name.items():
            spheres = saved_spheres.get(link_name, ShapeCollection())
            if spheres or body.collision_spheres:
                body.update_collision_spheres(collision_spheres=spheres)

    @staticmethod
    def _sphere_from_element(*, element: etree._Element) -> Sphere:
        """
        :param element: A :attr:`SphereElement.SPHERE` of an SRDF file.
        :return: The sphere it describes, whose origin has no reference frame yet.
        """
        x, y, z = map(float, element.attrib[SphereAttribute.CENTER].split())
        return Sphere(
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=x, y=y, z=z
            ),
            radius=float(element.attrib[SphereAttribute.RADIUS]),
        )

    def save_collision_spheres(self, *, bodies: Iterable[Body]) -> None:
        """
        Replace the spheres saved in the file by the collision spheres of these bodies,
        and keep everything else. The file has to exist.
        """
        tree = etree.parse(self.srdf_file, etree.XMLParser(remove_blank_text=True))
        root = tree.getroot()
        for link in root.findall(SphereElement.LINK_SPHERE_APPROXIMATION):
            root.remove(link)
        for body in bodies:
            if not body.collision_spheres:
                continue
            link = etree.SubElement(root, SphereElement.LINK_SPHERE_APPROXIMATION)
            link.set(SphereAttribute.LINK, body.name.name)
            link.extend(
                self._element_from_sphere(sphere=sphere)
                for sphere in body.collision_spheres
            )
        tree.write(
            self.srdf_file,
            pretty_print=True,
            xml_declaration=True,
            encoding=tree.docinfo.encoding,
        )

    @staticmethod
    def _element_from_sphere(*, sphere: Sphere) -> etree._Element:
        """
        :param sphere: A sphere in the frame of its body.
        :return: A :attr:`SphereElement.SPHERE` of an SRDF file.
        """
        x, y, z = sphere.origin.to_np()[:3, 3]
        element = etree.Element(SphereElement.SPHERE)
        element.set(SphereAttribute.CENTER, f"{x} {y} {z}")
        element.set(SphereAttribute.RADIUS, str(sphere.radius))
        return element
