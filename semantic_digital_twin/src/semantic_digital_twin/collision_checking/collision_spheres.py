"""
The collision spheres of the links of a robot, as its SRDF file saves them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from lxml import etree
from typing_extensions import Self

from semantic_digital_twin.world_description.geometry import Sphere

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


# %% spheres of one link, as an SRDF file saves them


@dataclass(kw_only=True, frozen=True)
class CollisionSphere:
    """
    A sphere that stands in for a part of a link, as a :attr:`SphereElement.SPHERE` of
    an SRDF file saves it.
    """

    x: float
    """
    The x-coordinate of the center in the frame of the body, in meters.
    """

    y: float
    """
    The y-coordinate of the center in the frame of the body, in meters.
    """

    z: float
    """
    The z-coordinate of the center in the frame of the body, in meters.
    """

    radius: float
    """
    The radius in meters.
    """

    @classmethod
    def from_srdf_element(cls, *, element: etree._Element) -> Self:
        """
        :param element: A :attr:`SphereElement.SPHERE` of an SRDF file.
        :return: The sphere it describes.
        """
        x, y, z = map(float, element.attrib[SphereAttribute.CENTER].split())
        return cls(x=x, y=y, z=z, radius=float(element.attrib[SphereAttribute.RADIUS]))

    def to_srdf_element(self) -> etree._Element:
        """
        :return: A :attr:`SphereElement.SPHERE` of an SRDF file.
        """
        element = etree.Element(SphereElement.SPHERE)
        element.set(SphereAttribute.CENTER, f"{self.x} {self.y} {self.z}")
        element.set(SphereAttribute.RADIUS, str(self.radius))
        return element

    def to_sphere(self) -> Sphere:
        """
        :return: The sphere as a shape, whose origin has no reference frame yet.
        """
        return Sphere(
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=self.x, y=self.y, z=self.z
            ),
            radius=self.radius,
        )


# %% spheres saved with a robot


@dataclass(kw_only=True)
class RobotCollisionSpheres:
    """
    The spheres the SRDF file of a robot holds for its links.
    """

    spheres_of_links: dict[str, list[CollisionSphere]] = field(default_factory=dict)
    """
    The spheres of each link, by its name in the description of the robot.
    """

    @classmethod
    def from_srdf(cls, *, path: Path) -> Self:
        """
        :param path: An SRDF file.
        :return: The spheres saved in that file, empty if it holds none.
        """
        root = etree.parse(path).getroot()
        return cls(
            spheres_of_links={
                link.attrib[SphereAttribute.LINK]: [
                    CollisionSphere.from_srdf_element(element=sphere)
                    for sphere in link.iterfind(SphereElement.SPHERE)
                ]
                for link in root.iterfind(SphereElement.LINK_SPHERE_APPROXIMATION)
            }
        )

    def save_to_srdf(self, *, path: Path) -> None:
        """
        Replace the spheres saved in an SRDF file by these, and keep everything else.

        :param path: An existing SRDF file.
        """
        tree = etree.parse(path, etree.XMLParser(remove_blank_text=True))
        root = tree.getroot()
        for link in root.findall(SphereElement.LINK_SPHERE_APPROXIMATION):
            root.remove(link)
        for link_name, spheres in self.spheres_of_links.items():
            link = etree.SubElement(root, SphereElement.LINK_SPHERE_APPROXIMATION)
            link.set(SphereAttribute.LINK, link_name)
            link.extend(sphere.to_srdf_element() for sphere in spheres)
        tree.write(
            path,
            pretty_print=True,
            xml_declaration=True,
            encoding=tree.docinfo.encoding,
        )
