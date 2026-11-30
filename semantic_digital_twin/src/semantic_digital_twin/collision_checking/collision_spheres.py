"""
Spheres that stand in for the collision shapes of bodies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from lxml import etree
from typing_extensions import TYPE_CHECKING, Self

if TYPE_CHECKING:
    from semantic_digital_twin.collision_checking.collision_matrix import (
        CollisionCheck,
    )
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


# %% spheres of one body


@dataclass(kw_only=True, frozen=True)
class CollisionSphere:
    """
    A sphere that stands in for a part of a body.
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


# %% spheres in place of the bodies of a group


@dataclass(kw_only=True)
class SphereSubstitution:
    """
    Spheres that stand in for bodies of a group when these are checked against bodies
    outside of that group.
    """

    group: set[Body] = field(default_factory=set)
    """
    The bodies that are checked against one another by their exact shapes.
    """

    spheres_of_bodies: dict[Body, list[CollisionSphere]] = field(default_factory=dict)
    """
    The spheres standing in for each body; a body that is missing keeps its exact shape.
    """

    def find_spheres(
        self, *, body: Body, collision_check: CollisionCheck
    ) -> list[CollisionSphere]:
        """
        :param body: One of the two bodies of `collision_check`.
        :param collision_check: The check `body` is part of.
        :return: The spheres standing in for `body` in this check, empty if it keeps its
            exact shape.
        """
        if self.group.issuperset(collision_check.bodies()) or body not in self.group:
            return []
        return self.spheres_of_bodies.get(body, [])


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
