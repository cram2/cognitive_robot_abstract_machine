"""
The collision configuration of a robot, as its SRDF file saves it.
"""

from __future__ import annotations

# %% Imports

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood_spatial_math.spatial_types import (
    HomogeneousTransformationMatrix3Dimensional,
)
from lxml import etree
from typing_extensions import TYPE_CHECKING, Iterable

from semantic_digital_twin.adapters.exceptions import (
    DisabledPairsWithoutMatchingReasons,
)
from semantic_digital_twin.collision_checking.collision_matrix import CollisionCheck
from semantic_digital_twin.collision_checking.collision_rules import (
    SelfCollisionMatrixRule,
)
from semantic_digital_twin.collision_checking.srdf_disabled_pairs import (
    DisableCollisionReason,
)
from semantic_digital_twin.exceptions import WorldEntityNotFoundError
from semantic_digital_twin.world_description.geometry import Sphere
from semantic_digital_twin.world_description.shape_collection import ShapeCollection

if TYPE_CHECKING:
    from semantic_digital_twin.world import World
    from semantic_digital_twin.world_description.world_entity import Body

# %% names the SRDF format uses


class SRDFElement(StrEnum):
    """
    The elements of an SRDF file that configure collisions.
    """

    ROBOT = "robot"
    """
    The robot the file describes, which holds all other elements.
    """

    DISABLE_ALL_COLLISIONS = "disable_all_collisions"
    """
    A link that is not checked against anything.
    """

    DISABLE_SELF_COLLISION = "disable_self_collision"
    """
    A pair of links that are not checked against each other.
    """

    DISABLE_COLLISIONS = "disable_collisions"
    """
    MoveIt's name for :attr:`DISABLE_SELF_COLLISION`.
    """

    LINK_SPHERE_APPROXIMATION = "link_sphere_approximation"
    """
    The spheres of one link, as its children.
    """

    SPHERE = "sphere"
    """
    One sphere.
    """


class SRDFAttribute(StrEnum):
    """
    The attributes of a :class:`SRDFElement`.
    """

    NAME = "name"
    """
    The name of the robot.
    """

    LINK = "link"
    """
    The name of the one link an element is about.
    """

    FIRST_LINK = "link1"
    """
    The name of the first link of a pair.
    """

    SECOND_LINK = "link2"
    """
    The name of the second link of a pair.
    """

    REASON = "reason"
    """
    Why a pair of links is not checked, as a :class:`DisableCollisionReason`.
    """

    CENTER = "center"
    """
    The x, y and z-coordinate of the center of a sphere, separated by spaces.
    """

    RADIUS = "radius"
    """
    The radius of a sphere.
    """


# %% the file


@dataclass(kw_only=True)
class CollisionSRDF:
    """
    An SRDF file holding the self-collision matrix of a robot and the collision spheres
    of its links. Saving one of them keeps the other.
    """

    srdf_file: Path
    """
    The path of the file.
    """

    # %% self-collision matrix

    def load_self_collision_matrix(self, *, world: World) -> SelfCollisionMatrixRule:
        """
        Read the self-collision matrix saved in the file.

        :param world: The world whose bodies are matched to the links by name.
        :return: The rule that allows the collisions the file disables. Pairs with a
            body without collision geometry are left out.
        """
        root = etree.parse(self.srdf_file).getroot()
        return SelfCollisionMatrixRule(
            allowed_collision_bodies={
                world.get_body_by_name(name=element.attrib[SRDFAttribute.LINK])
                for element in root.iterfind(SRDFElement.DISABLE_ALL_COLLISIONS)
            },
            allowed_collision_pairs=set(self.load_disabled_pair_reasons(world=world)),
        )

    def load_disabled_pair_reasons(
        self, *, world: World
    ) -> dict[CollisionCheck, DisableCollisionReason]:
        """
        Read why the file disables each pair of links.

        :param world: The world whose bodies are matched to the links by name.
        :return: The reason of each pair the file disables. A missing reason, or one that
            is not known, is :attr:`DisableCollisionReason.Unknown`. Pairs with a body
            without collision geometry are left out.
        """
        reasons = {}
        for element in (
            etree.parse(self.srdf_file)
            .getroot()
            .iterchildren(
                SRDFElement.DISABLE_SELF_COLLISION, SRDFElement.DISABLE_COLLISIONS
            )
        ):
            body_a = world.get_body_by_name(
                name=element.attrib[SRDFAttribute.FIRST_LINK]
            )
            body_b = world.get_body_by_name(
                name=element.attrib[SRDFAttribute.SECOND_LINK]
            )
            if body_a == body_b or not (body_a.has_collision() and body_b.has_collision()):
                continue
            collision_check = CollisionCheck.create_for_bodies_with_collision(
                body_a=body_a, body_b=body_b
            )
            reasons[collision_check] = DisableCollisionReason(
                element.get(SRDFAttribute.REASON)
            )
        return reasons

    def save_self_collision_matrix(
        self,
        *,
        rule: SelfCollisionMatrixRule,
        reasons: dict[CollisionCheck, DisableCollisionReason],
        robot_name: str,
    ) -> None:
        """
        Replace the self-collision matrix saved in the file, and keep everything else.
        The file is created if it does not exist, and may be empty.

        :param rule: The rule holding the matrix.
        :param reasons: The reason of each pair the rule allows.
        :param robot_name: The name the file gives the robot.
        :raises DisabledPairsWithoutMatchingReasons: If the reasons are not for exactly
            the pairs the rule allows; the file is then left as it was.
        """
        if reasons.keys() != rule.allowed_collision_pairs:
            raise DisabledPairsWithoutMatchingReasons(
                pairs_without_reason=list(rule.allowed_collision_pairs - reasons.keys()),
                reasons_of_enabled_pairs=list(
                    reasons.keys() - rule.allowed_collision_pairs
                ),
            )
        tree = (
            self._parse_for_saving()
            if self.srdf_file.exists() and self.srdf_file.stat().st_size > 0
            else etree.ElementTree(etree.Element(SRDFElement.ROBOT))
        )
        root = tree.getroot()
        root.set(SRDFAttribute.NAME, robot_name)
        self._remove_elements(
            root=root,
            elements=[
                SRDFElement.DISABLE_ALL_COLLISIONS,
                SRDFElement.DISABLE_SELF_COLLISION,
                SRDFElement.DISABLE_COLLISIONS,
            ],
        )
        root[:0] = self._elements_from_self_collision_matrix(
            disabled_links=rule.allowed_collision_bodies, reasons=reasons
        )
        self._write(tree=tree)

    @staticmethod
    def _elements_from_self_collision_matrix(
        *,
        disabled_links: Iterable[Body],
        reasons: dict[CollisionCheck, DisableCollisionReason],
    ) -> list[etree._Element]:
        """
        :param disabled_links: The links that are not checked against anything.
        :param reasons: The reason of each disabled pair of links.
        :return: The elements describing the matrix, the links first and then the pairs,
            both sorted by name, as are the links of each pair.
        """
        links = [
            etree.Element(
                SRDFElement.DISABLE_ALL_COLLISIONS, {SRDFAttribute.LINK: link_name}
            )
            for link_name in sorted(body.name.name for body in disabled_links)
        ]
        link_names_and_reasons = sorted(
            (sorted(body.name.name for body in collision_check.bodies()), reason)
            for collision_check, reason in reasons.items()
        )
        pairs = [
            etree.Element(
                SRDFElement.DISABLE_SELF_COLLISION,
                {
                    SRDFAttribute.FIRST_LINK: first_link,
                    SRDFAttribute.SECOND_LINK: second_link,
                    SRDFAttribute.REASON: reason,
                },
            )
            for (first_link, second_link), reason in link_names_and_reasons
        ]
        return links + pairs

    # %% collision spheres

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
            .iterfind(SRDFElement.LINK_SPHERE_APPROXIMATION)
        ):
            link_name = link.attrib[SRDFAttribute.LINK]
            if link_name not in bodies_by_name:
                raise WorldEntityNotFoundError(name_or_hash=link_name)
            saved_spheres[link_name] = ShapeCollection(
                shapes=[
                    self._sphere_from_element(element=sphere)
                    for sphere in link.iterfind(SRDFElement.SPHERE)
                ]
            )
        for link_name, body in bodies_by_name.items():
            spheres = saved_spheres.get(link_name, ShapeCollection())
            if spheres or body.collision_spheres:
                body.update_collision_spheres(collision_spheres=spheres)

    @staticmethod
    def _sphere_from_element(*, element: etree._Element) -> Sphere:
        """
        :param element: A :attr:`SRDFElement.SPHERE` of an SRDF file.
        :return: The sphere it describes, whose origin has no reference frame yet.
        """
        x, y, z = map(float, element.attrib[SRDFAttribute.CENTER].split())
        return Sphere(
            origin=HomogeneousTransformationMatrix3Dimensional.from_xyz_rpy(
                x=x, y=y, z=z
            ),
            radius=float(element.attrib[SRDFAttribute.RADIUS]),
        )

    def save_collision_spheres(self, *, bodies: Iterable[Body]) -> None:
        """
        Replace the spheres saved in the file by the collision spheres of these bodies,
        and keep everything else. The file has to exist.

        :param bodies: The bodies of the robot; the file saves a body's spheres under
            its name.
        """
        tree = self._parse_for_saving()
        root = tree.getroot()
        self._remove_elements(
            root=root, elements=[SRDFElement.LINK_SPHERE_APPROXIMATION]
        )
        for body in bodies:
            if not body.collision_spheres:
                continue
            link = etree.SubElement(root, SRDFElement.LINK_SPHERE_APPROXIMATION)
            link.set(SRDFAttribute.LINK, body.name.name)
            link.extend(
                self._element_from_sphere(sphere=sphere)
                for sphere in body.collision_spheres
            )
        self._write(tree=tree)

    @staticmethod
    def _element_from_sphere(*, sphere: Sphere) -> etree._Element:
        """
        :param sphere: A sphere in the frame of its body.
        :return: A :attr:`SRDFElement.SPHERE` of an SRDF file.
        """
        x, y, z = sphere.origin.to_np()[:3, 3]
        element = etree.Element(SRDFElement.SPHERE)
        element.set(SRDFAttribute.CENTER, f"{x} {y} {z}")
        element.set(SRDFAttribute.RADIUS, str(sphere.radius))
        return element

    # %% changing the file

    def _parse_for_saving(self) -> etree._ElementTree:
        """
        :return: The content of the file without its indentation, which
            :meth:`_write` adds again.
        """
        return etree.parse(self.srdf_file, etree.XMLParser(remove_blank_text=True))

    @staticmethod
    def _remove_elements(
        *, root: etree._Element, elements: Iterable[SRDFElement]
    ) -> None:
        """
        Remove every child of the root that is one of these elements.

        :param root: The root element of the file.
        :param elements: The elements to remove.
        """
        for child in list(root.iterchildren(*elements)):
            root.remove(child)

    def _write(self, *, tree: etree._ElementTree) -> None:
        """
        Replace the content of the file.

        :param tree: The new content, written in the encoding it declares.
        """
        tree.write(
            self.srdf_file,
            pretty_print=True,
            xml_declaration=True,
            encoding=tree.docinfo.encoding,
        )
