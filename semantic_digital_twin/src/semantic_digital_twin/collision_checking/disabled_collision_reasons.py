"""
Why pairs of links are not checked for collisions, as saved in SRDF files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from lxml import etree
from typing_extensions import Self

from semantic_digital_twin.adapters.srdf import SRDFAttribute, SRDFElement
from semantic_digital_twin.collision_checking.srdf_disabled_pairs import (
    DisableCollisionReason,
)


@dataclass(kw_only=True)
class DisabledCollisionReasons:
    """
    Why each pair of links of a robot is not checked for collisions.
    """

    reasons_of_link_pairs: dict[frozenset[str], DisableCollisionReason]
    """
    The reason for each pair of link names.

    A link paired with itself is a single name.
    """

    @classmethod
    def from_srdf(cls, *, path: Path) -> Self:
        """
        :param path: An SRDF file.
        :return: The reason for each pair of links disabled in that file.
        """
        return cls(
            reasons_of_link_pairs={
                cls._read_link_pair(element=element): DisableCollisionReason(
                    element.get(SRDFAttribute.REASON)
                )
                for element in cls._find_disabled_pairs(tree=etree.parse(path))
            }
        )

    def save_to_srdf(self, *, path: Path) -> None:
        """
        Replace the reasons of these pairs in an SRDF file, and keep everything else.

        :param path: An existing SRDF file. Pairs that it does not disable are ignored.
        """
        tree = etree.parse(path)
        for element in self._find_disabled_pairs(tree=tree):
            link_pair = self._read_link_pair(element=element)
            if link_pair in self.reasons_of_link_pairs:
                element.set(SRDFAttribute.REASON, self.reasons_of_link_pairs[link_pair])
        tree.write(path, xml_declaration=True, encoding=tree.docinfo.encoding)

    @staticmethod
    def _find_disabled_pairs(*, tree: etree._ElementTree) -> list[etree._Element]:
        """
        :param tree: The content of an SRDF file.
        :return: The elements that disable a pair of links.
        """
        return list(
            tree.getroot().iterchildren(
                SRDFElement.DISABLE_SELF_COLLISION, SRDFElement.DISABLE_COLLISIONS
            )
        )

    @staticmethod
    def _read_link_pair(*, element: etree._Element) -> frozenset[str]:
        """
        :param element: An element that disables a pair of links.
        :return: The names of these links.
        """
        return frozenset(
            {
                element.attrib[SRDFAttribute.FIRST_LINK],
                element.attrib[SRDFAttribute.SECOND_LINK],
            }
        )
