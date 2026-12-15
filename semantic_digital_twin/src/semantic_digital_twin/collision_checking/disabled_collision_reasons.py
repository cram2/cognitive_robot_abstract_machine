"""
Why pairs of links are not checked for collisions, as saved in SRDF files.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from lxml import etree
from typing_extensions import Self

from semantic_digital_twin.adapters.srdf import CollisionSRDF, SRDFAttribute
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
            reasons_of_link_pairs=CollisionSRDF.read_reasons_of_link_pairs(
                root=etree.parse(path).getroot()
            )
        )

    def save_to_srdf(self, *, path: Path) -> None:
        """
        Replace the reasons of these pairs in an SRDF file, and keep everything else.

        :param path: An existing SRDF file. Pairs that it does not disable are ignored.
        """
        tree = etree.parse(path)
        for element in CollisionSRDF.find_disabled_pairs(root=tree.getroot()):
            link_pair = CollisionSRDF.read_link_pair(element=element)
            if link_pair in self.reasons_of_link_pairs:
                element.set(SRDFAttribute.REASON, self.reasons_of_link_pairs[link_pair])
        tree.write(path, xml_declaration=True, encoding=tree.docinfo.encoding)
