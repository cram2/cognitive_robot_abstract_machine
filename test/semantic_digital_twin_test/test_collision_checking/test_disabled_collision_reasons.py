"""
Reading and writing why pairs of links are not checked for collisions.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from lxml import etree

from semantic_digital_twin.adapters.srdf import SRDFAttribute
from semantic_digital_twin.collision_checking.disabled_collision_reasons import (
    DisabledCollisionReasons,
)
from semantic_digital_twin.collision_checking.srdf_disabled_pairs import (
    DisableCollisionReason,
)

# %% files


@pytest.fixture()
def srdf_file(tmp_path: Path) -> Path:
    """
    :return: A copy of an SRDF file that disables collisions in all supported ways.
    """
    original = Path(__file__).parent / "resources" / "disabled_pairs.srdf"
    return Path(shutil.copy(original, tmp_path))


def read_elements(*, path: Path) -> list[tuple[str, dict[str, str]]]:
    """
    :return: The tag and the attributes of each element in an SRDF file, in order.
    """
    return [(element.tag, dict(element.attrib)) for element in etree.parse(path).iter()]


# %% reading and writing


def test_reasons_are_read_whatever_the_format_of_a_pair(srdf_file: Path):
    """
    A missing reason and one that is not known are both read as unknown.
    """
    reasons = DisabledCollisionReasons.from_srdf(path=srdf_file)

    assert reasons.reasons_of_link_pairs == {
        frozenset({"base", "torso"}): DisableCollisionReason.Adjacent,
        frozenset({"base", "head"}): DisableCollisionReason.Never,
        frozenset({"head", "torso"}): DisableCollisionReason.Unknown,
        frozenset({"arm", "torso"}): DisableCollisionReason.Unknown,
    }


def test_saving_changes_only_the_reasons_of_the_given_pairs(srdf_file: Path):
    """
    The order of the links of a pair does not matter, and pairs missing from the file
    are not added.
    """
    expected_elements = read_elements(path=srdf_file)
    tag, attributes = expected_elements[3]
    expected_elements[3] = (
        tag,
        {**attributes, SRDFAttribute.REASON: DisableCollisionReason.Default},
    )
    links = frozenset(
        {
            attributes[SRDFAttribute.SECOND_LINK],
            attributes[SRDFAttribute.FIRST_LINK],
        }
    )

    DisabledCollisionReasons(
        reasons_of_link_pairs={
            links: DisableCollisionReason.Default,
            frozenset({"arm", "head"}): DisableCollisionReason.Never,
        }
    ).save_to_srdf(path=srdf_file)

    assert read_elements(path=srdf_file) == expected_elements
