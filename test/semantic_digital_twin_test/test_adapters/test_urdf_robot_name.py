"""
Tests of the name a URDF gives the robot it describes.
"""

from __future__ import annotations

from xml.etree import ElementTree

from semantic_digital_twin.adapters.urdf import URDFParser

# %% the default prefix is the name of the robot tag


def test_default_prefix_is_the_robot_name_when_the_robot_tag_declares_a_namespace():
    """
    A namespace declared ahead of the name on the robot tag does not hide the name.
    """
    robot = ElementTree.Element("robot", name="namespaced_robot")
    ElementTree.SubElement(
        robot, "{http://www.ros.org/wiki/xacro}property", name="unused", value="1"
    )
    ElementTree.SubElement(robot, "link", name="base")

    parser = URDFParser(urdf=ElementTree.tostring(robot, encoding="unicode"))

    assert parser.prefix == "namespaced_robot"
