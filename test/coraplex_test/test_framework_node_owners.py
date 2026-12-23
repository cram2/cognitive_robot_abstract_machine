"""
Tests that every node class a framework defines names that framework as the one ticking
its nodes, so that other frameworks read them as stand-ins without importing the class.
"""

from __future__ import annotations

import types
from dataclasses import fields

import pytest

import coraplex
import giskardpy
from cramph.data_types import Framework
from cramph.node import StatechartNode, TerminalNode
from krrood.class_diagrams.utils import classes_of_package

# %% node classes of each framework


@pytest.mark.parametrize(
    "package, framework",
    [(giskardpy, Framework.GISKARDPY), (coraplex, Framework.CORAPLEX)],
)
def test_every_node_class_of_a_framework_names_it(
    package: types.ModuleType, framework: Framework
) -> None:
    """
    Checks the default a new node takes, which a dataclass base listed before the
    framework's base resets.

    Terminal nodes every framework builds and ticks are left out.
    """
    classes_naming_another_framework = [
        node_type
        for node_type in classes_of_package(package)
        if issubclass(node_type, StatechartNode)
        and not (
            issubclass(node_type, TerminalNode)
            and node_type.is_ticked_by_every_framework
        )
        and {field.name: field for field in fields(node_type)}[
            "ticking_framework"
        ].default
        != framework
    ]

    assert classes_naming_another_framework == []


def test_giskard_alone_ticks_the_terminal_nodes_of_giskardpy() -> None:
    """
    Their observations read the controller and the collisions of Giskard, so the other
    frameworks take their states from Giskard's updates.
    """
    terminal_node_classes_every_framework_ticks = [
        node_type
        for node_type in classes_of_package(giskardpy)
        if issubclass(node_type, TerminalNode)
        and node_type.is_ticked_by_every_framework
    ]

    assert terminal_node_classes_every_framework_ticks == []
