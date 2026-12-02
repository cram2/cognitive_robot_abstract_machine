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

    Terminal nodes are left out, since every framework builds and ticks them.
    """
    classes_naming_another_framework = [
        node_type
        for node_type in classes_of_package(package)
        if issubclass(node_type, StatechartNode)
        and not issubclass(node_type, TerminalNode)
        and {field.name: field for field in fields(node_type)}[
            "ticking_framework"
        ].default
        != framework
    ]

    assert classes_naming_another_framework == []
