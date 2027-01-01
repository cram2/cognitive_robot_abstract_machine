"""
Tests of the rules this repository runs basstler with.
"""

from __future__ import annotations

from basstler.code_rules.ruleset import ProjectCodeRules
from krrood.development_tools.agents.shipped_rules.documentation import (
    DocumentationRules,
)

from cognitive_robot_abstract_machine.orm_interface_imports import (
    ModuleLevelOrmInterfaceImportChecker,
)
from cognitive_robot_abstract_machine.orm_interfaces import REPOSITORY_ROOT


def test_the_repository_is_held_to_the_shipped_rules_and_its_own() -> None:
    checkers = ProjectCodeRules.from_project(project_root=REPOSITORY_ROOT).checkers

    assert DocumentationRules.SHORT_PROSE.checker in checkers
    assert ModuleLevelOrmInterfaceImportChecker() in checkers
