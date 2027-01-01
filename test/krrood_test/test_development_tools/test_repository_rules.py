"""
Tests of the rules krrood ships, and of the rules a repository is held to.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest
from basstler.code_rules import rules as basstler_rules
from basstler.code_rules.checker import CheckerSuite
from basstler.code_rules.instructions import AgentsInstructions
from basstler.code_rules.rule import Section
from basstler.code_rules.rule_module import RuleModule
from basstler.code_rules.ruleset import CodeRuleset, ProjectCodeRules
from basstler.locations import WorkspaceLocation
from basstler.playbook.command_group import CommandGroup
from basstler.playbook.component import PlaybookComponent
from basstler.playbook.playbook import DefaultPlaybook
from krrood.development_tools.agents import shipped_rules
from krrood.development_tools.agents.repository_files import (
    RepositoryInstructionsFile,
)
from krrood.development_tools.agents.repository_rules import RepositoryRules
from krrood.development_tools.agents.shipped_rules.design_principles import (
    ConstantsAndClassLevelValuesRules,
)
from krrood.development_tools.agents.shipped_rules.documentation import (
    DocumentationRules,
)
from krrood.development_tools.declaration_module import DeclarationModule
from typing_extensions import Callable, Iterator

from .dataset_files import DatasetFile, ViolationSnippet

# %% the shipped rules


@pytest.fixture
def shipped_sections() -> list[type[Section]]:
    """
    :return: The top-level sections krrood ships.
    """
    return RuleModule(module=shipped_rules).sections


def test_no_two_shipped_sibling_sections_share_a_title(
    shipped_sections: list[type[Section]],
) -> None:
    sibling_titles = [[section.title for section in shipped_sections]]
    unvisited = list(shipped_sections)
    while unvisited:
        section = unvisited.pop()
        sibling_titles.append([subsection.title for subsection in section.subsections])
        unvisited.extend(section.subsections)

    assert all(len(titles) == len(set(titles)) for titles in sibling_titles)


def test_shipped_rules_name_no_cram_package(
    repository_root: Path, shipped_sections: list[type[Section]]
) -> None:
    """
    The rules krrood ships stay usable by any repository, so none names a package of
    this one.
    """
    text = AgentsInstructions(
        repository_root=repository_root, sections=shipped_sections
    ).text

    assert "cram" not in text.lower()


# %% a repository's own rules


@pytest.fixture
def forget_project_rules() -> Iterator[None]:
    """
    Remove the repository's rules module and its modules from the imported modules after
    the test, so that the next test imports its own.
    """
    yield
    for module_name in list(sys.modules):
        if module_name.split(".")[0] == RepositoryInstructionsFile.PROJECT_RULES:
            del sys.modules[module_name]


@pytest.fixture
def project_rules_repository(
    repository_root: Path,
    copy_into_temporary_directory: Callable[[DatasetFile, str], Path],
    forget_project_rules: None,
) -> Path:
    """
    :return: :func:`repository_root`, holding the repository's own rules module.
    """
    copy_into_temporary_directory(
        DatasetFile.PROJECT_RULES_MODULE,
        f"{RepositoryInstructionsFile.PROJECT_RULES}.py",
    )
    return repository_root


def test_the_project_rules_can_import_the_modules_of_their_repository(
    repository_root: Path,
    copy_into_temporary_directory: Callable[[DatasetFile, str], Path],
    forget_project_rules: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "path", list(sys.path))
    copy_into_temporary_directory(
        DatasetFile.PROJECT_RULES_IMPORTING_REPOSITORY,
        f"{RepositoryInstructionsFile.PROJECT_RULES}.py",
    )
    copy_into_temporary_directory(
        DatasetFile.REPOSITORY_WORDING, "repository_wording.py"
    )

    project_rules = DeclarationModule.import_from(
        directory=repository_root, module_name=RepositoryInstructionsFile.PROJECT_RULES
    )

    assert project_rules.sections == [project_rules.module.ReviewRules]


def test_the_project_rules_module_is_imported_once(
    project_rules_repository: Path,
) -> None:
    """
    Importing a repository's rules twice yields the same module.
    """
    assert (
        DeclarationModule.import_from(
            directory=project_rules_repository,
            module_name=RepositoryInstructionsFile.PROJECT_RULES,
        ).module
        is DeclarationModule.import_from(
            directory=project_rules_repository,
            module_name=RepositoryInstructionsFile.PROJECT_RULES,
        ).module
    )


def test_a_project_rules_module_that_failed_to_import_is_not_reused(
    repository_root: Path,
    copy_into_temporary_directory: Callable[[DatasetFile, str], Path],
    forget_project_rules: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """
    The rules module imports a module its repository lacks, so every import of it fails.
    """
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "repository_wording", raising=False)
    copy_into_temporary_directory(
        DatasetFile.PROJECT_RULES_IMPORTING_REPOSITORY,
        f"{RepositoryInstructionsFile.PROJECT_RULES}.py",
    )

    for _ in range(2):
        with pytest.raises(ModuleNotFoundError):
            DeclarationModule.import_from(
                directory=repository_root,
                module_name=RepositoryInstructionsFile.PROJECT_RULES,
            )


def test_a_repository_without_a_project_rules_module_has_none(
    repository_root: Path,
) -> None:
    """
    A repository declaring no rules of its own has no rules module.
    """
    assert (
        DeclarationModule.import_from(
            directory=repository_root,
            module_name=RepositoryInstructionsFile.PROJECT_RULES,
        )
        is None
    )


# %% the rules a repository is held to


def test_a_repository_without_rules_of_its_own_is_held_to_the_shipped_ones(
    repository_root: Path,
) -> None:
    assert RepositoryRules(repository_root=repository_root).rulesets == (
        CodeRuleset(rule_module=RuleModule(module=shipped_rules)),
    )


def test_the_rules_of_a_repository_follow_the_shipped_ones(
    project_rules_repository: Path, shipped_sections: list[type[Section]]
) -> None:
    rulesets = RepositoryRules(repository_root=project_rules_repository).rulesets

    project_rules = sys.modules[RepositoryInstructionsFile.PROJECT_RULES]
    assert [section for ruleset in rulesets for section in ruleset.rules] == [
        *shipped_sections,
        project_rules.DeploymentRules,
    ]


def component_identity(
    *, component: PlaybookComponent
) -> PlaybookComponent | tuple[str, ...]:
    """
    :param component: A component of a playbook.
    :return: What tells the component apart in any playbook: the name of a command group,
        whose application may be built anew for each playbook, else the component itself.
    """
    if isinstance(component, CommandGroup):
        return component.app.name
    return component


def test_the_playbook_replaces_only_the_rules_basstler_itself_follows(
    repository_root: Path,
) -> None:
    rules = RepositoryRules(repository_root=repository_root)
    basstler_ruleset = CodeRuleset(rule_module=RuleModule(module=basstler_rules))

    assert [
        component_identity(component=component)
        for component in rules.playbook.components
    ] == [
        *(
            component_identity(component=component)
            for component in DefaultPlaybook().components
            if component != basstler_ruleset
        ),
        *rules.rulesets,
    ]


def test_basstler_checks_a_repository_against_the_rules_of_its_playbook(
    playbook_repository: Path,
) -> None:
    """
    The snippet breaks one shipped rule, which :attr:`DatasetFile.PROJECT_PLAYBOOK`
    chooses.
    """
    path = playbook_repository / "module.py"
    shutil.copyfile(ViolationSnippet.GLOBAL_STATEMENT, path)
    checker = ConstantsAndClassLevelValuesRules.NO_GLOBAL_STATEMENT.checker

    violations = CheckerSuite(
        checkers=ProjectCodeRules.from_project(
            project_root=playbook_repository
        ).checkers
    ).violations(paths=[path])

    assert violations == list(checker.violations(path=path))


def test_the_agent_instructions_leave_out_a_disabled_shipped_rule(
    playbook_repository: Path,
    copy_into_temporary_directory: Callable[[DatasetFile, str], Path],
) -> None:
    copy_into_temporary_directory(
        DatasetFile.SHORT_PROSE_DISABLING_PYPROJECT, WorkspaceLocation.METADATA.name
    )

    assert AgentsInstructions.from_repository(
        repository_root=playbook_repository
    ).disabled_rules == (DocumentationRules.SHORT_PROSE,)
