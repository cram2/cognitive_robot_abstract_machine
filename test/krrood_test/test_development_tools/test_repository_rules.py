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
from basstler.playbook.playbook import DefaultPlaybook
from krrood.development_tools.agents import shipped_rules
from krrood.development_tools.agents.named_code_reference import NamedCodeReference
from krrood.development_tools.agents.repository_files import (
    RepositoryInstructionsFile,
)
from krrood.development_tools.agents.repository_rules import RepositoryRules
from krrood.development_tools.agents.shipped_rules.code_style import (
    CodeStyleRules,
    NamingRules,
)
from krrood.development_tools.agents.shipped_rules.design_principles import (
    ConstantsAndClassLevelValuesRules,
    DesignPrinciplesRules,
    ExceptionModellingRules,
    MethodsRules,
)
from krrood.development_tools.agents.shipped_rules.documentation import (
    DocumentationRules,
)
from krrood.development_tools.agents.shipped_rules.imports import ImportsRules
from krrood.development_tools.agents.shipped_rules.testing import WritingTestsRules
from krrood.development_tools.agents.shipped_rules.type_hints import TypeHintsRules
from krrood.development_tools.declaration_module import DeclarationModule
from krrood.exceptions import DataclassException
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


def test_every_checker_krrood_ships_is_that_of_a_shipped_rule(
    shipped_sections: list[type[Section]],
) -> None:
    """
    The checkers come in the order of the sections and rules declaring them.
    """
    assert tuple(
        rule.checker for section in shipped_sections for rule in section.checked_rules
    ) == (
        CodeStyleRules.NO_MUTABLE_DEFAULT_ARGUMENTS.checker,
        CodeStyleRules.KEYWORD_ONLY_DATACLASS_FIELDS.checker,
        CodeStyleRules.KEYWORD_ONLY_METHOD_PARAMETERS.checker,
        CodeStyleRules.NO_HAND_WRITTEN_FIELD_ACCESSORS.checker,
        NamingRules.NO_LEADING_PREPOSITIONS.checker,
        NamingRules.NO_BUILTIN_NAMES.checker,
        NamingRules.NO_REBOUND_NAMES.checker,
        DesignPrinciplesRules.NO_PROTOCOLS.checker,
        MethodsRules.NO_SUPERFLUOUS_NESTING.checker,
        ExceptionModellingRules.RAISE_CUSTOM_EXCEPTIONS.checker,
        ExceptionModellingRules.NO_ASSERT_OUTSIDE_TESTS.checker,
        ConstantsAndClassLevelValuesRules.NO_MODULE_LEVEL_CONSTANT.checker,
        ConstantsAndClassLevelValuesRules.NO_GLOBAL_STATEMENT.checker,
        DocumentationRules.DOCUMENT_EVERY_CONSTRUCT.checker,
        DocumentationRules.SHORT_PROSE.checker,
        DocumentationRules.NO_COMMENTED_OUT_CODE.checker,
        ImportsRules.ABSOLUTE_IMPORTS.checker,
        ImportsRules.IMPORTS_AT_THE_TOP.checker,
        ImportsRules.NO_RUNTIME_IMPORTS_UNDER_TYPE_CHECKING.checker,
        ImportsRules.CORE_LOADS_ONLY_CORE.checker,
        WritingTestsRules.NO_UNITTEST_TEST_CASES.checker,
        TypeHintsRules.ANNOTATE_EVERYTHING.checker,
        TypeHintsRules.BUILTIN_GENERICS.checker,
        TypeHintsRules.FUTURE_ANNOTATIONS.checker,
    )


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


def test_the_playbook_replaces_only_the_rules_basstler_itself_follows(
    repository_root: Path,
) -> None:
    rules = RepositoryRules(repository_root=repository_root)
    basstler_ruleset = CodeRuleset(rule_module=RuleModule(module=basstler_rules))

    assert rules.playbook.components == (
        *(
            component
            for component in DefaultPlaybook().components
            if component != basstler_ruleset
        ),
        *rules.rulesets,
    )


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


# %% code named by rules


def test_a_method_is_named_by_its_own_name() -> None:
    """
    The short form of a reference is the object's own name.
    """
    assert NamedCodeReference(target=DataclassException.error_message).name == (
        f"`{DataclassException.error_message.__name__}`"
    )
