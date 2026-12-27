"""
Tests of generating ``AGENTS.md`` from rule sections, and of naming code in rules.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from typing_extensions import Callable, Iterator

from krrood.development_tools.agents import shipped_rules
from krrood.development_tools.agents.instructions import AgentsInstructions
from krrood.development_tools.agents.repository_files import (
    RepositoryInstructionsFile,
)
from krrood.development_tools.agents.rule import CodeReference, Section
from krrood.development_tools.agents.rule_module import RuleModule
from krrood.development_tools.agents.shipped_rules.code_style import (
    CodeStyleRules,
    NamingRules,
)
from krrood.development_tools.agents.shipped_rules.documentation import (
    DocumentationRules,
)
from krrood.development_tools.agents.shipped_rules import design_principles
from krrood.development_tools.agents.shipped_rules.design_principles import (
    ConstantsAndClassLevelValuesRules,
    ExceptionModellingRules,
    MethodsRules,
)
from krrood.development_tools.agents.shipped_rules.imports import ImportsRules
from krrood.development_tools.agents.shipped_rules.testing import WritingTestsRules
from krrood.development_tools.agents.shipped_rules.type_hints import TypeHintsRules
from krrood.development_tools.command_line import (
    CommandLine,
    ExitStatus,
    Option,
)
from krrood.development_tools.exceptions import (
    CheckSettingIsNoListOfTexts,
    UnknownDisabledRules,
)
from krrood.development_tools.pyproject import CheckConfiguration, Pyproject
from krrood.development_tools.subcommand import Subcommand
from krrood.exceptions import DataclassException
from krrood.patterns import path_enumeration

from .dataset import rule_sections
from .dataset.rule_sections import (
    DesignPrinciplesRules,
    AssertionsRules,
    ErrorsRules,
    ReleasesThroughCIRules,
    VerificationRules,
)
from .dataset_files import DatasetFile

# %% sections


@pytest.fixture
def shipped_sections() -> list[type[Section]]:
    """
    :return: The top-level sections krrood ships.
    """
    return RuleModule(module=shipped_rules).sections


def test_the_file_lists_the_rules_of_its_sections_under_their_headings(
    repository_root: Path,
) -> None:
    """
    Each section is rendered as its heading followed by its rules.
    """
    instructions = AgentsInstructions(
        repository_root=repository_root,
        sections=[DesignPrinciplesRules, VerificationRules],
    )

    assert instructions.text == DatasetFile.RULE_SECTIONS_TEXT.read_text().format(
        source_path=DesignPrinciplesRules.source_path,
        check_command=Subcommand.CHECK.invocation,
    )


def test_a_section_is_nested_in_the_section_its_parent_returns() -> None:
    assert ErrorsRules.parent is DesignPrinciplesRules


def test_the_subsections_of_a_section_are_the_sections_nested_in_it() -> None:
    assert DesignPrinciplesRules.subsections == [ErrorsRules]


def test_the_descendants_of_a_section_are_it_and_every_section_nested_under_it() -> (
    None
):
    assert DesignPrinciplesRules.descendants == [DesignPrinciplesRules, ErrorsRules]


def test_a_title_names_the_topic_keeping_acronyms_in_capitals() -> None:
    assert ReleasesThroughCIRules.title == "Releases through CI"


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


# %% checkers


def test_the_checkers_are_those_of_the_checked_rules_in_the_sections(
    repository_root: Path,
) -> None:
    """
    Only rules carrying a checker contribute one.
    """
    instructions = AgentsInstructions(
        repository_root=repository_root,
        sections=RuleModule(module=rule_sections).sections,
    )

    assert instructions.checkers == (AssertionsRules.KEEP_ASSERTIONS_SHORT.checker,)


def test_a_rule_without_a_checker_has_none() -> None:
    assert AssertionsRules.ASSERT_EXACTLY.checker is None


def test_the_checked_rules_of_a_section_include_those_of_its_subsections() -> None:
    assert VerificationRules.checked_rules == (AssertionsRules.KEEP_ASSERTIONS_SHORT,)


def test_every_checker_krrood_ships_is_that_of_a_shipped_rule(
    repository_root: Path, shipped_sections: list[type[Section]]
) -> None:
    """
    The checkers come in the order of the sections and rules declaring them.
    """
    assert AgentsInstructions(
        repository_root=repository_root, sections=shipped_sections
    ).checkers == (
        CodeStyleRules.NO_MUTABLE_DEFAULT_ARGUMENTS.checker,
        CodeStyleRules.KEYWORD_ONLY_DATACLASS_FIELDS.checker,
        CodeStyleRules.KEYWORD_ONLY_METHOD_PARAMETERS.checker,
        CodeStyleRules.NO_HAND_WRITTEN_FIELD_ACCESSORS.checker,
        NamingRules.NO_LEADING_PREPOSITIONS.checker,
        NamingRules.NO_BUILTIN_NAMES.checker,
        NamingRules.NO_REBOUND_NAMES.checker,
        design_principles.DesignPrinciplesRules.NO_PROTOCOLS.checker,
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


def test_the_repository_instructions_have_the_checkers_of_all_their_rules(
    project_rules_repository: Path, shipped_sections: list[type[Section]]
) -> None:
    """
    A repository's own rules add no checker when none of them carries one.
    """
    assert (
        AgentsInstructions.from_repository(
            repository_root=project_rules_repository
        ).checkers
        == AgentsInstructions(
            repository_root=project_rules_repository, sections=shipped_sections
        ).checkers
    )


# %% rules a repository disables


def test_a_disabled_rule_contributes_no_checker(
    repository_root: Path,
    shipped_sections: list[type[Section]],
    copy_into_temporary_directory: Callable[[DatasetFile, str], Path],
) -> None:
    copy_into_temporary_directory(
        DatasetFile.SHORT_PROSE_DISABLING_PYPROJECT, "pyproject.toml"
    )

    checkers = AgentsInstructions.from_repository(
        repository_root=repository_root
    ).checkers

    assert checkers == tuple(
        checker
        for checker in AgentsInstructions(
            repository_root=repository_root, sections=shipped_sections
        ).checkers
        if checker != DocumentationRules.SHORT_PROSE.checker
    )


def test_the_file_leaves_out_a_disabled_rule_alone(
    repository_root: Path,
    copy_into_temporary_directory: Callable[[DatasetFile, str], Path],
) -> None:
    """
    The file differs from the one listing every rule by the disabled rule's line only.
    """
    complete_lines = AgentsInstructions.from_repository(
        repository_root=repository_root
    ).text.splitlines()
    copy_into_temporary_directory(
        DatasetFile.SHORT_PROSE_DISABLING_PYPROJECT, "pyproject.toml"
    )

    lines = AgentsInstructions.from_repository(
        repository_root=repository_root
    ).text.splitlines()

    assert lines == [
        line
        for line in complete_lines
        if DocumentationRules.SHORT_PROSE.statement not in line
    ]
    assert len(lines) == len(complete_lines) - 1


def test_a_section_with_only_disabled_rules_keeps_its_heading_above_its_subsections(
    repository_root: Path,
) -> None:
    """
    The comment naming where the section's rules come from goes with the rules.
    """
    sections = [DesignPrinciplesRules]
    complete_lines = AgentsInstructions(
        repository_root=repository_root, sections=sections
    ).text.splitlines()

    lines = AgentsInstructions(
        repository_root=repository_root,
        sections=sections,
        disabled_rules=(DesignPrinciplesRules.KEEP_DESIGNS_SIMPLE,),
    ).text.splitlines()

    heading_line = complete_lines.index(DesignPrinciplesRules.heading)
    assert (
        lines == complete_lines[: heading_line + 1] + complete_lines[heading_line + 3 :]
    )


def test_a_section_without_an_enabled_rule_in_it_or_below_is_left_out(
    repository_root: Path,
) -> None:
    instructions = AgentsInstructions(
        repository_root=repository_root,
        sections=[DesignPrinciplesRules, VerificationRules],
        disabled_rules=tuple(AssertionsRules),
    )

    assert (
        instructions.text
        == AgentsInstructions(
            repository_root=repository_root, sections=[DesignPrinciplesRules]
        ).text
    )


@pytest.mark.parametrize(
    "pyproject",
    [
        DatasetFile.TEXT_DISABLING_PYPROJECT,
        DatasetFile.NUMBER_DISABLING_PYPROJECT,
        DatasetFile.TEXT_EXCLUDING_PYPROJECT,
    ],
)
def test_a_setting_that_is_no_list_of_texts_fails(
    pyproject: DatasetFile,
    repository_root: Path,
    copy_into_temporary_directory: Callable[[DatasetFile, str], Path],
) -> None:
    """
    A text is refused instead of being read as the list of its characters.
    """
    copy_into_temporary_directory(pyproject, Pyproject.file_name)

    with pytest.raises(CheckSettingIsNoListOfTexts):
        CheckConfiguration.from_repository(repository_root=repository_root)


def test_disabling_an_unknown_rule_fails(
    repository_root: Path,
    copy_into_temporary_directory: Callable[[DatasetFile, str], Path],
) -> None:
    """
    Only the name that matches no rule is reported.
    """
    copy_into_temporary_directory(
        DatasetFile.UNKNOWN_RULE_DISABLING_PYPROJECT, "pyproject.toml"
    )

    with pytest.raises(UnknownDisabledRules) as raised:
        AgentsInstructions.from_repository(repository_root=repository_root)

    assert raised.value.unknown_names == ("DocumentationRules.NO_SUCH_RULE",)


def test_disabling_a_rule_without_a_checker_fails(
    repository_root: Path,
    copy_into_temporary_directory: Callable[[DatasetFile, str], Path],
) -> None:
    """
    ``krrood check`` never checks such a rule, so there is nothing to disable.
    """
    copy_into_temporary_directory(
        DatasetFile.UNCHECKED_RULE_DISABLING_PYPROJECT, "pyproject.toml"
    )

    with pytest.raises(UnknownDisabledRules) as raised:
        AgentsInstructions.from_repository(repository_root=repository_root)

    assert raised.value.unknown_names == (NamingRules.NEVER_ABBREVIATE.qualified_name,)


# %% code named by rules


def test_a_class_is_named_by_its_import_path() -> None:
    """
    A class is rendered as its module and qualified name.
    """
    assert CodeReference(target=DataclassException).path == (
        f"`{DataclassException.__module__}.{DataclassException.__qualname__}`"
    )


def test_a_module_is_named_by_its_import_path() -> None:
    """
    A module is rendered as its dotted name.
    """
    assert (
        CodeReference(target=path_enumeration).path == f"`{path_enumeration.__name__}`"
    )


def test_an_object_is_named_by_the_module_it_is_imported_from() -> None:
    """
    An object re-exported by a public module is rendered with that module, not the
    defining one.
    """
    assert CodeReference(target=pytest.raises, public_module=pytest).path == (
        f"`{pytest.__name__}.{pytest.raises.__qualname__}`"
    )


def test_a_method_is_named_by_its_own_name() -> None:
    """
    The short form of a reference is the object's own name.
    """
    assert CodeReference(target=DataclassException.error_message).name == (
        f"`{DataclassException.error_message.__name__}`"
    )


# %% project rules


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


@pytest.fixture
def project_rules_package_repository(
    repository_root: Path,
    copy_into_temporary_directory: Callable[[DatasetFile, str], Path],
    forget_project_rules: None,
) -> Path:
    """
    :return: :func:`repository_root`, holding the repository's own rules package.
    """
    copy_into_temporary_directory(
        DatasetFile.PROJECT_RULES_PACKAGE, RepositoryInstructionsFile.PROJECT_RULES
    )
    return repository_root


def test_the_file_lists_the_project_sections_after_the_shipped_ones(
    project_rules_repository: Path, shipped_sections: list[type[Section]]
) -> None:
    """
    A repository's own sections follow the shipped sections.
    """
    project_rules = RuleModule.import_from(
        directory=project_rules_repository,
        module_name=RepositoryInstructionsFile.PROJECT_RULES,
    )

    assert AgentsInstructions.from_repository(
        repository_root=project_rules_repository
    ).sections == (shipped_sections + [project_rules.module.DeploymentRules])


def test_the_file_lists_no_section_declared_outside_the_rule_modules(
    repository_root: Path,
) -> None:
    """
    A section defined elsewhere, though imported, is not listed.
    """
    assert DesignPrinciplesRules not in (
        AgentsInstructions.from_repository(repository_root=repository_root).sections
    )


def test_a_package_lists_the_sections_its_modules_define_alphabetically(
    project_rules_package_repository: Path,
) -> None:
    """
    The sections of a rules package's modules are ordered by their headings.
    """
    package = RuleModule.import_from(
        directory=project_rules_package_repository,
        module_name=RepositoryInstructionsFile.PROJECT_RULES,
    ).module

    assert RuleModule(module=package).sections == [
        package.monitoring.AlertingRules,
        package.operations.DeploymentRules,
        package.operations.ReleasesRules,
    ]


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

    project_rules = RuleModule.import_from(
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
        RuleModule.import_from(
            directory=project_rules_repository,
            module_name=RepositoryInstructionsFile.PROJECT_RULES,
        ).module
        is RuleModule.import_from(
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
        RuleModule.import_from(
            directory=repository_root,
            module_name=RepositoryInstructionsFile.PROJECT_RULES,
        )
        is None
    )


# %% command line


def test_agents_md_command_writes_a_new_file(repository_root: Path) -> None:
    """
    ``krrood agents-md`` writes a missing file and exits with a failure, as pre-commit
    expects of a hook that changed a file.
    """
    exit_status = CommandLine.main(command_line=[Subcommand.AGENTS_MD])

    assert exit_status == ExitStatus.FAILURE
    assert (repository_root / RepositoryInstructionsFile.AGENTS).read_text() == (
        AgentsInstructions.from_repository(repository_root=repository_root).text
    )


def test_agents_md_command_replaces_a_hand_written_file(
    repository_root: Path,
) -> None:
    """
    A file written by hand is replaced by the generated one.
    """
    path = repository_root / RepositoryInstructionsFile.AGENTS
    path.write_text(DatasetFile.HAND_WRITTEN_RULES.read_text())

    CommandLine.main(command_line=[Subcommand.AGENTS_MD])

    assert path.read_text() == (
        AgentsInstructions.from_repository(repository_root=repository_root).text
    )


def test_agents_md_command_succeeds_when_the_file_is_current(
    repository_root: Path,
) -> None:
    """
    Regenerating a current file changes nothing and exits successfully.
    """
    CommandLine.main(command_line=[Subcommand.AGENTS_MD])
    assert CommandLine.main(command_line=[Subcommand.AGENTS_MD]) == ExitStatus.SUCCESS


def test_check_fails_on_an_edited_file_without_rewriting_it(
    repository_root: Path,
) -> None:
    """
    Verifying an edited file fails and leaves the edit in place.
    """
    path = repository_root / RepositoryInstructionsFile.AGENTS
    path.write_text(DatasetFile.HAND_WRITTEN_RULES.read_text())

    exit_status = CommandLine.main(command_line=[Subcommand.AGENTS_MD, Option.CHECK])

    assert exit_status == ExitStatus.FAILURE
    assert path.read_text() == DatasetFile.HAND_WRITTEN_RULES.read_text()


def test_agents_md_command_adds_the_project_rules(
    project_rules_repository: Path,
) -> None:
    """
    The generated file lists the repository's own rules.
    """
    CommandLine.main(command_line=[Subcommand.AGENTS_MD])

    text = (project_rules_repository / RepositoryInstructionsFile.AGENTS).read_text()
    assert RuleModule.import_from(
        directory=project_rules_repository,
        module_name=RepositoryInstructionsFile.PROJECT_RULES,
    ).module.DeploymentRules.heading in (text.splitlines())


def test_check_fails_when_the_file_is_missing(repository_root: Path) -> None:
    """
    Verifying a missing file fails.
    """
    assert (
        CommandLine.main(command_line=[Subcommand.AGENTS_MD, Option.CHECK])
        == ExitStatus.FAILURE
    )
