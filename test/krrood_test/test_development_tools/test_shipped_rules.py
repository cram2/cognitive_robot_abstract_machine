"""
Tests that the checkers of the shipped rules report the code breaking them.
"""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path

import pytest
from basstler.code_rules.checker import CodeRuleChecker
from basstler.code_rules.rule import AgentRule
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
from typing_extensions import Callable

from .dataset_files import DatasetFile, DatasetMarker, ViolationSnippet

# %% file names a copied snippet is checked under


class CopiedModuleName(StrEnum):
    """
    The names a snippet is copied under, inside and outside a test suite.
    """

    OUTSIDE_TESTS = "module.py"
    """
    A module pytest does not collect.
    """

    TEST = "test_module.py"
    """
    A module pytest collects as a test.
    """

    STANDARD_LIBRARY_MODULE = "logging.py"
    """
    A top-level module named like a module of the standard library.
    """


# %% helpers


def marked_lines(path: Path) -> list[int]:
    """
    :return: The lines of *path* marked with :attr:`DatasetMarker.VIOLATION`.
    """
    return [
        number
        for number, line in enumerate(path.read_text().splitlines(), start=1)
        if line.endswith(DatasetMarker.VIOLATION)
    ]


def reported_lines(checker: CodeRuleChecker, path: Path) -> list[int]:
    """
    :return: The first line of each violation *checker* reports in *path*, top to bottom.
    """
    return sorted(violation.first_line for violation in checker.violations(path=path))


# %% code breaking a shipped rule


@pytest.mark.parametrize(
    "rule, snippet, file_name",
    [
        (
            CodeStyleRules.NO_MUTABLE_DEFAULT_ARGUMENTS,
            ViolationSnippet.MUTABLE_DEFAULT,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            ExceptionModellingRules.NO_ASSERT_OUTSIDE_TESTS,
            ViolationSnippet.ASSERTION,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            TypeHintsRules.ANNOTATE_EVERYTHING,
            ViolationSnippet.MISSING_TYPE_HINTS,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            TypeHintsRules.BUILTIN_GENERICS,
            ViolationSnippet.TYPING_CONSTRUCTS,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            TypeHintsRules.FUTURE_ANNOTATIONS,
            ViolationSnippet.MISSING_FUTURE_IMPORT,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            TypeHintsRules.FUTURE_ANNOTATIONS,
            ViolationSnippet.QUOTED_ANNOTATIONS,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            ImportsRules.ABSOLUTE_IMPORTS,
            ViolationSnippet.RELATIVE_IMPORTS,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            WritingTestsRules.NO_UNITTEST_TEST_CASES,
            ViolationSnippet.UNITTEST_CASE,
            CopiedModuleName.TEST,
        ),
        (
            ImportsRules.IMPORTS_AT_THE_TOP,
            ViolationSnippet.IMPORT_AFTER_CODE,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            DesignPrinciplesRules.NO_PROTOCOLS,
            ViolationSnippet.PROTOCOL_INTERFACE,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            CodeStyleRules.NO_MUTABLE_DEFAULT_ARGUMENTS,
            ViolationSnippet.MUTABLE_DATACLASS_DEFAULT,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            ExceptionModellingRules.RAISE_CUSTOM_EXCEPTIONS,
            ViolationSnippet.VANILLA_EXCEPTIONS,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            ConstantsAndClassLevelValuesRules.NO_GLOBAL_STATEMENT,
            ViolationSnippet.GLOBAL_STATEMENT,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            ConstantsAndClassLevelValuesRules.NO_MODULE_LEVEL_CONSTANT,
            ViolationSnippet.MODULE_LEVEL_CONSTANT,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            NamingRules.NO_BUILTIN_NAMES,
            ViolationSnippet.BUILTIN_NAMES,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            NamingRules.NO_BUILTIN_NAMES,
            ViolationSnippet.STANDARD_LIBRARY_NAME,
            CopiedModuleName.STANDARD_LIBRARY_MODULE,
        ),
        (
            NamingRules.NO_BUILTIN_NAMES,
            ViolationSnippet.BUILTIN_IMPORT_NAMES,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            NamingRules.NO_REBOUND_NAMES,
            ViolationSnippet.REBOUND_NAMES,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            MethodsRules.NO_SUPERFLUOUS_NESTING,
            ViolationSnippet.SUPERFLUOUS_NESTING,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            DocumentationRules.NO_COMMENTED_OUT_CODE,
            ViolationSnippet.COMMENTED_OUT_CODE,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            ImportsRules.NO_RUNTIME_IMPORTS_UNDER_TYPE_CHECKING,
            ViolationSnippet.TYPE_CHECKING_RUNTIME_IMPORT,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
    ],
)
def test_a_shipped_rule_reports_the_code_breaking_it(
    repository_root: Path,
    copy_into_temporary_directory: Callable[[DatasetFile, str], Path],
    rule: AgentRule,
    snippet: ViolationSnippet,
    file_name: str,
) -> None:
    """
    Each rule's checker reports exactly the marked lines of the snippet breaking it.
    """
    path = copy_into_temporary_directory(snippet, file_name)

    assert reported_lines(rule.checker, path) == marked_lines(path)


@pytest.mark.parametrize(
    "rule, snippet, file_name",
    [
        (
            ExceptionModellingRules.NO_ASSERT_OUTSIDE_TESTS,
            ViolationSnippet.ASSERTION,
            CopiedModuleName.TEST,
        ),
        (
            ImportsRules.ABSOLUTE_IMPORTS,
            ViolationSnippet.RELATIVE_IMPORTS,
            CopiedModuleName.TEST,
        ),
        (
            WritingTestsRules.NO_UNITTEST_TEST_CASES,
            ViolationSnippet.UNITTEST_CASE,
            CopiedModuleName.OUTSIDE_TESTS,
        ),
        (
            ExceptionModellingRules.RAISE_CUSTOM_EXCEPTIONS,
            ViolationSnippet.VANILLA_EXCEPTIONS,
            CopiedModuleName.TEST,
        ),
        (
            TypeHintsRules.ANNOTATE_EVERYTHING,
            ViolationSnippet.MISSING_TYPE_HINTS,
            CopiedModuleName.TEST,
        ),
    ],
)
def test_a_shipped_rule_leaves_the_modules_it_exempts_alone(
    repository_root: Path,
    copy_into_temporary_directory: Callable[[DatasetFile, str], Path],
    rule: AgentRule,
    snippet: ViolationSnippet,
    file_name: str,
) -> None:
    """
    Tests may assert, import relatively, raise builtin exceptions and leave out type
    hints; only tests are held to pytest's style.
    """
    path = copy_into_temporary_directory(snippet, file_name)

    assert reported_lines(rule.checker, path) == []
