"""
Tests of the check for constants declared at module level.
"""

from __future__ import annotations

from krrood.development_tools.agents.module_level_constant import (
    ModuleLevelConstantChecker,
)

from .dataset_files import ModuleLevelConstantSnippet

# %% constants at module level


def reported_code(snippet: ModuleLevelConstantSnippet) -> list[str]:
    """
    :return: The first line of code of each declaration in *snippet* the check reports,
        top to bottom.
    """
    lines = snippet.read_text().splitlines()
    return [
        lines[violation.first_line - 1].strip()
        for violation in ModuleLevelConstantChecker().violations(path=snippet)
    ]


def test_every_constant_at_module_level_is_reported() -> None:
    """
    Private and annotated constants, several declared at once and those declared under a
    condition are all reported.
    """
    assert reported_code(ModuleLevelConstantSnippet.CONSTANTS) == [
        "RETRY_LIMIT = 3",
        "_NAMES: tuple[str, ...] = (",
        "LOWEST, HIGHEST = 0, 9",
        r'LINE_END = "\r\n"',
        r'LINE_END = "\n"',
    ]


def test_a_constant_is_reported_over_all_of_its_lines() -> None:
    """
    A change to any line of a constant's value reports it.
    """
    (names,) = (
        violation
        for violation in ModuleLevelConstantChecker().violations(
            path=ModuleLevelConstantSnippet.CONSTANTS
        )
        if "_NAMES" in violation.description
    )
    lines = ModuleLevelConstantSnippet.CONSTANTS.read_text().splitlines()

    assert lines[names.first_line - 1 : names.last_line] == [
        "_NAMES: tuple[str, ...] = (",
        '    "first",',
        '    "second",',
        ")",
    ]


def test_types_loggers_enum_members_and_local_names_are_not_reported() -> None:
    """
    Type variables, new types and type aliases have to be declared at module level, and
    a name in a class or a function is not declared there.
    """
    assert reported_code(ModuleLevelConstantSnippet.OTHER_DECLARATIONS) == []
