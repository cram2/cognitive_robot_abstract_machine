"""
What a repository configures for ``krrood check``.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from krrood.development_tools.agents.core_boundary import (
    DeclarationFile,
    PyprojectKey,
)

# %% the table a repository declares


@dataclass(kw_only=True, frozen=True)
class CheckConfiguration:
    """
    The ``[tool.krrood.check]`` table of the ``pyproject.toml`` at a repository's root.
    """

    excluded_path_patterns: tuple[str, ...] = ()
    """
    Regular expressions matching the paths of the files left unchecked.
    """

    disabled_rule_names: tuple[str, ...] = ()
    """
    The names of the rules the repository does not follow, each qualified with its
    section, such as ``DocumentationRules.SHORT_PROSE``.
    """

    @classmethod
    def from_repository(cls, *, repository_root: Path) -> CheckConfiguration:
        """
        :param repository_root: The repository's root directory.
        :return: What it configures; nothing when it has no such table.
        """
        pyproject_path = repository_root / DeclarationFile.PYPROJECT
        if not pyproject_path.is_file():
            return cls()
        pyproject = tomllib.loads(pyproject_path.read_text())
        check = (
            pyproject.get(PyprojectKey.TOOL, {})
            .get(PyprojectKey.KRROOD, {})
            .get(PyprojectKey.CHECK, {})
        )
        return cls(
            excluded_path_patterns=tuple(check.get(PyprojectKey.EXCLUDE, ())),
            disabled_rule_names=tuple(check.get(PyprojectKey.DISABLED_RULES, ())),
        )
