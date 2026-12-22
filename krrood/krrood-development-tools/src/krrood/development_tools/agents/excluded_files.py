"""
The files a repository keeps out of ``krrood check``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from krrood.development_tools.agents.check_configuration import CheckConfiguration

# %% the exclusions a repository declares


@dataclass(kw_only=True, frozen=True)
class ExcludedFiles:
    """
    The files left unchecked, as ``[tool.krrood.check]`` of the ``pyproject.toml`` at a
    repository's root declares them.
    """

    repository_root: Path
    """
    The directory holding the repository's ``pyproject.toml``.
    """

    patterns: tuple[str, ...]
    """
    Regular expressions, each searched for in a file's path relative to
    :attr:`repository_root`, written with forward slashes.
    """

    @classmethod
    def from_repository(cls, *, repository_root: Path) -> ExcludedFiles:
        """
        :param repository_root: The repository's root directory.
        :return: The files it excludes; none when it declares no exclusions.
        """
        configuration = CheckConfiguration.from_repository(
            repository_root=repository_root
        )
        return cls(
            repository_root=repository_root,
            patterns=configuration.excluded_path_patterns,
        )

    def excludes(self, *, path: Path) -> bool:
        """
        :param path: A file.
        :return: Whether one of :attr:`patterns` matches it; never for a file outside
            the repository.
        """
        absolute_path = path.resolve()
        repository_root = self.repository_root.resolve()
        if not absolute_path.is_relative_to(repository_root):
            return False
        relative_path = absolute_path.relative_to(repository_root)
        return any(
            re.search(pattern, relative_path.as_posix()) for pattern in self.patterns
        )
