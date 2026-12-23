"""
The parts of a ``pyproject.toml`` the development tools read.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from krrood.development_tools.exceptions import CheckSettingIsNoListOfTexts
from krrood.patterns.classproperty import classproperty
from packaging.utils import canonicalize_name
from typing_extensions import Any

# %% keys of a pyproject.toml


class PyprojectKey(StrEnum):
    """The keys of a ``pyproject.toml`` the development tools read."""

    PROJECT = "project"
    NAME = "name"
    DEPENDENCIES = "dependencies"
    OPTIONAL_DEPENDENCIES = "optional-dependencies"
    TOOL = "tool"
    UV = "uv"
    CACHE_KEYS = "cache-keys"
    """The key in ``[tool.uv]`` listing what makes uv rebuild a package's
    metadata when it changes."""
    WORKSPACE = "workspace"
    MEMBERS = "members"
    SETUPTOOLS = "setuptools"
    DYNAMIC = "dynamic"
    VERSION = "version"
    ATTRIBUTE = "attr"
    PACKAGE_DIRECTORY = "package-dir"
    PACKAGES = "packages"
    FIND = "find"
    WHERE = "where"
    ROOT_PACKAGE = ""
    """The ``package-dir`` entry every package not mapped by name falls
    under."""
    KRROOD = "krrood"
    """The table in ``[tool]`` holding krrood's configuration."""
    CORE_BOUNDARY = "core-boundary"
    """The table in ``[tool.krrood]`` declaring the core boundary."""
    CORE = "core"
    """The key in ``[tool.krrood.core-boundary]`` listing the packages and modules
    of core."""
    CHECK = "check"
    """The table in ``[tool.krrood]`` configuring ``krrood check``."""
    EXCLUDE = "exclude"
    """The optional key in ``[tool.krrood.check]`` listing the files left
    unchecked."""
    DISABLED_RULES = "disabled-rules"
    """The optional key in ``[tool.krrood.check]`` listing the rules not
    followed."""


# %% the pyproject.toml model
@dataclass(frozen=True, kw_only=True)
class Pyproject:
    """The parts of a ``pyproject.toml`` the development tools read.

    Only :meth:`from_text` knows where in the file they are.
    """

    distribution_name: str
    """The ``[project]`` name as an installer compares names."""

    declared_version: str | None
    """The version the ``[project]`` table states; ``None`` when it states none."""

    dependencies: list[str]
    """The ``[project]`` dependencies as written."""

    optional_dependencies: dict[str, list[str]]
    """The ``[project.optional-dependencies]`` as written, by extra; empty without
    any."""

    version_attribute: str
    """The dotted path of the attribute setuptools reads the version from;
    empty when it reads it from elsewhere."""

    named_package_directories: dict[str, str]
    """The directory setuptools finds each package in, where ``package-dir``
    names the package."""

    default_package_directory: str | None
    """The directory setuptools finds every package not named in
    :attr:`named_package_directories` in; ``None`` without one."""

    find_search_directories: list[str] | None
    """The directories setuptools searches for packages; ``None`` when it does
    not search."""

    workspace_members: list[str]
    """The ``[tool.uv.workspace]`` members; empty without a workspace."""

    @classproperty
    def file_name(cls) -> str:
        """
        The name of the file that declares a Python project.
        """
        return "pyproject.toml"

    @classmethod
    def from_text(cls, *, text: str) -> Pyproject:
        """
        :param text: The content of a ``pyproject.toml``.
        :return: What the tools read of it.
        """
        document = tomllib.loads(text)
        project = document[PyprojectKey.PROJECT]
        tool = document.get(PyprojectKey.TOOL, {})
        setuptools = tool.get(PyprojectKey.SETUPTOOLS, {})
        package_directories = dict(setuptools.get(PyprojectKey.PACKAGE_DIRECTORY, {}))
        default_package_directory = package_directories.pop(
            PyprojectKey.ROOT_PACKAGE, None
        )
        packages = setuptools.get(PyprojectKey.PACKAGES, [])
        search = (
            packages.get(PyprojectKey.FIND, {}).get(PyprojectKey.WHERE, ["."])
            if isinstance(packages, dict)
            else None
        )
        return cls(
            distribution_name=canonicalize_name(project[PyprojectKey.NAME]),
            declared_version=project.get(PyprojectKey.VERSION),
            dependencies=project.get(PyprojectKey.DEPENDENCIES, []),
            optional_dependencies=project.get(PyprojectKey.OPTIONAL_DEPENDENCIES, {}),
            version_attribute=setuptools.get(PyprojectKey.DYNAMIC, {})
            .get(PyprojectKey.VERSION, {})
            .get(PyprojectKey.ATTRIBUTE, ""),
            named_package_directories=package_directories,
            default_package_directory=default_package_directory,
            find_search_directories=search,
            workspace_members=tool.get(PyprojectKey.UV, {})
            .get(PyprojectKey.WORKSPACE, {})
            .get(PyprojectKey.MEMBERS, []),
        )

    @classmethod
    def from_directory(cls, *, directory: Path) -> Pyproject:
        """
        :param directory: A directory holding a ``pyproject.toml``.
        :return: What the tools read of that file.
        """
        return cls.from_text(text=(directory / Pyproject.file_name).read_text())


# %% the configuration of krrood check


@dataclass(kw_only=True, frozen=True)
class CheckConfiguration:
    """
    The ``[tool.krrood.check]`` table of the ``pyproject.toml`` at a repository's root,
    which need not declare a ``[project]`` as :class:`Pyproject` does.
    """

    excluded_paths: tuple[re.Pattern[str], ...] = ()
    """
    The patterns found in the paths of the files left unchecked.
    """

    disabled_rule_names: tuple[str, ...] = ()
    """
    The rules not followed, as the table spells them: each qualified with its section,
    such as ``DocumentationRules.SHORT_PROSE``.
    """

    @classmethod
    def from_repository(cls, *, repository_root: Path) -> CheckConfiguration:
        """
        :param repository_root: The repository's root directory.
        :return: What it configures; nothing when it has no such table.
        :raises CheckSettingIsNoListOfTexts: If a setting holds anything but a list of
            texts.
        """
        path = repository_root / Pyproject.file_name
        if not path.is_file():
            return cls()
        table = (
            tomllib.loads(path.read_text())
            .get(PyprojectKey.TOOL, {})
            .get(PyprojectKey.KRROOD, {})
            .get(PyprojectKey.CHECK, {})
        )
        return cls(
            excluded_paths=tuple(
                re.compile(pattern)
                for pattern in cls.read_texts(table=table, key=PyprojectKey.EXCLUDE)
            ),
            disabled_rule_names=cls.read_texts(
                table=table, key=PyprojectKey.DISABLED_RULES
            ),
        )

    @staticmethod
    def read_texts(*, table: dict[str, Any], key: PyprojectKey) -> tuple[str, ...]:
        """
        :param table: The ``[tool.krrood.check]`` table.
        :param key: An optional setting in it.
        :return: The texts the setting lists; none when the table lacks it.
        :raises CheckSettingIsNoListOfTexts: If it holds anything else.
        """
        value = table.get(key, [])
        if not isinstance(value, list) or not all(
            isinstance(text, str) for text in value
        ):
            raise CheckSettingIsNoListOfTexts(setting=key, value=value)
        return tuple(value)
