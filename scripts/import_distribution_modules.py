"""
Import every module a plain install of one distribution loads from where it is
installed, so a module that needs a distribution it does not declare fails where only
its declared dependencies are.

A distribution that declares a core boundary loads only its core.
"""

from __future__ import annotations

import argparse
import importlib
import sys
import tomllib
from pathlib import Path


def core_packages(*, source_directory: Path) -> list[str] | None:
    """
    :param source_directory: The ``src`` directory of a distribution.
    :return: The packages and modules of the core its ``pyproject.toml`` declares in
        ``[tool.basstler.core-boundary]``, or none if it declares no core.
    """
    declaration = tomllib.loads(
        (source_directory.parent / "pyproject.toml").read_text(encoding="utf-8")
    )
    return (
        declaration.get("tool", {})
        .get("basstler", {})
        .get("core-boundary", {})
        .get("core")
    )


def module_names(*, source_directory: Path) -> list[str]:
    """
    :param source_directory: The ``src`` directory of a distribution.
    :return: The dotted name of every module below it that a plain install loads: every
        one, or those of its core if the distribution declares one.
    """
    core = core_packages(source_directory=source_directory)
    names = []
    for path in sorted(source_directory.rglob("*.py")):
        parts = path.relative_to(source_directory).with_suffix("").parts
        if parts[-1] == "__init__":
            parts = parts[:-1]
        name = ".".join(parts)
        if core is None or any(
            name == package or name.startswith(f"{package}.") for package in core
        ):
            names.append(name)
    return names


def main() -> None:
    """
    Import the modules of the distribution whose ``src`` directory is given.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source_directory", type=Path, help="The src directory of the distribution."
    )
    source_directory = parser.parse_args().source_directory.resolve()
    for name in module_names(source_directory=source_directory):
        module = importlib.import_module(name)
        if source_directory in Path(module.__file__).resolve().parents:
            print(f"{name} was imported from the checkout, not the install")
            sys.exit(1)
        print(f"imported {name}")


if __name__ == "__main__":
    main()
