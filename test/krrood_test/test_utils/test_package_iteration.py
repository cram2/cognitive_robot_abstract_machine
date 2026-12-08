"""
Tests finding the classes a module or a package defines.
"""

from __future__ import annotations

import importlib
import shutil
import sys
from pathlib import Path

import pytest

import krrood.entity_query_language
from krrood.class_diagrams.utils import (
    GeneratedModuleName,
    classes_of_module,
    classes_of_package,
)

from ..dataset import package_with_generated_interface
from ..dataset.package_with_generated_interface.domain import Shelf


def test_classes_of_package():
    classes = classes_of_package(krrood.entity_query_language)
    assert len(classes) > 50


def test_classes_of_package_with_plain_module():
    """
    classes_of_package should handle a plain module (no __path__) gracefully.
    """
    import krrood.exceptions

    assert not hasattr(krrood.exceptions, "__path__")
    result = classes_of_package(krrood.exceptions)
    expected = classes_of_module(krrood.exceptions)
    assert result == expected


# %% generated modules


def test_classes_of_package_leaves_a_generated_orm_interface_unimported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A generated ORM interface defines no class of the package, and importing it would
    register its mappers.
    """
    source = Path(package_with_generated_interface.__file__).parent
    package = tmp_path / "copied_package_with_generated_interface"
    shutil.copytree(source, package)
    shutil.move(
        package / "orm" / "generated_interface_source.py",
        package / "orm" / f"{GeneratedModuleName.ORM_INTERFACE}.py",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    copied_package = importlib.import_module(package.name)
    interface_module_name = f"{package.name}.orm.{GeneratedModuleName.ORM_INTERFACE}"

    class_names = {clazz.__name__ for clazz in classes_of_package(copied_package)}

    assert class_names == {Shelf.__name__}
    assert interface_module_name not in sys.modules
