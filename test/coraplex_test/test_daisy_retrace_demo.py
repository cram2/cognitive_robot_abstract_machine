"""
Tests for the DAiSy retrace demo, which lives outside any package and is loaded from its
folder.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

from semantic_digital_twin.robots.daisy import DAiSy

# %% the demo, loaded from its folder


@pytest.fixture(scope="module")
def demo() -> ModuleType:
    """
    The demo's ``demo`` module, its folder put on the path for the modules it imports.
    """
    folder = Path(__file__).parents[2] / "coraplex" / "demos" / "daisy_retrace_demo"
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(folder))
        specification = importlib.util.spec_from_file_location(
            "daisy_retrace_demo", folder / "demo.py"
        )
        module = importlib.util.module_from_spec(specification)
        patch.setitem(sys.modules, specification.name, module)
        specification.loader.exec_module(module)
    return module


# %% reporting what happened


def test_what_happened_is_unknown_before_the_demonstration_ran(
    demo: ModuleType,
) -> None:
    """
    Asking what happened before the plan was built is refused instead of failing on the
    missing plan.
    """
    demonstration = demo.RetraceDemonstration(used_robot=DAiSy)

    with pytest.raises(demo.DemonstrationNotRun):
        demonstration.print_what_happened()
