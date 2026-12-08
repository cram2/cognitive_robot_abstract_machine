"""
The laboratory asset bundle used by the bridge's laboratory tests: the small bundle the
cramera laboratory plugin ships, so these tests run where that plugin is installed.
"""

from __future__ import annotations

import importlib.util
from importlib.resources import files
from pathlib import Path

import pytest

LABORATORY_PLUGIN = "cramera_laboratory"
"""
The cramera plugin whose package holds the bundle.
"""

BUNDLE = Path("resources") / "aicor_medical_lab"
"""
The bundle, relative to the plugin's package.
"""


@pytest.fixture(scope="module")
def laboratory_bundle() -> Path:
    """
    :return: The small laboratory bundle of the installed laboratory plugin; the test is
        skipped where the plugin is not installed.
    """
    if importlib.util.find_spec(LABORATORY_PLUGIN) is None:
        pytest.skip(f"{LABORATORY_PLUGIN} is not installed, so its bundle is missing")
    return Path(str(files(LABORATORY_PLUGIN).joinpath(*BUNDLE.parts)))
