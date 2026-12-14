"""
Tests of the USD parser in an environment without usd-core.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

# %% type hints without pxr


def test_usd_parser_type_hints_resolve_without_pxr():
    script = Path(__file__).with_name("usd_parser_type_hints_without_pxr.py")

    result = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True
    )

    assert result.returncode == 0, result.stderr
