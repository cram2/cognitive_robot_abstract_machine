"""
A module declaring constants at module level in every way the check reports.
"""

from __future__ import annotations

import sys

RETRY_LIMIT = 3

_NAMES: tuple[str, ...] = (
    "first",
    "second",
)

LOWEST, HIGHEST = 0, 9

if sys.platform == "win32":
    LINE_END = "\r\n"
else:
    LINE_END = "\n"
