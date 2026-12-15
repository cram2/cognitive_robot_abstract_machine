"""
Exceptions of the shelf generation experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from krrood.exceptions import DataclassException


@dataclass(kw_only=True)
class PathError(DataclassException):
    """
    Raised when a given path is either None or invalid.
    """

    path: Path | None

    def error_message(self) -> str:
        return f"Path {self.path} is invalid."

    def suggest_correction(self) -> str:
        return "Please provide a valid path."
