"""
The classes the package defines itself.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(kw_only=True)
class Shelf:
    """
    A class the package defines.
    """

    height: float
    """
    The height of the shelf.
    """
