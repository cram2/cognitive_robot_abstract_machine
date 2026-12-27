"""
Code that krrood's rules name by its own name instead of its import path.
"""

from __future__ import annotations

from dataclasses import dataclass

from basstler.code_rules.rule import CodeReference


@dataclass(kw_only=True, frozen=True)
class NamedCodeReference(CodeReference):
    """
    A module, class or function a rule can name without the module holding it.
    """

    @property
    def name(self) -> str:
        """
        The object's own name, as inline code.
        """
        return f"`{self.target.__name__}`"
