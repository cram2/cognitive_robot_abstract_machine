"""
References to code whose name alone tells the reader of a rule what is meant.
"""

from __future__ import annotations

from dataclasses import dataclass

from basstler.code_rules.rule import CodeReference


@dataclass(kw_only=True, frozen=True)
class NamedCodeReference(CodeReference):
    """
    A reference that also renders the bare name of its target.

    :class:`CodeReference` renders only the import path, such as ``enum.Enum``. A rule
    uses :attr:`name`, such as ``Enum``, for code its readers know without the path.
    """

    @property
    def name(self) -> str:
        """
        The object's own name, as inline code.
        """
        return f"`{self.target.__name__}`"
