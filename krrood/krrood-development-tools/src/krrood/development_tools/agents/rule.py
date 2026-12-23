"""
The rules agents follow and the sections of ``AGENTS.md`` that list them.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import ModuleType

from typing_extensions import Any, Callable

from krrood.development_tools.agents.checker import CodeRuleChecker
from krrood.patterns.classproperty import classproperty
from krrood.utils import get_class_and_attribute_name

# %% code named by rules


@dataclass(kw_only=True, frozen=True)
class CodeReference:
    """
    A module, class or function a rule names, rendered as inline Markdown code, so the
    rule follows a rename of it.
    """

    target: ModuleType | type | Callable[..., Any]
    """
    The object the rule names.
    """

    public_module: ModuleType | None = None
    """
    The module the object is imported from, where that is not the module defining it.
    """

    @property
    def path(self) -> str:
        """
        The import path of the object, as inline code.
        """
        if isinstance(self.target, ModuleType):
            return f"`{self.target.__name__}`"
        module = self.public_module or self.target
        module_name = (
            module.__name__ if isinstance(module, ModuleType) else module.__module__
        )
        return f"`{module_name}.{self.target.__qualname__}`"

    @property
    def name(self) -> str:
        """
        The object's own name, as inline code.
        """
        return f"`{self.target.__name__}`"


# %% rules


@dataclass(frozen=True)
class AgentRule:
    """
    One rule agents follow, rendered as a Markdown list item.
    """

    statement: str
    """
    The rule itself.
    """

    details: tuple[str, ...] = ()
    """
    The points that spell the rule out, rendered as a nested list below it.
    """

    checker: CodeRuleChecker | None = None
    """
    The checker finding the code that breaks the rule; none for a rule no checker
    enforces.
    """


# %% instructions declared as classes


class ClassNamedDeclaration:
    """
    Agent instructions declared as a class whose name is its topic followed by
    :attr:`name_suffix`.
    """

    @classproperty
    def name_suffix(cls) -> str:
        """
        The word every such class name ends in, which is not part of the topic.
        """
        return ""

    @classproperty
    def topic_words(cls) -> list[str]:
        """
        The words of the topic as the class name spells them, an acronym such as ``CI``
        counting as one word.
        """
        return re.findall(
            r"[A-Z]+(?![a-z])|[A-Z][a-z0-9]*",
            cls.__name__.removesuffix(cls.name_suffix),
        )

    @classproperty
    def title(cls) -> str:
        """
        The words of the topic in sentence case, keeping acronyms in capitals.
        """
        first_word, *other_words = cls.topic_words
        return " ".join(
            [
                first_word,
                *(word if word.isupper() else word.lower() for word in other_words),
            ]
        )

    @classproperty
    def source_path(cls) -> Path:
        """
        The path of the module declaring the class, relative to the directory its top-
        level package or module lies in.
        """
        return Path(*cls.__module__.split(".")).with_suffix(".py")


# %% sections


class Section(AgentRule, ClassNamedDeclaration, Enum):
    """
    A section of ``AGENTS.md`` on one topic, whose members are the rules it lists.

    Its name is the topic followed by ``Rules``. A section nested under another
    overrides :attr:`parent` to return it.
    """

    @classproperty
    def name_suffix(cls) -> str:
        return "Rules"

    @property
    def qualified_name(self) -> str:
        """
        The rule's name after that of its section, such as
        ``DocumentationRules.SHORT_PROSE``.
        """
        return get_class_and_attribute_name(
            class_name=type(self).__qualname__, attribute_name=self.name
        )

    @classproperty
    def parent(cls) -> type[Section] | None:
        """
        The section this one is nested under; none for a top-level section.
        """
        return None

    @classproperty
    def subsections(cls) -> list[type[Section]]:
        """
        The sections nested directly under this one, in definition order.
        """
        return [
            section for section in Section.__subclasses__() if section.parent is cls
        ]

    @classproperty
    def descendants(cls) -> list[type[Section]]:
        """
        This section and every section nested under it, at any depth.
        """
        return [
            cls,
            *(
                descendant
                for subsection in cls.subsections
                for descendant in subsection.descendants
            ),
        ]

    @classproperty
    def checked_rules(cls) -> tuple[Section, ...]:
        """
        Every rule in this section and the sections nested under it that has a checker.
        """
        return tuple(
            rule
            for section in cls.descendants
            for rule in section
            if rule.checker is not None
        )

    @classmethod
    def enabled_rules(cls, *, disabled_rules: tuple[Section, ...]) -> list[Section]:
        """
        :param disabled_rules: The rules a repository does not follow.
        :return: The other rules of this section, without those of nested sections.
        """
        return [rule for rule in cls if rule not in disabled_rules]

    @classmethod
    def has_enabled_rules(cls, *, disabled_rules: tuple[Section, ...]) -> bool:
        """
        :param disabled_rules: The rules a repository does not follow.
        :return: Whether this section or one nested under it has any other rule.
        """
        return any(
            section.enabled_rules(disabled_rules=disabled_rules)
            for section in cls.descendants
        )

    @classproperty
    def depth(cls) -> int:
        """
        How deeply the section is nested, counting a top-level section as depth 1.
        """
        return 1 if cls.parent is None else cls.parent.depth + 1

    @classproperty
    def heading(cls) -> str:
        """
        The section's heading as a line of Markdown.
        """
        return f"{'#' * cls.depth} {cls.title}"
