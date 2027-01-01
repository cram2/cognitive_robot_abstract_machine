"""
Declarations named by their class, such as a skill or an issue form.
"""

from __future__ import annotations

from pathlib import Path

from basstler.class_name import ClassNameWords
from krrood.patterns.classproperty import classproperty


class ClassNamedDeclaration:
    """
    Something declared as a class whose name is its topic followed by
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
        return ClassNameWords.split(name=cls.__name__.removesuffix(cls.name_suffix))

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
