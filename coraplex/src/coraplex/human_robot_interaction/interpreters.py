"""
How the robot understands a sentence it heard: interpreters turn the words a person said
into the value they mean.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum

from typing_extensions import Generic, TypeVar

from krrood.patterns.classproperty import classproperty
from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric

ContentT = TypeVar("ContentT")

# %% interpreting


@dataclass(kw_only=True)
class Interpreter(Generic[ContentT], SubClassSafeGeneric, ABC):
    """
    Turns the words of a sentence a person said into the value they mean, such as
    ``True`` for "yes, go ahead", or recognizes no meaning in them.

    Subclasses name the type of the value by binding the generic parameter, as in
    ``Interpreter[bool]``.
    """

    @abstractmethod
    def interpret(self, *, sentence: str) -> ContentT | None:
        """
        :param sentence: The words a person said, as the speech recognition recognized
            them.
        :return: The value the sentence means, ``None`` if this interpreter recognizes
            no meaning in it.
        """


# %% agreeing and refusing


class AgreeingWord(StrEnum):
    """
    Words with which a person agrees.
    """

    YES = "yes"
    YEAH = "yeah"
    YEP = "yep"
    SURE = "sure"
    OKAY = "okay"
    OK = "ok"


class RefusingWord(StrEnum):
    """
    Words with which a person refuses, which outweigh any :class:`AgreeingWord` in the
    same sentence.
    """

    NO = "no"
    NOPE = "nope"
    NOT = "not"
    DO_NOT = "don't"
    SORRY = "sorry"


@dataclass(kw_only=True)
class AgreementInterpreter(Interpreter[bool]):
    """
    Understands a sentence as agreeing (``True``) or refusing (``False``), by the
    :class:`AgreeingWord` and :class:`RefusingWord` it contains.
    """

    @classproperty
    def word_pattern(cls) -> re.Pattern[str]:
        """
        :return: What a single word of a sentence looks like, apostrophes included.
        """
        return re.compile(r"[\w']+")

    def interpret(self, *, sentence: str) -> bool | None:
        words = set(self.word_pattern.findall(sentence.casefold()))
        if words & set(RefusingWord):
            return False
        if words & set(AgreeingWord):
            return True
        return None
