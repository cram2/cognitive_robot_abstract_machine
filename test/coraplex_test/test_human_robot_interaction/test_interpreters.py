"""
Tests for the interpreters that turn a heard sentence into content.
"""

from __future__ import annotations

import pytest

from coraplex.human_robot_interaction.interpreters import (
    AgreeingWord,
    AgreementInterpreter,
    RefusingWord,
)

# %% agreeing and refusing


@pytest.mark.parametrize("word", list(AgreeingWord))
def test_a_sentence_with_an_agreeing_word_agrees(word: AgreeingWord) -> None:
    assert (
        AgreementInterpreter().interpret(sentence=f"{word.upper()}, go ahead.") is True
    )


@pytest.mark.parametrize("word", list(RefusingWord))
def test_a_sentence_with_a_refusing_word_refuses(word: RefusingWord) -> None:
    assert AgreementInterpreter().interpret(sentence=f"Well, {word}.") is False


def test_a_refusing_word_outweighs_an_agreeing_word() -> None:
    sentence = f"{AgreeingWord.YES}, but {RefusingWord.NOT} now"
    assert AgreementInterpreter().interpret(sentence=sentence) is False


def test_a_sentence_without_either_word_is_not_understood() -> None:
    assert AgreementInterpreter().interpret(sentence="Which floor do you mean?") is None


def test_a_word_containing_an_agreeing_word_is_not_taken_for_it() -> None:
    assert (
        AgreementInterpreter().interpret(sentence=f"{AgreeingWord.YES}terday") is None
    )
