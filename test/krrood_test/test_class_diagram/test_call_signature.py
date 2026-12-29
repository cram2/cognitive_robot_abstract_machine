"""
Reading which parameters a call passes its arguments to.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from typing_extensions import Any, Callable

from krrood.class_diagrams.call_arguments import CallArguments
from krrood.class_diagrams.call_signature import CallSignature
from krrood.class_diagrams.exceptions import ArgumentsPassableOnlyByPosition
from krrood.patterns.called_positionally import called_positionally

# %% mimic callees


def scale(value: float, factor: float = 2.0, *, offset: float = 0.0) -> float:
    return value * factor + offset


def scale_by_options(value: float, **options: float) -> float:
    return value * options["factor"]


def scale_by_position(value: float, /, factor: float = 2.0) -> float:
    return value * factor


def scale_all(*values: float) -> list[float]:
    return [value * 2.0 for value in values]


@dataclass(kw_only=True)
class Scaler:
    """
    A mutable dataclass, so neither it nor its bound methods can be hashed.
    """

    factor: float = 2.0

    @called_positionally
    def scale(self, value: float) -> float:
        return value * self.factor


# %% finding the signature of a callee


def test_a_callee_has_one_signature():
    assert CallSignature.from_callable(callee=scale) is CallSignature.from_callable(
        callee=scale
    )


def test_a_callee_that_cannot_be_hashed_has_a_signature():
    signature = CallSignature.from_callable(callee=Scaler().scale)

    assert signature.bind_by_name(arguments=CallArguments(positional=(3.0,))) == {
        "value": 3.0
    }


# %% binding arguments


def test_a_call_binds_the_same_however_its_arguments_are_passed():
    signature = CallSignature.from_callable(callee=scale)

    assert signature.bind(
        arguments=CallArguments(positional=(3.0, 4.0))
    ) == signature.bind(arguments=CallArguments(keyword={"factor": 4.0, "value": 3.0}))


def test_a_default_that_was_left_out_binds_as_if_it_was_passed():
    signature = CallSignature.from_callable(callee=scale)

    assert signature.bind(arguments=CallArguments(positional=(3.0,))) == signature.bind(
        arguments=CallArguments(positional=(3.0, 2.0), keyword={"offset": 0.0})
    )


def test_arguments_that_fit_no_parameter_are_refused():
    with pytest.raises(TypeError):
        CallSignature.from_callable(callee=scale).bind(
            arguments=CallArguments(positional=(1.0, 2.0, 3.0))
        )


# %% passing every argument by name


def test_each_passed_argument_is_named_by_the_parameter_that_receives_it():
    passed_by_name = CallSignature.from_callable(callee=scale).bind_by_name(
        arguments=CallArguments(positional=(3.0,), keyword={"offset": 1.0})
    )

    assert passed_by_name == {"value": 3.0, "offset": 1.0}


def test_the_arguments_passed_by_name_make_the_same_call():
    passed_by_name = CallSignature.from_callable(callee=scale).bind_by_name(
        arguments=CallArguments(positional=(3.0, 4.0), keyword={"offset": 1.0})
    )

    assert scale(**passed_by_name) == scale(3.0, 4.0, offset=1.0)


def test_a_class_is_called_without_self():
    passed_by_name = CallSignature.from_callable(callee=Scaler).bind_by_name(
        arguments=CallArguments(keyword={"factor": 3.0})
    )

    assert passed_by_name == {"factor": 3.0}


def test_a_method_read_from_its_class_is_called_with_self():
    scaler = Scaler()

    passed_by_name = CallSignature.from_callable(callee=Scaler.scale).bind_by_name(
        arguments=CallArguments(positional=(scaler, 3.0))
    )

    assert passed_by_name == {"self": scaler, "value": 3.0}


def test_a_method_read_from_its_class_can_take_self_by_name():
    scaler = Scaler()

    bound = CallSignature.from_callable(callee=Scaler.scale).bind(
        arguments=CallArguments(keyword={"self": scaler, "value": 3.0})
    )

    assert bound == CallArguments(positional=(scaler, 3.0))


def test_arbitrary_keywords_keep_their_own_names():
    passed_by_name = CallSignature.from_callable(callee=scale_by_options).bind_by_name(
        arguments=CallArguments(positional=(3.0,), keyword={"factor": 4.0})
    )

    assert passed_by_name == {"value": 3.0, "factor": 4.0}


@pytest.mark.parametrize("callee", [scale_by_position, scale_all])
def test_an_argument_passable_only_by_position_cannot_be_named(
    callee: Callable[..., Any],
):
    with pytest.raises(ArgumentsPassableOnlyByPosition):
        CallSignature.from_callable(callee=callee).bind_by_name(
            arguments=CallArguments(positional=(3.0,))
        )


# %% parameters passed by name


def parameter_names_passed_by_name(*, callee: Callable[..., Any]) -> list[str]:
    """
    :param callee: A function, method or class.
    :return: The names of the parameters it takes by name.
    """
    return [
        parameter.name
        for parameter in CallSignature.from_callable(
            callee=callee
        ).parameters_passed_by_name
    ]


def test_a_parameter_is_passed_by_its_name():
    assert "offset" in parameter_names_passed_by_name(callee=scale)


def test_a_parameter_passable_only_by_position_is_not_passed_by_name():
    assert "value" not in parameter_names_passed_by_name(callee=scale_by_position)


def test_arbitrary_keywords_are_taken_only_with_a_keyword_collecting_parameter():
    assert CallSignature.from_callable(callee=scale_by_options).takes_arbitrary_keywords
    assert not CallSignature.from_callable(callee=scale).takes_arbitrary_keywords
