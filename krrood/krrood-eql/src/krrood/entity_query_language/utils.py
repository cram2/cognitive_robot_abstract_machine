"""
Utilities for hashing, rendering, and general helpers used by the symbolic query engine.
"""

from __future__ import annotations

import itertools
import re

from typing_extensions import (
    Any,
    TypeVar,
    Callable,
    Iterator,
    Union,
    Type,
    TYPE_CHECKING,
    Hashable,
    Iterable,
)

if TYPE_CHECKING:
    from krrood.entity_query_language.core.base_expressions import (
        OperationResult,
        SymbolicExpression,
    )


class IDGenerator:
    """
    A class that generates incrementing, unique IDs and caches them for every object
    this is called on.
    """

    _counter = 0
    """
    The counter of the unique IDs.
    """

    def __call__(self, obj: Any) -> int:
        """
        Creates a unique ID and caches it for every object this is called on.

        :param obj: The object to generate a unique ID for, must be hashable.
        :return: The unique ID.
        """
        self._counter += 1
        return self._counter


def generate_combinations(
    generators_dict: dict[str, Iterable[Any]],
) -> Iterator[dict[str, Any]]:
    """
    Yield all combinations of generator values as keyword-argument dictionaries.

    :param generators_dict: A mapping of names to iterables of candidate values.
    :return: An iterator of dictionaries, each mapping names to one combination of
        values.
    """
    for combination in itertools.product(*generators_dict.values()):
        yield dict(zip(generators_dict.keys(), combination))


def make_list(value: Any) -> list:
    """
    Make a list from a value.

    :param value: The value to make a list from.
    :return: A list wrapping the value, or a one-element list if not iterable.
    """
    return list(value) if is_iterable(value) else [value]


def is_iterable(obj: Any) -> bool:
    """
    Check if an object is iterable.

    :param obj: The object to check.
    :return:``True`` if the object is a non-string, non-type iterable, ``False``
        otherwise.
    """
    return callable(getattr(obj, "__iter__", None)) and not isinstance(
        obj, (str, type, bytes, bytearray)
    )


def make_tuple(value: Any) -> Any:
    """
    Make a tuple from a value.

    :param value: The value to make a tuple from.
    :return: A tuple wrapping the value, or a one-element tuple if not iterable.
    """
    return tuple(value) if is_iterable(value) else (value,)


def make_set(value: Any) -> set:
    """
    Make a set from a value.

    :param value: The value to make a set from.
    :return: A set wrapping the value, or a one-element set if not iterable.
    """
    return set(value) if is_iterable(value) else {value}


def cartesian_product_while_passing_the_bindings_around(
    expressions: Iterable[SymbolicExpression],
    sources: OperationResult | None,
    *,
    includes_undecided: bool = False,
) -> Iterator[OperationResult]:
    """
    Evaluate the symbolic expressions by generating combinations of values from their
    evaluation generators while passing the bindings from the previous evaluated
    generator to the next.

    :param expressions: The symbolic expressions to evaluate.
    :param sources: The current OperationResult carrying bindings, or None.
    :param includes_undecided: Whether to include an undecided result wherever an
        expression is undecided. The expressions after it are not evaluated then.
    :return: An Iterable of Bindings for each combination of values.
    """

    def _make_stage(
        inner_expression: SymbolicExpression,
    ) -> Callable[[OperationResult | None], Iterator[OperationResult]]:
        """
        Create a new evaluation stage for the given expression that combines the
        bindings from the previous stage with the current evaluation result.

        A stage is a function that takes a previous result and returns an iterator of
        results.
        """

        def stage(prev: OperationResult | None) -> Iterator[OperationResult]:
            """
            Evaluate the inner expression and combine its bindings with the previous
            stage's bindings.
            """
            for result in inner_expression._evaluate_(
                sources=prev, includes_undecided=includes_undecided
            ):
                if prev is not None:
                    result.update(other=prev)
                yield result

        return stage

    expression_evaluation_generators = [
        _make_stage(expression) for expression in expressions
    ]

    yield from chain_stages(expression_evaluation_generators, sources)


T = TypeVar("T")


def chain_stages(
    stages: list[Callable[[OperationResult | None], Iterator[OperationResult]]],
    initial: OperationResult | None,
) -> Iterator[OperationResult]:
    """
    Chains a sequence of stages into a single pipeline.

    The result of each stage is passed to the next one. An undecided result skips the
    stages after it.

    :param stages: A list of stages where each stage is a callable that accepts a
        Binding and produces an iterator of Bindings.
    :param initial: The initial binding to start the computation with.
    :return: An iterator over the bindings resulting from applying all stages in
        sequence.
    """

    def evaluate_next_stage_or_yield(
        stage_index: int, current_result: OperationResult | None
    ) -> Iterator[OperationResult]:
        """
        Recursively evaluates the next stage or yields the current binding if all stages
        are done.

        :param stage_index: The index of the current stage.
        :param current_result: The current binding to be processed.
        """
        if stage_index == len(stages):
            yield current_result
            return
        for next_result in stages[stage_index](current_result):
            if not next_result.is_decided:
                yield next_result
                continue
            yield from evaluate_next_stage_or_yield(stage_index + 1, next_result)

    yield from evaluate_next_stage_or_yield(0, initial)


def camel_case_to_words(name: str) -> str:
    """
    Convert a CamelCase class name to space-separated lowercase words.

    :param name: CamelCase identifier string.
    :return: Space-separated lowercase words.

    Examples::

        camel_case_to_words("HasRole")     # → "has role"
        camel_case_to_words("IsReachable") # → "is reachable"
    """
    return re.sub(r"([A-Z])", r" \1", name).strip().lower()
