"""
Tests for the cache of a pass over the layers: a memoized query stores what its cache
makes of the result.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import pytest
from typing_extensions import Any

from krrood.probabilistic_models.probabilistic_circuit.tensorized.query_cache import (
    QueryCache,
    QueryCacheKey,
    ReleasingQueryCache,
    memoized,
)

# %% mimics


@dataclass(kw_only=True)
class DoublingQueryCache(QueryCache):
    """
    A cache that stores twice the result of every query.
    """

    def stored_result(self, *, key: QueryCacheKey, result: Any) -> Any:
        """
        Twice the result, see :meth:`QueryCache.stored_result`.
        """
        return 2 * result


@dataclass(kw_only=True)
class FixedAnswer:
    """
    A layer with one memoized query that answers a fixed number.
    """

    answer_value: int = 21
    """
    What the query answers.
    """

    @memoized
    def answer(self, *, cache: QueryCache | None = None) -> int:
        """
        :param cache: The cache of the current pass.
        :return: :attr:`answer_value`.
        """
        return self.answer_value


@dataclass(kw_only=True, eq=False)
class CountingSum:
    """
    A layer whose query sums its own value and the answers of its child layers, and
    counts how often it was evaluated.
    """

    value: int
    """
    The layer's own value.
    """

    child_layers: list[CountingSum] = field(default_factory=list)
    """
    The layers it sums.
    """

    evaluations: int = 0
    """
    How often its query was evaluated.
    """

    @memoized
    def total(self, *, cache: QueryCache | None = None) -> int:
        """
        :param cache: The cache of the current pass.
        :return: :attr:`value` plus the totals of the child layers.
        """
        self.evaluations += 1
        return self.value + sum(
            child_layer.total(cache=cache) for child_layer in self.child_layers
        )

    def all_layers(self) -> list[CountingSum]:
        """
        :return: Every layer below and including this one, each once.
        """
        result = [self]
        for child_layer in self.child_layers:
            result.extend(
                layer for layer in child_layer.all_layers() if layer not in result
            )
        return result


@pytest.fixture
def shared_child_circuit() -> CountingSum:
    """
    :return: A root over two layers that share one child layer.
    """
    shared = CountingSum(value=1)
    return CountingSum(
        value=100,
        child_layers=[
            CountingSum(value=10, child_layers=[shared]),
            CountingSum(value=20, child_layers=[shared]),
        ],
    )


# %% stored results


def test_a_query_returns_and_caches_its_result_unchanged_by_default():
    """
    A plain cache stores the result itself.
    """
    layer = FixedAnswer()
    cache = QueryCache()

    assert layer.answer(cache=cache) == layer.answer_value
    assert cache.result_of(query=FixedAnswer.answer, layer=layer) == layer.answer_value


def test_a_query_returns_and_caches_what_its_cache_stores():
    """
    A cache that changes results changes what the query returns and what later calls in
    the same pass read.
    """
    layer = FixedAnswer()
    cache = DoublingQueryCache()

    assert layer.answer(cache=cache) == 2 * layer.answer_value
    assert layer.answer(cache=cache) == 2 * layer.answer_value


def test_the_key_of_a_query_names_the_query_and_the_layer():
    """
    The key a cache sees for a query of a layer is the one
    :meth:`QueryCacheKey.from_query` makes.
    """
    layer = FixedAnswer()
    keys = []

    @dataclass(kw_only=True)
    class RecordingQueryCache(QueryCache):
        """
        A cache that records the key of every stored result.
        """

        def stored_result(self, *, key: QueryCacheKey, result: Any) -> Any:
            keys.append(key)
            return result

    layer.answer(cache=RecordingQueryCache())

    assert keys == [QueryCacheKey.from_query(query=FixedAnswer.answer, layer=layer)]


# %% released results


def test_a_releasing_cache_keeps_no_result_after_the_pass(shared_child_circuit):
    """
    Once every parent of a layer has read its result, and the caller has read the
    root's, the cache holds no result.
    """
    cache = ReleasingQueryCache.from_root(root=shared_child_circuit)

    shared_child_circuit.total(cache=cache)

    assert cache.results == {}


def test_a_releasing_cache_evaluates_a_shared_layer_once(shared_child_circuit):
    """
    A layer read by several parents keeps its result until the last of them has read it,
    so it is evaluated once per pass and every parent reads the same total.
    """
    total = shared_child_circuit.total(cache=QueryCache())
    [shared] = shared_child_circuit.child_layers[0].child_layers
    shared.evaluations = 0

    released_total = shared_child_circuit.total(
        cache=ReleasingQueryCache.from_root(root=shared_child_circuit)
    )

    assert released_total == total
    assert shared.evaluations == 1
