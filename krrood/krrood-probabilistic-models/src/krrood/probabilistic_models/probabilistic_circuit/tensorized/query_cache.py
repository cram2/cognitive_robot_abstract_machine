"""
The results of the queries one pass over the layers of a circuit has evaluated, which
the memoized queries of the layers read and store.
"""

from __future__ import annotations

# %% imports
import functools
from dataclasses import dataclass, field

from typing_extensions import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
        Layer,
    )

# %% cache


@dataclass(frozen=True, kw_only=True)
class QueryCacheKey:
    """
    Which query, evaluated for which layer, an entry of a :class:`QueryCache` is the
    result of.
    """

    query: Callable
    """
    The method that evaluated the query.
    """

    layer_id: int
    """
    The :func:`id` of the layer it was evaluated for.

    Layers are keyed by identity rather than by value: a pass has to evaluate a layer
    that is the child of several parents once, and two layers that happen to hold equal
    parameters are still two layers with two results.
    """

    @classmethod
    def from_query(cls, *, query: Callable, layer: Any) -> QueryCacheKey:
        """
        :param query: A memoized query of a layer type.
        :param layer: A layer the query is evaluated for.
        :return: The key of the result of the query for the layer.
        """
        return cls(query=query.__wrapped__, layer_id=id(layer))


@dataclass(kw_only=True)
class QueryCache:
    """
    The results one pass over the layers has computed so far.

    Layers form a directed acyclic graph, not a tree: a layer that is the child of
    several parents must only be evaluated once per pass. Every method that walks the
    graph takes this cache as a ``cache`` keyword argument and hands it down to the
    calls it makes on its own children; the top level caller may omit it and gets a
    fresh one.
    """

    results: dict[QueryCacheKey, Any] = field(default_factory=dict)
    """
    The result of every query evaluated so far, per layer.
    """

    def result_of(self, *, query: Callable, layer: Any) -> Any:
        """
        :param query: A memoized query of a layer type, such as
            :meth:`~krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.product_layer.ProductLayer.marginal`.
        :param layer: A layer the query was evaluated for in this pass.
        :return: What the query returned for the layer.
        """
        return self.results[QueryCacheKey.from_query(query=query, layer=layer)]

    known_rows: dict[int, Any] = field(default_factory=dict)
    """
    Whether the value of every node of a layer is known in every row, by the :func:`id`
    of the layer, for the layers that integrated an unknown value out in this pass.
    """

    @property
    def reads_known_rows(self) -> bool:
        """
        :return: Whether this pass reads :attr:`known_rows`; a layer may leave out
            recording them in a pass that does not.
        """
        return False

    def record_known_rows(self, *, layer: Any, known: Any) -> None:
        """
        :param layer: A layer evaluated in this pass.
        :param known: Whether the value of every node of the layer is known in every
            row, shape (#events, 1) or (#events, #nodes).
        """
        self.known_rows[id(layer)] = known

    def read_result(self, *, key: QueryCacheKey) -> Any:
        """
        :param key: Which query, evaluated for which layer in this pass, is read.
        :return: Its result, kept for every later read.
        """
        return self.results[key]

    def stored_result(self, *, key: QueryCacheKey, result: Any) -> Any:
        """
        :param key: Which query, evaluated for which layer, gave the result.
        :param result: What the query computed.
        :return: What the pass stores and returns as the result, the result itself; a
            cache that changes results on their way up the circuit overrides it and
            :meth:`changes_result`.
        """
        return result

    def changes_result(self, *, key: QueryCacheKey) -> bool:
        """
        :param key: A query and the layer it is evaluated for.
        :return: Whether :meth:`stored_result` changes the result, so that a parent
            layer has to read it rather than what it is computed from.
        """
        return False


@dataclass(kw_only=True)
class ReleasingQueryCache(QueryCache):
    """
    The results of a pass in which a layer's result is read only by its parent layers,
    each once: a result is dropped once every parent of its layer has read it, so that
    a pass holds only the results its remaining layers still need.

    .. warning::
        A result read after the pass, or by a layer that is not its parent, is computed
        again.
    """

    parents: dict[int, int]
    """
    The number of parent layers of every layer of the circuit, by the :func:`id` of the
    layer.
    """

    reads: dict[QueryCacheKey, int] = field(default_factory=dict)
    """
    How often every kept result was read so far.
    """

    @classmethod
    def from_root(cls, *, root: Layer) -> ReleasingQueryCache:
        """
        :param root: The root layer of the circuit the pass evaluates.
        :return: An empty cache that counts the parents of every layer of the circuit.
        """
        parents: dict[int, int] = {}
        for layer in root.all_layers():
            for child_layer in layer.child_layers:
                parents[id(child_layer)] = parents.get(id(child_layer), 0) + 1
        return cls(parents=parents)

    def read_result(self, *, key: QueryCacheKey) -> Any:
        """
        :meth:`QueryCache.read_result`, which drops the result once every parent of its
        layer, or the caller of the root, has read it.
        """
        result = self.results[key]
        self.reads[key] = self.reads.get(key, 0) + 1
        if self.reads[key] >= max(self.parents.get(key.layer_id, 0), 1):
            del self.results[key]
            del self.reads[key]
        return result


# %% memoized queries


def memoized(method: Callable) -> Callable:
    """
    Memoize a query of a layer by the method and the identity of the layer.

    :param method: The method that evaluates the query.
    :return: The memoized method.
    """

    @functools.wraps(method)
    def wrapper(
        self: Any, *args: Any, cache: QueryCache | None = None, **kwargs: Any
    ) -> Any:
        """
        :return: The result of the query for this layer in the pass of the cache,
            evaluated once per pass.
        """
        if cache is None:
            cache = QueryCache()
        key = QueryCacheKey(query=method, layer_id=id(self))
        if key not in cache.results:
            cache.results[key] = cache.stored_result(
                key=key, result=method(self, *args, cache=cache, **kwargs)
            )
        return cache.read_result(key=key)

    return wrapper
