"""
Caches of the results of function calls, kept per key or per receiver of the call.
"""

from __future__ import annotations

import logging
import threading
import weakref
from copy import deepcopy
from dataclasses import dataclass, field, is_dataclass
from functools import partial, wraps

from typing_extensions import Any, Callable, ClassVar, TypeVar

from krrood.patterns.classproperty import classproperty
from krrood.patterns.exceptions import UnmemoizableOwnerError

logger = logging.getLogger(__name__)

_Key = TypeVar("_Key")
_Value = TypeVar("_Value")

_MISSING = object()
"""
Sentinel distinguishing a cache miss from a cached ``None``/falsy value.
"""

# %% caching keyed on a weakly held key


def weak_key_cache(
    function: Callable[[_Key], _Value],
) -> Callable[[_Key], _Value]:
    """
    Memoize a single-argument function whose argument is a weak-referenceable key (e.g.
    a class).

    The cache holds the key *weakly*, so an entry is evicted as soon as the key is no longer
    referenced elsewhere. Unlike :func:`functools.lru_cache` (which keeps a strong reference to every
    key for the process lifetime), this does not pin transient keys — most importantly the
    dynamically created classes a long-running test session produces — so memory does not grow
    without bound.

    .. note::
        The key must be weak-referenceable (classes are; plain ``tuple``/``int`` are not). The cached
        value is returned as-is (no copy).

    :param function: A one-argument function keyed on a weak-referenceable value.
    :return: The memoized function, with a ``cache_clear`` attribute.
    """
    cache: weakref.WeakKeyDictionary[_Key, _Value] = weakref.WeakKeyDictionary()

    @wraps(function)
    def wrapper(key: _Key) -> _Value:
        cached = cache.get(key, _MISSING)
        if cached is not _MISSING:
            return cached
        result = function(key)
        cache[key] = result
        return result

    wrapper.cache_clear = cache.clear
    return wrapper


# %% per-owner memoization

TCallable = TypeVar("TCallable", bound=Callable[..., Any])


MemoizationKey = tuple[Any, ...]
"""
Identifies one memoized call within the cache of a single owner: the undecorated
function, the positional arguments without the owner and, if there are any, the keyword
arguments as a set of name-value pairs.
"""


@dataclass(kw_only=True)
class MemoizationCache:
    """
    The memoized results of one owner.

    An owner keeps its cache as an attribute of its own, never one inherited from its
    class. The cache copies and pickles as an empty one, so memoizing a call does not
    stop an owner from being copied.
    """

    registration_lock: ClassVar[threading.Lock] = threading.Lock()
    """
    Serialises the creation of an owner's cache, so two threads racing to memoize a call
    on the same owner cannot end up with a cache each.
    """

    results: dict[MemoizationKey, Any] = field(default_factory=dict)
    """
    The result of every memoized call made on the owner so far.

    A result enters it only once it is complete, and :meth:`clear` replaces the table
    instead of emptying it, so it can be read without a lock.
    """

    computation_locks: dict[MemoizationKey, threading.RLock] = field(
        default_factory=dict
    )
    """
    The lock of every call whose result is being computed, held by the thread computing
    it.

    Reentrant so a memoized call that re-enters itself fails with a recursion error
    rather than silently deadlocking on its own frame.
    """

    tables_lock: threading.Lock = field(default_factory=threading.Lock)
    """
    Keeps :attr:`results` and :attr:`computation_locks` replaced and read together, and
    :attr:`size_was_reported` read and set by one thread at a time.

    Never held while a memoized call runs, so unrelated keys do not wait for each other.
    """

    unexpected_size: int = 10_000
    """
    The number of results at which the cache logs a warning, because a cache this large
    usually holds calls that are never repeated.
    """

    size_was_reported: bool = False
    """
    Whether the cache was reported to have reached :attr:`unexpected_size`.
    """

    @classproperty
    def attribute_name(cls) -> str:
        """
        The attribute an owner keeps its cache under.

        Spelled as a dunder because a parametrized generic forwards the assignment of
        every other name to the class it parametrizes, which would make all of its
        parametrizations share one cache.
        """
        return "__memoization_cache__"

    @classmethod
    def find_or_create(cls, *, owner: Any, function_name: str) -> MemoizationCache:
        """
        Returns the owner's cache, creating it on first use.

        :param owner: The receiver of the memoized call.
        :param function_name: The name of the memoized function, for error reporting.
        :raises UnmemoizableOwnerError: If the owner cannot hold a cache.
        """
        cache = cls.existing_for(owner=owner)
        if cache is not None:
            return cache
        if not cls.can_own_a_cache(owner=owner):
            raise UnmemoizableOwnerError(owner=owner, function_name=function_name)
        with cls.registration_lock:
            cache = cls.existing_for(owner=owner)
            if cache is None:
                cache = cls()
                cls.attach(owner=owner, cache=cache)
            return cache

    @classmethod
    def attach(cls, *, owner: Any, cache: MemoizationCache) -> None:
        """
        Give the owner the cache as an attribute of its own, also where the owner is a
        frozen dataclass, which refuses assignments to its fields but holds a cache that
        is none of them.

        :param owner: The receiver of a memoized call, which has no cache yet.
        :param cache: The cache the owner keeps from now on.
        """
        if (
            is_dataclass(owner)
            and not isinstance(owner, type)
            and owner.__dataclass_params__.frozen
        ):
            object.__setattr__(owner, cls.attribute_name, cache)
            return
        setattr(owner, cls.attribute_name, cache)

    @classmethod
    def existing_for(cls, *, owner: Any) -> MemoizationCache | None:
        """
        Looks up an owner's own cache, ignoring the cache of its class or of any class
        it inherits from.

        :param owner: The object to look up the cache of.
        :return: The owner's cache, or None if it has never memoized a call.
        """
        if not cls.can_own_a_cache(owner=owner):
            return None
        return vars(owner).get(cls.attribute_name)

    @classmethod
    def can_own_a_cache(cls, *, owner: Any) -> bool:
        """
        :param owner: The receiver of a memoized call.
        :return: Whether the owner can store attributes of its own.
        """
        return type(owner).__dictoffset__ != 0

    def resolve(self, *, key: MemoizationKey, computation: Callable[[], Any]) -> Any:
        """
        Return the result of one call, running the computation if no other thread has
        completed it.

        A result whose computation :meth:`clear` overtakes is returned, but not kept.

        :param key: The call to look up.
        :param computation: The call that produces the result on the first request.
        """
        with self.tables_lock:
            results = self.results
            computation_locks = self.computation_locks
            computation_lock = computation_locks.setdefault(key, threading.RLock())
        with computation_lock:
            result = results.get(key, _MISSING)
            if result is _MISSING:
                result = computation()
                results[key] = result
                self._report_unexpected_size(size=len(results), key=key)
        # whoever takes a new lock for this key from now on finds the result
        computation_locks.pop(key, None)
        return result

    def _report_unexpected_size(self, *, size: int, key: MemoizationKey) -> None:
        """
        Log a warning the first time the cache holds :attr:`unexpected_size` results.

        :param size: The number of results the cache holds.
        :param key: The call whose result was added last.
        """
        if size < self.unexpected_size:
            return
        with self.tables_lock:
            if self.size_was_reported:
                return
            self.size_was_reported = True
        function = key[0]
        logger.warning(
            f"A memoization cache holds {size} results, the last one of "
            f"{function.__module__}.{function.__qualname__}. It keeps them and their "
            f"arguments until it is cleared; check that the memoized calls repeat."
        )

    def clear(self) -> None:
        """
        Forget every memoized result.

        A computation that is still running does not add its result to the cleared
        cache.
        """
        with self.tables_lock:
            self.results = {}
            self.computation_locks = {}

    def __len__(self) -> int:
        """
        :return: The number of calls whose result the owner has cached.
        """
        return len(self.results)

    def __deepcopy__(self, memo: dict[int, Any]) -> MemoizationCache:
        """
        Returns an empty cache, so a copy of an owner starts out with nothing cached
        instead of inheriting results computed for the original.
        """
        return MemoizationCache()

    def __reduce__(self) -> tuple[Callable[[], MemoizationCache], tuple[()]]:
        """
        Pickles as an empty cache, since a lock cannot be pickled and cached results do
        not survive the owner they were computed for.
        """
        return MemoizationCache, ()


@dataclass(kw_only=True)
class CopiedValue:
    """
    A value that is only handed out as copies, made by one thread at a time.
    """

    value: Any
    """
    The value that is copied.
    """

    lock: threading.RLock = field(default_factory=threading.RLock)
    """
    Held by the thread that copies the value.

    Reentrant so copying a value whose copy needs the value itself does not deadlock.
    """

    def create_copy(self) -> Any:
        """
        :return: An independent copy of the value.
        """
        with self.lock:
            return deepcopy(self.value)


def memoize(function: TCallable) -> TCallable:
    """
    Caches the return value of a function call for the owner it was called on.

    Thread-safe: each cached result is computed once, however many threads ask for it at
    the same time, and results of different calls are computed independently.
    """
    # Every cached call runs the wrapper, so it calls no Python function on a hit.
    attribute_name = MemoizationCache.attribute_name

    @wraps(function)
    def wrapper(owner: Any, *arguments: Any, **keyword_arguments: Any) -> Any:
        """
        The result of ``function`` for ``owner`` and these arguments, computed on the
        first such call and taken from the owner's cache afterwards.
        """
        key = (
            (function, arguments, frozenset(keyword_arguments.items()))
            if keyword_arguments
            else (function, arguments)
        )
        cache = (
            owner.__dict__.get(attribute_name)
            if type(owner).__dictoffset__ != 0
            else None
        )
        if cache is None:
            cache = MemoizationCache.find_or_create(
                owner=owner, function_name=function.__name__
            )
        result = cache.results.get(key, _MISSING)
        if result is not _MISSING:
            return result
        return cache.resolve(
            key=key,
            computation=partial(function, owner, *arguments, **keyword_arguments),
        )

    return wrapper  # type: ignore


def copy_memoize(function: TCallable) -> TCallable:
    """
    Caches the return value of a function call for the owner it was called on, but
    returns a copy of it.

    Thread-safe like :func:`memoize`, and additionally never copies one cached value
    from two threads at once.
    """

    @memoize
    @wraps(function)
    def compute_copied_value(
        owner: Any, *arguments: Any, **keyword_arguments: Any
    ) -> CopiedValue:
        """
        The result of ``function``, to be copied for every caller.
        """
        return CopiedValue(value=function(owner, *arguments, **keyword_arguments))

    @wraps(function)
    def wrapper(owner: Any, *arguments: Any, **keyword_arguments: Any) -> Any:
        """
        A copy of the result of ``function`` for ``owner`` and these arguments.
        """
        return compute_copied_value(
            owner, *arguments, **keyword_arguments
        ).create_copy()

    return wrapper  # type: ignore


def clear_memoization_cache(owner: Any) -> None:
    """
    Forgets every result memoized for an owner.

    :param owner: The object whose memoized results are no longer valid.
    """
    cache = MemoizationCache.existing_for(owner=owner)
    if cache is None:
        return
    cache.clear()
