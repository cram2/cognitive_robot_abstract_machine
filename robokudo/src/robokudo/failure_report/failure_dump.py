"""
A dump of the stack of a failure with the values of its variables, bounded in size.
"""

from __future__ import annotations

# %% Imports
import gzip
import io
import pickle
import sys
from dataclasses import dataclass, field
from enum import StrEnum
from functools import partial
from pathlib import Path
from types import BuiltinMethodType, NoneType

import dill
import numpy as np
import pydumpling
from pydumpling.fake_types import TruncatedValue
from pydumpling.options import DumpOptions
from pydumpling.snapshot import SNAPSHOT_FORMAT_VERSION, SnapshotContext
from typing_extensions import Any

from krrood.patterns.called_positionally import called_positionally
from krrood.patterns.classproperty import classproperty
from robokudo.failure_report.exceptions import (
    DumpBudgetExceeded,
    FailedToPickleBefore,
)

# %% Stand-ins


@dataclass(kw_only=True)
class ValueTooLargeToDump:
    """
    Stands in, in a failure dump, for an array that would have taken more bytes than
    were left for the dump.
    """

    type_name: str
    """
    The qualified name of the type of the array.
    """

    shape: tuple[int, ...]
    """
    The shape of the array.
    """

    dtype: str
    """
    The name of the data type of the elements of the array.
    """

    byte_count: int
    """
    How many bytes the elements of the array take.
    """


@dataclass(kw_only=True)
class FileNotDumped:
    """
    Stands in, in a failure dump, for a file object or a method of one, so that loading
    the dump opens, truncates or closes no file of the process loading it.
    """

    type_name: str
    """
    The qualified name of the type of the file object or method.
    """

    representation: str
    """
    The :func:`repr` of the file object or method, naming the file object.
    """


@dataclass(eq=False, kw_only=True)
class PickledValue:
    """
    A value of a failure dump, pickled on its own when the dump was taken, so that
    neither a later change to it nor a failure to pickle another value affects it.

    Loading the dump loads the value itself in its place.
    """

    data: bytes
    """
    The pickled value.
    """

    def __reduce__(self) -> tuple:
        """
        :return: How to load the value itself in place of this one.
        """
        return dill.loads, (self.data,)


# %% Pickling within a budget


@dataclass(eq=False, kw_only=True)
class BoundedBuffer(io.BytesIO):
    """
    A buffer refusing to grow beyond :attr:`capacity` bytes.
    """

    capacity: int
    """
    How many bytes the buffer may hold.
    """

    def __post_init__(self) -> None:
        """
        Start empty.
        """
        io.BytesIO.__init__(self)

    @called_positionally
    def write(self, data: bytes) -> int:
        """
        Append ``data``, unless it would take the buffer beyond :attr:`capacity`.
        """
        if self.tell() + len(data) > self.capacity:
            raise DumpBudgetExceeded(remaining_bytes=self.capacity)
        return super().write(data)

    @property
    def free_bytes(self) -> int:
        """
        How many bytes the buffer can still take.
        """
        return self.capacity - self.tell()


@dataclass(eq=False, kw_only=True)
class BoundedPickler(dill.Pickler):
    """
    Pickles into a :class:`BoundedBuffer`, describing every file object and method of
    one as a :class:`FileNotDumped` and every array that does not fit into what is left of the
    buffer as a :class:`ValueTooLargeToDump`, without pickling either.
    """

    buffer: BoundedBuffer
    """
    The buffer pickled into.
    """

    unpicklable_values: dict[int, Any]
    """
    The values known to fail to pickle, by their identity; pickling one fails at once.
    """

    values_being_saved: list[Any] = field(init=False, default_factory=list)
    """
    The value being pickled and the parts of it being pickled, outermost first; after a
    failure, those the failure happened in.
    """

    def __post_init__(self) -> None:
        """
        Set up the pickler, pickling classes by reference as :mod:`pydumpling` does.
        """
        dill.Pickler.__init__(
            self, self.buffer, protocol=pickle.HIGHEST_PROTOCOL, byref=True
        )

    @called_positionally
    def save(self, obj: Any, save_persistent_id: bool = True) -> None:
        """
        Pickle ``obj``, unless it is one of :attr:`unpicklable_values`.
        """
        if id(obj) in self.unpicklable_values:
            raise FailedToPickleBefore(
                type_name=f"{type(obj).__module__}.{type(obj).__qualname__}"
            )
        self.values_being_saved.append(obj)
        super().save(obj, save_persistent_id)
        self.values_being_saved.pop()

    @classproperty
    def file_types(cls) -> tuple[type, ...]:
        """
        The types of the file objects on a file of the operating system, which a dump
        describes as a :class:`FileNotDumped` instead of pickling them.
        """
        return (
            io.FileIO,
            io.BufferedReader,
            io.BufferedWriter,
            io.BufferedRandom,
            io.BufferedRWPair,
            io.TextIOWrapper,
        )

    @called_positionally
    def reducer_override(self, obj: Any) -> Any:
        """
        :return: How to pickle ``obj`` in place of itself, if it is a file object, a
            method of one, or an array too large for :attr:`buffer`;
            :data:`NotImplemented` otherwise.
        """
        is_method_of_a_file = isinstance(obj, BuiltinMethodType) and isinstance(
            obj.__self__, self.file_types
        )
        if isinstance(obj, self.file_types) or is_method_of_a_file:
            description = partial(
                FileNotDumped,
                type_name=f"{type(obj).__module__}.{type(obj).__qualname__}",
                representation=repr(obj),
            )
            return description, ()
        torch = sys.modules.get("torch")
        is_array = isinstance(obj, np.ndarray) or (
            torch is not None and isinstance(obj, torch.Tensor)
        )
        if not is_array or obj.nbytes <= self.buffer.free_bytes:
            return NotImplemented
        description = partial(
            ValueTooLargeToDump,
            type_name=f"{type(obj).__module__}.{type(obj).__qualname__}",
            shape=tuple(obj.shape),
            dtype=str(obj.dtype),
            byte_count=obj.nbytes,
        )
        return description, ()


# %% Snapshot


@dataclass(eq=False, kw_only=True)
class BoundedSnapshot(SnapshotContext):
    """
    A :mod:`pydumpling` snapshot that pickles every value of the failing stack on its
    own, within what is left of :attr:`maximum_size`.

    A value that fails to pickle is captured as a bounded :mod:`pydumpling` snapshot
    captures it, each of its parts pickled on its own; no part fails twice.
    """

    maximum_size: int
    """
    How many bytes the pickled values may take together.
    """

    remaining_size: int = field(init=False)
    """
    How many bytes are left for further values.
    """

    unpicklable_values: dict[int, Any] = field(init=False, default_factory=dict)
    """
    The values, and parts of values, that failed to pickle, by their identity; they are
    kept so that their identities stay theirs.
    """

    def __post_init__(self) -> None:
        """
        Set up the snapshot, bounding nothing but the strings and the dump size.
        """
        SnapshotContext.__init__(
            self,
            DumpOptions(
                max_frames=None,
                max_depth=None,
                max_items=None,
                max_string_bytes=self.maximum_size,
                max_nodes=None,
                max_dump_bytes=self.maximum_size,
            ),
        )
        self.remaining_size = self.maximum_size

    @called_positionally
    def value(self, value: Any, depth: int = 0) -> Any:
        """
        :return: ``value`` as the snapshot holds it, as a :class:`PickledValue` if it
            can be pickled within what is left of :attr:`maximum_size`.
        """
        if id(value) in self.objects or type(value) in (
            NoneType,
            bool,
            int,
            float,
            complex,
            str,
            bytes,
            bytearray,
            TruncatedValue,
        ):
            return super().value(value, depth)
        if self.remaining_size <= 0:
            return self._remember(value, self._omit("max_dump_bytes", value))
        buffer = BoundedBuffer(capacity=self.remaining_size)
        pickler = BoundedPickler(
            buffer=buffer, unpicklable_values=self.unpicklable_values
        )
        try:
            pickler.dump(value)
        except DumpBudgetExceeded:
            return super().value(value, depth)
        except Exception:
            self.unpicklable_values.update(
                (id(part), part) for part in pickler.values_being_saved
            )
            return super().value(value, depth)
        self.remaining_size -= buffer.tell()
        return self._remember(value, PickledValue(data=buffer.getvalue()))


# %% Chained exceptions


class ExceptionChaining(StrEnum):
    """
    How an exception of a failure dump relates to the one it is listed after.
    """

    CAUSE = "cause"
    """
    The exception was raised from it.
    """

    CONTEXT = "context"
    """
    The exception was raised while it was handled.
    """

    GROUP_MEMBER = "group member"
    """
    It is a member of the exception group.
    """


@dataclass(kw_only=True)
class ChainedException:
    """
    An exception the failure of a dump was raised from, while handling, or together
    with, with its own stack.
    """

    chaining: ExceptionChaining
    """
    How the exception relates to the exception it was found from.
    """

    exception: dict[str, Any]
    """
    The exception as :meth:`~pydumpling.snapshot.SnapshotContext.exception` captures
    it.
    """

    traceback: Any
    """
    The stack the exception was raised through, with the values of its variables; None
    for an exception never raised.
    """


# %% Dump


class DumpSerializer(StrEnum):
    """
    The serializers :mod:`pydumpling` names in a dump.
    """

    DILL = "DILL"


class DumpEntry(StrEnum):
    """
    The entries of the dictionary a :mod:`pydumpling` dump pickles.
    """

    TRACEBACK = "traceback"
    VERSION = "version"
    EXCEPTION = "exc_extra"
    METADATA = "snapshot_meta"
    FORMAT_VERSION = "format_version"
    SERIALIZER = "dump_type"
    CHAINED_EXCEPTIONS = "chained_exceptions"


@dataclass(kw_only=True)
class FailureDump:
    """
    The stack of a failure with the values of its variables, as a :mod:`pydumpling` dump
    of at most :attr:`maximum_size` bytes.
    """

    exception: BaseException
    """
    The failure, with its stack.
    """

    maximum_size: int
    """
    How many bytes the dump may take.
    """

    def chained_exceptions(
        self, *, snapshot: BoundedSnapshot
    ) -> list[ChainedException]:
        """
        :return: The exceptions :attr:`exception` was raised from or while handling, and
            the members of its exception groups, and theirs in turn, as Python shows
            them, captured into ``snapshot``.
        """
        chained_exceptions = []
        seen = {id(self.exception)}
        pending = [self.exception]
        while pending:
            current = pending.pop()
            related = [
                (ExceptionChaining.GROUP_MEMBER, member)
                for member in reversed(
                    current.exceptions
                    if isinstance(current, BaseExceptionGroup)
                    else ()
                )
            ]
            if current.__cause__ is not None:
                related.append((ExceptionChaining.CAUSE, current.__cause__))
            elif current.__context__ is not None and not current.__suppress_context__:
                related.append((ExceptionChaining.CONTEXT, current.__context__))
            for chaining, exception in related:
                if id(exception) in seen:
                    continue
                seen.add(id(exception))
                pending.append(exception)
                chained_exceptions.append(
                    ChainedException(
                        chaining=chaining,
                        exception=snapshot.exception(exception),
                        traceback=(
                            snapshot.from_traceback(exception.__traceback__)
                            if exception.__traceback__ is not None
                            else None
                        ),
                    )
                )
        return chained_exceptions

    def write(self, *, dump_path: Path) -> None:
        """
        Write the dump to ``dump_path``, with as many values whole as fit into
        :attr:`maximum_size`, or as :class:`~pydumpling.options.DumpOptions` bounds them
        by default if even the rest of the dump does not fit.
        """
        snapshot = BoundedSnapshot(maximum_size=self.maximum_size)
        payload = {
            DumpEntry.TRACEBACK.value: snapshot.from_traceback(
                self.exception.__traceback__
            ),
            DumpEntry.VERSION.value: pydumpling.__version__,
            DumpEntry.EXCEPTION.value: snapshot.exception(self.exception),
            DumpEntry.CHAINED_EXCEPTIONS.value: self.chained_exceptions(
                snapshot=snapshot
            ),
            DumpEntry.METADATA.value: snapshot.metadata(),
            DumpEntry.FORMAT_VERSION.value: SNAPSHOT_FORMAT_VERSION,
            DumpEntry.SERIALIZER.value: DumpSerializer.DILL.value,
        }
        with gzip.open(dump_path, "wb") as dump_file:
            dill.dump(payload, dump_file, protocol=pickle.HIGHEST_PROTOCOL, byref=True)
        if dump_path.stat().st_size <= self.maximum_size:
            return
        pydumpling.save_dumping(
            dump_path,
            exc_info=(
                type(self.exception),
                self.exception,
                self.exception.__traceback__,
            ),
            options=DumpOptions(max_dump_bytes=self.maximum_size),
        )
