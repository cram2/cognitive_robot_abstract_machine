"""
Numerical and interval helpers shared by the probabilistic models.
"""

from __future__ import annotations

import copy
import functools
import inspect
import time
import types
from collections import defaultdict
from functools import wraps

import numpy as np
from krrood.random_events.interval import SimpleInterval, Interval
from typing_extensions import Any, Self, Type
import datetime

from krrood.random_events.product_algebra import Event
from krrood.random_events.variable import Variable, Continuous


def logsumexp(values, axis=None):
    """
    Numerically stable logarithm of a sum of exponentials.

    This is a lightweight drop-in for :func:`scipy.special.logsumexp` covering the cases
    used in the probabilistic circuit inference loops (a list or array reduced over
    ``axis``, or a one-dimensional array reduced over everything). scipy's
    implementation carries large per-call dispatch overhead that dominates those loops,
    where this function is called once per sum unit per query.

    :param values: The values to reduce. May be a list of scalars or arrays.
    :param axis: The axis to reduce over, or ``None`` to reduce over all entries.
    :return:``log(sum(exp(values)))`` reduced over ``axis``.
    """
    values = np.asarray(values, dtype=float)
    maximum = np.amax(values, axis=axis, keepdims=True)
    # avoid NaN when a whole reduction is -inf (or +inf): subtract 0.0 instead
    maximum = np.where(np.isfinite(maximum), maximum, 0.0)
    with np.errstate(divide="ignore"):
        result = (
            np.log(np.sum(np.exp(values - maximum), axis=axis, keepdims=True)) + maximum
        )
    if axis is None:
        return result.reshape(())[()]
    return np.squeeze(result, axis=axis)


def simple_interval_as_array(interval: SimpleInterval) -> np.ndarray:
    """
    Convert a simple interval to a numpy array.

    :param interval: The interval
    :return: [lower, upper] as numpy array
    """
    return np.array([interval.lower, interval.upper])


def interval_as_array(interval: Interval) -> np.ndarray:
    """
    Convert an interval to a numpy array.

    The resulting array has shape (n, 2) where n is the number of simple intervals in
    the interval. The first column contains the lower bounds and the second column the
    upper bounds of the simple intervals.
    :param interval: The interval
    :return: as numpy array
    """
    return np.array(
        [
            simple_interval_as_array(simple_interval)
            for simple_interval in interval.simple_sets
        ]
    )


class MissingDict(defaultdict):
    """
    A defaultdict that returns the default value when the key is missing and does
    **not** add the key to the dict.
    """

    def __missing__(self, key):
        return self.default_factory()

    def __deepcopy__(self, memo: dict[int, Any] | None = None) -> Self:
        """
        :param memo: The objects already copied during this deep copy, by their id.
        :return: A dictionary with the same default and copies of the entries.
        """
        return type(self)(
            self.default_factory,
            {
                copy.deepcopy(key, memo): copy.deepcopy(value, memo)
                for key, value in self.items()
            },
        )


def timeit(func):
    """
    Decorator to measure the time a function takes to execute.
    """

    @wraps(func)
    def timeit_wrapper(*args, **kwargs):
        start_time = time.perf_counter_ns()
        result = func(*args, **kwargs)
        end_time = time.perf_counter_ns()

        total_time = end_time - start_time
        total_time = datetime.timedelta(microseconds=total_time / 1000)
        return result, total_time

    return timeit_wrapper


def timeit_print(func):

    @wraps(func)
    def timeit_print_wrapper(*args, **kwargs):
        self = args[0]
        start_time = time.perf_counter_ns()
        result = func(*args, **kwargs)
        end_time = time.perf_counter_ns()

        total_time = end_time - start_time
        total_time = datetime.timedelta(microseconds=total_time / 1000)
        print(f"{func.__qualname__} took : {total_time}")
        return result

    return timeit_print_wrapper


def neighbouring_points(point: float) -> np.array:
    """
    Embed the point in an array with the next left and next right point.

    :param point: The point.
    :return: The point and its two neighbours
    """
    return np.array([np.nextafter(point, -np.inf), point, np.nextafter(point, np.inf)])


def event_compatible_for_truncation_with_singletons(event: Event):
    """
    Check if the event is compatible for truncation with singletons.

    It is compatible if for each variable, either all intervals are singletons or all
    intervals are not singletons.
    :param event: The event to check.
    :return: True if the event is compatible, False otherwise.
    """
    intervals_per_dimensions = defaultdict(list)

    for variable in event.variables:
        variable: Variable
        if not isinstance(variable, Continuous):
            continue

        for simple_event in event.simple_sets:
            # collect all simple intervals for this variable across the composite event
            intervals_per_dimensions[variable].extend(
                simple_event[variable].simple_sets
            )

    for variable, intervals in intervals_per_dimensions.items():
        if all(interval.is_singleton() for interval in intervals):
            continue
        elif all(not interval.is_singleton() for interval in intervals):
            continue
        else:
            return False
    return True
