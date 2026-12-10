"""
Tests of the array library, device and floating point type arrays are stored in.
"""

from __future__ import annotations

# %% imports
from types import ModuleType

import numpy as np
import pytest
from krrood_compute_resources.devices import Device

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_storage import (
    ArrayLibrary,
    ArrayStorage,
    FloatingPointType,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.exceptions import (
    UnsupportedArrayLibraryError,
    UnsupportedFloatingPointTypeError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.has_parameter_arrays import (
    HasParameterArrays,
)

# %% helpers


def library_of_namespace(namespace: ModuleType) -> ArrayLibrary:
    """
    :param namespace: The Array API namespace of a tested backend.
    :return: The array library with that namespace.
    """
    return next(library for library in ArrayLibrary if library.namespace is namespace)


# %% reading the storage of an array


def test_the_storage_of_an_array_names_its_library_device_and_type(
    array_backend: ModuleType,
) -> None:
    """
    The storage read from an array names the library, the kind of device and the
    floating point type the array was created with.
    """
    array = array_backend.asarray([1.0], dtype=array_backend.float32)

    assert ArrayStorage.from_array(array=array) == ArrayStorage(
        array_library=library_of_namespace(array_backend),
        device=Device.CENTRAL_PROCESSOR,
        floating_point_type=FloatingPointType.FLOAT32,
    )


def test_an_array_of_another_library_raises() -> None:
    """
    An object of none of the supported array libraries has no storage.
    """
    with pytest.raises(UnsupportedArrayLibraryError):
        ArrayStorage.from_array(array=[1.0])


def test_an_array_of_another_floating_point_type_raises() -> None:
    """
    An array of a floating point type circuits do not compute in has no storage.
    """
    with pytest.raises(UnsupportedFloatingPointTypeError):
        ArrayStorage.from_array(array=np.zeros(1, dtype=np.float16))


# %% storing copies


def test_a_stored_copy_keeps_the_values_in_the_storage(
    array_backend: ModuleType,
) -> None:
    """
    A stored copy of a numpy array is held by the storage and keeps its values.
    """
    storage = ArrayStorage(
        array_library=library_of_namespace(array_backend),
        device=Device.CENTRAL_PROCESSOR,
        floating_point_type=FloatingPointType.FLOAT32,
    )
    values = np.array([0.5, 1.5])

    copy = storage.stored_copy(array=values)

    assert storage.holds(array=copy)
    assert HasParameterArrays.host_copy(array=copy).tolist() == values.tolist()


def test_an_array_of_another_floating_point_type_is_not_held(
    array_backend: ModuleType,
) -> None:
    """
    A storage does not hold an array of its library in another floating point type.
    """
    array = array_backend.asarray([1.0], dtype=array_backend.float64)
    storage = ArrayStorage(
        array_library=library_of_namespace(array_backend),
        device=Device.CENTRAL_PROCESSOR,
        floating_point_type=FloatingPointType.FLOAT32,
    )

    assert not storage.holds(array=array)


def test_an_integer_array_is_not_held(array_backend: ModuleType) -> None:
    """
    A storage does not hold an array of integers, which has no floating point type.
    """
    storage = ArrayStorage(
        array_library=library_of_namespace(array_backend),
        device=Device.CENTRAL_PROCESSOR,
        floating_point_type=FloatingPointType.FLOAT64,
    )

    assert not storage.holds(array=array_backend.asarray([1, 2]))
