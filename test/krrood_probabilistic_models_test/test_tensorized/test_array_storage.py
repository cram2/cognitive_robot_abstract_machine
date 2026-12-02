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
):
    array = array_backend.asarray([1.0], dtype=array_backend.float32)

    assert ArrayStorage.from_array(array=array) == ArrayStorage(
        array_library=library_of_namespace(array_backend),
        device=Device.CENTRAL_PROCESSOR,
        floating_point_type=FloatingPointType.FLOAT32,
    )


def test_an_array_of_another_library_raises():
    with pytest.raises(UnsupportedArrayLibraryError):
        ArrayStorage.from_array(array=[1.0])


def test_an_array_of_another_floating_point_type_raises():
    with pytest.raises(UnsupportedFloatingPointTypeError):
        ArrayStorage.from_array(array=np.zeros(1, dtype=np.float16))


# %% storing copies


def test_a_stored_copy_keeps_the_values_in_the_storage(array_backend: ModuleType):
    storage = ArrayStorage(
        array_library=library_of_namespace(array_backend),
        device=Device.CENTRAL_PROCESSOR,
        floating_point_type=FloatingPointType.FLOAT32,
    )
    values = np.array([0.5, 1.5])

    copy = storage.stored_copy(array=values)

    assert storage.holds(array=copy)
    assert HasParameterArrays.host_copy(copy).tolist() == values.tolist()


def test_an_array_of_another_floating_point_type_is_not_held(
    array_backend: ModuleType,
):
    array = array_backend.asarray([1.0], dtype=array_backend.float64)
    storage = ArrayStorage(
        array_library=library_of_namespace(array_backend),
        device=Device.CENTRAL_PROCESSOR,
        floating_point_type=FloatingPointType.FLOAT32,
    )

    assert not storage.holds(array=array)
