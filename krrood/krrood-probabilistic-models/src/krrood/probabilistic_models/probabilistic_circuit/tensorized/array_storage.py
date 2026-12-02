"""
The array library, device and floating point type that the parameter arrays of a layered
circuit are stored in.
"""

from __future__ import annotations

# %% imports
import functools
from dataclasses import dataclass
from enum import StrEnum
from types import ModuleType

import array_api_compat
import numpy as np
from array_api_compat import is_jax_array, is_numpy_array, is_torch_array
from krrood_compute_resources.devices import Device
from typing_extensions import Any, Self

from krrood.probabilistic_models.probabilistic_circuit.tensorized.exceptions import (
    UnsupportedArrayLibraryError,
    UnsupportedFloatingPointTypeError,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.has_parameter_arrays import (
    HasParameterArrays,
)

# %% values


class ArrayLibrary(StrEnum):
    """
    An array library a circuit computes with.
    """

    NUMPY = "numpy"
    JAX = "jax"
    TORCH = "torch"

    @classmethod
    def from_array(cls, *, array: Any) -> Self:
        """
        :param array: An array.
        :return: The library the array belongs to.
        :raises UnsupportedArrayLibraryError: If it belongs to none of them.
        """
        if is_numpy_array(array):
            return cls.NUMPY
        if is_jax_array(array):
            return cls.JAX
        if is_torch_array(array):
            return cls.TORCH
        raise UnsupportedArrayLibraryError(array_type=type(array))

    @property
    def namespace(self) -> ModuleType:
        """
        :return: The Array API namespace of the library.
        """
        if self is ArrayLibrary.JAX:
            import jax.numpy

            return jax.numpy
        if self is ArrayLibrary.TORCH:
            import array_api_compat.torch

            return array_api_compat.torch
        return np

    def device_object(self, *, device: Device) -> Any:
        """
        :param device: A kind of device.
        :return: The first device of that kind as the library names it.
        """
        if self is ArrayLibrary.JAX:
            import jax

            return jax.devices(device)[0]
        if self is ArrayLibrary.TORCH:
            import torch

            from krrood.probabilistic_models.learning.parameters.torch_circuit_parameter_learning import (
                TorchDeviceType,
            )

            return torch.device(TorchDeviceType.from_device(device=device))
        return None

    def kind_of_device(self, *, array: Any) -> Device:
        """
        :param array: An array of this library.
        :return: The kind of device the array is stored on.
        """
        device = array_api_compat.device(array)
        if self is ArrayLibrary.JAX:
            return Device(device.platform)
        if self is ArrayLibrary.TORCH and device.type != Device.CENTRAL_PROCESSOR:
            return Device.GRAPHICS_PROCESSOR
        return Device.CENTRAL_PROCESSOR


class FloatingPointType(StrEnum):
    """
    The floating point type of a circuit's parameters and computations.
    """

    FLOAT32 = "float32"
    FLOAT64 = "float64"

    @classmethod
    def from_array(cls, *, array: Any) -> Self:
        """
        :param array: An array.
        :return: The floating point type of the array.
        :raises UnsupportedFloatingPointTypeError: If it is neither of them.
        """
        namespace = array_api_compat.array_namespace(array)
        if array.dtype == namespace.float32:
            return cls.FLOAT32
        if array.dtype == namespace.float64:
            return cls.FLOAT64
        raise UnsupportedFloatingPointTypeError(floating_point_type=array.dtype)

    def library_type(self, *, namespace: ModuleType) -> Any:
        """
        :param namespace: The Array API namespace of an array library.
        :return: The floating point type as that library names it.
        """
        if self is FloatingPointType.FLOAT32:
            return namespace.float32
        return namespace.float64


# %% storage


@dataclass(kw_only=True, frozen=True)
class ArrayStorage:
    """
    The array library, device and floating point type arrays are stored in.
    """

    array_library: ArrayLibrary
    """
    The array library.
    """

    device: Device
    """
    The kind of device; arrays are stored on the first device of that kind.
    """

    floating_point_type: FloatingPointType
    """
    The floating point type.
    """

    @staticmethod
    def from_array(*, array: Any) -> ArrayStorage:
        """
        :param array: An array.
        :return: The storage of the array.
        """
        array_library = ArrayLibrary.from_array(array=array)
        return ArrayStorage(
            array_library=array_library,
            device=array_library.kind_of_device(array=array),
            floating_point_type=FloatingPointType.from_array(array=array),
        )

    @property
    def namespace(self) -> ModuleType:
        """
        :return: The Array API namespace of the array library.
        """
        return self.array_library.namespace

    @functools.cached_property
    def device_object(self) -> Any:
        """
        :return: The device as the array library names it.
        """
        return self.array_library.device_object(device=self.device)

    @property
    def dtype(self) -> Any:
        """
        :return: The floating point type as the array library names it.
        """
        return self.floating_point_type.library_type(namespace=self.namespace)

    def holds(self, *, array: Any) -> bool:
        """
        :param array: An array.
        :return: Whether the array is stored in this storage.
        """
        array_library = ArrayLibrary.from_array(array=array)
        return (
            array_library is self.array_library
            and array_library.kind_of_device(array=array) is self.device
            and FloatingPointType.from_array(array=array) is self.floating_point_type
        )

    def stored_copy(self, *, array: Any) -> Any:
        """
        :param array: An array of any library, on any device.
        :return: A copy of its values stored in this storage.
        """
        # converted on the host and moved through DLPack: jax.numpy.asarray compiles a
        # conversion for every new shape, which takes milliseconds
        host = np.ascontiguousarray(
            HasParameterArrays.host_copy(array),
            dtype=self.floating_point_type.library_type(namespace=np),
        )
        return self.namespace.from_dlpack(host, device=self.device_object, copy=True)
