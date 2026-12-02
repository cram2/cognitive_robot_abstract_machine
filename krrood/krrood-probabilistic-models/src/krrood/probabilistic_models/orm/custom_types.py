"""
Column types for the values of probabilistic models that SQLAlchemy cannot store by
itself.
"""

from __future__ import annotations

import json

from krrood.adapters.json_serializer import from_json, to_json
from krrood.ormatic.custom_types import NumpyArrayType, ValueType
from sqlalchemy import types
from sqlalchemy.engine import Dialect

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.has_parameter_arrays import (
    HasParameterArrays,
)
from krrood.probabilistic_models.seed_sequence import ComparableSeedSequence


# %% arrays of any backend


class BackendArrayType(NumpyArrayType):
    """
    Column type for arrays of any backend and device, stored as their values on the host
    in the ``.npy`` format and loaded as numpy arrays.
    """

    cache_ok = True

    def process_bind_param(
        self, value: BackendArray | None, dialect: Dialect
    ) -> bytes | None:
        """
        :meth:`NumpyArrayType.process_bind_param` of the host copy of the value, which
        may be an array of any backend and device.
        """
        if value is None:
            return None
        return super().process_bind_param(HasParameterArrays.host_copy(value), dialect)


# %% seed sequences


class SeedSequenceType(ValueType[ComparableSeedSequence]):
    """
    Column type for seed sequences, stored as their JSON, so that a seed sequence is a
    value of the row that holds it instead of a row of its own.
    """

    impl = types.Text
    cache_ok = True

    def process_bind_param(
        self, value: ComparableSeedSequence | None, dialect: Dialect
    ) -> str | None:
        """
        :return: The JSON text of the seed sequence.
        """
        if value is None:
            return None
        return json.dumps(to_json(value))

    def process_result_value(
        self, value: str | None, dialect: Dialect
    ) -> ComparableSeedSequence | None:
        """
        :return: The seed sequence the JSON text holds.
        """
        if value is None:
            return None
        return from_json(json.loads(value))
