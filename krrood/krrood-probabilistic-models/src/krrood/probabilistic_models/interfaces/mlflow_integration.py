"""
Logging probabilistic models to MLflow as Python models that answer likelihood queries.
"""

from __future__ import annotations

import mlflow.pyfunc
import numpy.typing as npt
from mlflow.models.signature import ModelSignature
from mlflow.types import ColSpec, DataType, Schema
from krrood.adapters.json_serializer import SubclassJSONSerializer, from_json
from krrood.random_events.variable import Continuous, Symbolic, Integer
import json

from typing_extensions import Any

from krrood.probabilistic_models.probabilistic_model import ProbabilisticModel


class ProbabilisticModelWrapper(mlflow.pyfunc.PythonModel):
    """
    Wrapper for a probabilistic model to be used with MLflow.

    The wrapper requires the artifact "model_path" to contain a path to a file that can
    be parsed using the SubclassJSONSerializer.
    """

    model: ProbabilisticModel | None = None

    def __init__(self, model: ProbabilisticModel | None = None):
        self.model = model
        super().__init__()

    def load_context(self, context):
        with open(context.artifacts["model_path"], "r") as f:
            model_dict = json.load(f)
        self.model = from_json(model_dict)

    def predict(self, context: Any, model_input: npt.NDArray) -> npt.NDArray:
        """
        :param context: The context MLflow loads the model in.
        :param model_input: Rows of values of the variables of the model.
        :return: The log-likelihood of every row under the model.
        """
        return self.model.log_likelihood(events=model_input)


def infer_signature(model: ProbabilisticModel) -> ModelSignature:
    """
    Infer the signature of a probabilistic model.

    :param model: The model to infer the signature from.
    :return: The inferred signature.
    """
    inputs = []
    for variable in model.variables:
        if isinstance(variable, Continuous):
            inputs.append(
                ColSpec(type=DataType.float, name=variable.name, required=False)
            )
        elif isinstance(variable, Symbolic):
            inputs.append(
                ColSpec(type=DataType.string, name=variable.name, required=False)
            )
        elif isinstance(variable, Integer):
            inputs.append(
                ColSpec(type=DataType.integer, name=variable.name, required=False)
            )
        else:
            raise ValueError(f"Unknown variable type {type(variable)}")
    result = ModelSignature(inputs=Schema(inputs))
    return result
