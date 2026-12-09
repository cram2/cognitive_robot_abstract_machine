"""
Rules that a learning method declares per type of layer, so that a new type of layer is
supported by declaring a rule for it rather than by changing the method.
"""

from __future__ import annotations

# %% imports
import inspect
from abc import ABC, abstractmethod
from dataclasses import dataclass

from krrood.patterns.subclass_safe_generic import SubClassSafeGeneric
from krrood.utils import recursive_subclasses
from typing_extensions import Generic, Self, TypeVar

from krrood.probabilistic_models.exceptions import ProbabilisticModelException
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.base import (
    Layer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.discrete_layer import (
    DiscreteLayer,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.input_layer.probability_table import (
    DenseProbabilityTable,
)

RuledLayerType = TypeVar("RuledLayerType", bound=Layer)
"""
The type of layer a :class:`LayerRule` is declared for.
"""

# %% layer rules


@dataclass(kw_only=True)
class LayerRule(Generic[RuledLayerType], SubClassSafeGeneric, ABC):
    """
    What one learning method does with one type of layer.

    Every direct abstract subclass is a family of rules, and every concrete rule of a
    family binds the type of layer it is declared for.
    """

    layer: RuledLayerType
    """
    The layer the rule is applied to.
    """

    @classmethod
    def from_layer(cls, *, layer: Layer) -> Self:
        """
        :param layer: A layer.
        :return: The rule of this family declared for the closest type of the layer.
        :raises ProbabilisticModelException: The :meth:`unsupported_layer_error` of the
            family, if no rule is declared for any type of the layer.
        """
        rules = [
            rule for rule in recursive_subclasses(cls) if not inspect.isabstract(rule)
        ]
        for layer_type in type(layer).__mro__:
            for rule in rules:
                if (
                    rule.get_type_of_generic_parameter(parameter=RuledLayerType)
                    is layer_type
                ):
                    return rule(layer=layer)
        raise cls.unsupported_layer_error(layer_type=type(layer))

    @classmethod
    @abstractmethod
    def unsupported_layer_error(
        cls, *, layer_type: type
    ) -> ProbabilisticModelException:
        """
        :param layer_type: The type of a layer, or of a part of it, that no rule of the
            family supports.
        :return: The exception the family raises for it.
        """
        raise NotImplementedError


@dataclass(kw_only=True)
class DenseTableLayerRule(LayerRule[DiscreteLayer], ABC):
    """
    A rule for discrete layers that supports only those whose table is a
    :class:`DenseProbabilityTable`.
    """

    def __post_init__(self) -> None:
        """
        :raises ProbabilisticModelException: The :meth:`unsupported_layer_error` of the
            family, if the table of the layer is not dense.
        """
        if not isinstance(self.layer.table, DenseProbabilityTable):
            raise self.unsupported_layer_error(layer_type=type(self.layer.table))
