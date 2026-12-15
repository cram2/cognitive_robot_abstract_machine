"""
Generate real SDT objects with sampled masses for the confidence-aware pipeline.

The confidence model needs a population of "familiar" objects to fit on. Rather than
hand-authoring them, this module drives EQL's :class:`ProbabilisticBackend` with a
nested query on a class' root body inertial mass, so it constructs real objects
(``Cup``, ``Pot``, ...) whose mass is drawn from a chosen Gaussian.
"""

from __future__ import annotations

from dataclasses import dataclass

from krrood.parametrization.probabilistic_backend import ProbabilisticBackend
from krrood.entity_query_language.factories import a, an
from krrood.parametrization.model_registries import DictRegistry
from krrood.entity_query_language.query.unstated_fields import UnstatedField
from krrood.parametrization.parameterizer import (
    RandomVariableGeneration,
    UnderspecifiedParameters,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.helper import fully_factorized
from semantic_digital_twin.world_description.inertial_properties import Inertial
from semantic_digital_twin.world_description.world_entity import Body
from typing_extensions import Any


@dataclass(kw_only=True)
class InertialMassGeneration(RandomVariableGeneration):
    """
    Generating only the mass of an inertial; every other field a pattern does not state
    keeps its default.
    """

    def can_generate(self, *, unstated_field: UnstatedField) -> bool:
        """
        Unlike :meth:`RandomVariableGeneration.can_generate`, only the mass of an
        inertial.
        """
        return unstated_field.owner_type is Inertial and unstated_field.name == "mass"


@dataclass(kw_only=True)
class MassDistribution:
    """
    The familiar mass distribution to sample one class' objects from.
    """

    object_class: type
    """
    The semantic-annotation class to generate, e.g. ``Cup`` or ``Pot``.
    """

    mean: float
    """
    The mean mass, in kilograms, familiar objects of this class are sampled around.
    """

    standard_deviation: float
    """
    The standard deviation of the mass, in kilograms, familiar objects are sampled with.
    """

    number_of_samples: int
    """
    How many objects of this class to generate.
    """

    def generate_objects(self) -> list[Any]:
        """
        Sample ``number_of_samples`` objects of ``object_class``.

        The mass leaf comes directly from the query's single underspecified variable,
        rather than a name reconstructed by hand, so it can never drift from what EQL
        actually produces.

        :return: The generated objects.
        """
        query = a(self.object_class)(root=a(Body)(inertial=an(Inertial)()))
        query.limit(n=self.number_of_samples)
        parameters = UnderspecifiedParameters(
            statement=query, field_generation=InertialMassGeneration()
        )
        [mass_variable] = parameters.variables.values()

        circuit = fully_factorized(
            parameters.variables.values(),
            means={mass_variable: self.mean},
            variances={mass_variable: self.standard_deviation},
        )
        registry = DictRegistry(models={self.object_class: circuit})
        backend = ProbabilisticBackend(model_registry=registry)
        return list(backend.evaluate(expression=query))


def generate_familiar_objects(mass_distributions: list[MassDistribution]) -> list[Any]:
    """
    Generate real SDT objects with sampled masses via EQL's probabilistic backend.

    :param mass_distributions: The per-class distributions to sample objects from.
    :return: The generated objects, grouped by distribution in the given order.
    """
    generated_objects = []
    for distribution in mass_distributions:
        generated_objects.extend(distribution.generate_objects())
    return generated_objects
