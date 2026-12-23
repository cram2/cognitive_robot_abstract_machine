"""
How the samples of a probabilistic model hold the values of its variables.
"""

from __future__ import annotations

from dataclasses import dataclass

from typing_extensions import Any

import krrood.random_events.variable
from krrood.parametrization.exceptions import ValueOutsideVariableDomain

# %% values of a variable in model samples


@dataclass(kw_only=True)
class SampledVariable:
    """
    A variable of a probabilistic model, whose samples hold a symbolic value as its
    position in the domain of the variable and a numeric value as itself.
    """

    variable: krrood.random_events.variable.Variable
    """
    The variable the samples hold values of.
    """

    def value_to_sample(self, *, value: Any) -> Any:
        """
        :param value: A value of the variable.
        :return: What a sample holds for the value.
        :raises ValueOutsideVariableDomain: If the variable is symbolic and the value is
            outside its domain.
        """
        if self.variable.is_numeric:
            return value
        return self._single_position(
            value=value,
            positions=[
                domain_value.element_index
                for domain_value in self.variable.domain
                if domain_value.element == value
            ],
        )

    def domain_object_to_sample(self, *, domain_object: Any) -> Any:
        """
        :param domain_object: An object the variable, whose domain holds the hashes of
            objects, stands for.
        :return: What a sample holds for the object.
        :raises ValueOutsideVariableDomain: If the hash of the object is outside the
            domain of the variable.
        """
        return self._single_position(
            value=domain_object,
            positions=[
                index
                for element, index in self.variable.domain.element_indices.items()
                if element == hash(domain_object)
            ],
        )

    def _single_position(self, *, value: Any, positions: list[int]) -> int:
        """
        :param value: The value looked up in the domain of the variable.
        :param positions: The positions in the domain that stand for the value.
        :return: The one position.
        :raises ValueOutsideVariableDomain: If there is none.
        """
        if not positions:
            raise ValueOutsideVariableDomain(variable=self.variable, value=value)
        [position] = positions
        return position
