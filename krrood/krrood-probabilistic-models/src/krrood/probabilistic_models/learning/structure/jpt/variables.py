"""
Variables of joint probability trees, annotated with what learning needs to know about
them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing_extensions import Any
import pandas as pd

from krrood.utils import get_default_value
from krrood.random_events.variable import Continuous, Integer, Symbolic, Variable
from pandas.core.dtypes.common import (
    is_integer_dtype,
    is_float_dtype,
    is_bool_dtype,
    is_string_dtype,
)
from krrood.random_events.set import Set


@dataclass(kw_only=True)
class AnnotatedVariable:
    """
    AnnotatedVariable is a wrapper around the variables that are used in the JPTs.

    They consist of an association object and some additional parameters.
    """

    variable: Variable
    """
    The variable that is annotated.
    """

    mean: float | None = field(default=0)
    """
    Mean of the random variable.
    """

    standard_deviation: float | None = field(default=1)
    """
    Standard Deviation of the random variable.
    """

    minimal_distance: float | None = field(default=1.0)
    """
    The minimal distance between two values of the variable.
    """

    split_penalty_factor: float = 1.0
    """
    The factor on the penalty a split of the Nyga Distributions has to outweigh in log
    likelihood.
    """

    minimum_samples_per_quantile: int | None = field(default=10)
    """
    The minimum number of samples per quantile passed to the Nyga Distributions.
    """

    minimum_impurity_improvement: float | None = field(default=0)
    """
    The minimum impurity improvement for JPT learning.
    """

    maximum_standard_deviation: float | None = field(default=None)
    """
    The precision a JPT has to reach for this variable: a node is only split while the
    standard deviation of some numeric target in it is above that target's maximum.

    ``None`` sets no maximum, so this variable never stops a split.
    """

    def __lt__(self, other):
        return self.variable < other.variable


def infer_variables_from_dataframe(
    data: pd.DataFrame,
    minimal_distance: float = 1.0,
    split_penalty_factor: float = 1.0,
    minimum_samples_per_quantile: int = 10,
    minimum_impurity_improvement: float = 0,
) -> list[AnnotatedVariable]:
    """
    Infer the variables from a dataframe.

    The variables are inferred by the column names and types of the dataframe.

    :param data: The dataframe to infer the variables from.
    :param minimal_distance: The minimal distance between two values of the variable.
    :param split_penalty_factor: The factor on the penalty a split of the Nyga
        Distributions of the continuous variables has to outweigh in log likelihood.
    :param minimum_samples_per_quantile: The minimum number of samples per quantile
        passed to the Continuous Variables.
    :param minimum_impurity_improvement: The minimum impurity improvement for JPT
        learning.
    :return: The inferred variables.
    """
    result = []

    for column, datatype in zip(data.columns, data.dtypes):
        domain = None
        mean = get_default_value(AnnotatedVariable, "mean")
        standard_deviation = get_default_value(AnnotatedVariable, "standard_deviation")
        if is_integer_dtype(datatype):
            variable_class = Integer
            mean = data[column].mean()
            standard_deviation = data[column].std()
        elif is_float_dtype(datatype):
            variable_class = Continuous
            mean = data[column].mean()
            standard_deviation = data[column].std()
        elif is_bool_dtype(datatype):
            variable_class = Symbolic
            domain = Set.from_iterable(iterable=[True, False])
        elif data[column].dtype == object or is_string_dtype(datatype):
            unique_values = data[column].unique()
            variable_class = Symbolic
            domain = Set.from_iterable(iterable=unique_values)
        else:
            raise ValueError(f"Unsupported datatype: {datatype}")

        domain = domain or get_default_value(variable_class, "domain")
        variable = variable_class(name=column, domain=domain)
        annotated_variable = AnnotatedVariable(
            variable=variable,
            mean=mean,
            standard_deviation=standard_deviation,
            minimal_distance=minimal_distance,
            split_penalty_factor=split_penalty_factor,
            minimum_samples_per_quantile=minimum_samples_per_quantile,
            minimum_impurity_improvement=minimum_impurity_improvement,
        )

        result.append(annotated_variable)
    return result
