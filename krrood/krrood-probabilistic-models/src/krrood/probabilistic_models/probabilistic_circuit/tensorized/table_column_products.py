"""
Products of nodes whose log-probability is looked up in one column of a table per
variable, computed as one matrix product of indicators of the columns that the values
read.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt
import array_api_compat
from array_api_compat import array_namespace
from typing_extensions import Self

from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    BackendArray,
    LeafStateIndices,
    NodeIndices,
    SampleNodeValues,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.full_precision_matrix_product import (
    FullPrecisionMatrixProduct,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.structure_array_copies import (
    StructureArrayCopies,
)

# %% products of table columns


@dataclass(kw_only=True, frozen=True)
class TableColumnLayout:
    """
    The variables of the nodes of a table and its number of columns, which together with
    the products of the nodes determine :class:`ProductsOfTableColumns`.
    """

    node_positions_identity: int
    """
    The identity of the array of the position of the variable of every node.
    """

    number_of_columns: int
    """
    The number of columns of the table.
    """


@dataclass(kw_only=True, eq=False)
class ProductsOfTableColumns:
    """
    Products of nodes, no two factors of a product over one variable, as the log-
    probability that every column of the table of every variable gives every product.
    """

    node_positions: NodeIndices
    """
    The position of the variable of every node among the variables of the nodes.
    """

    entry_positions: npt.NDArray[np.int64]
    """
    The position of the log-probability that every column of every variable gives every
    product among those of every node and column, flattened, shape (#variables *
    #columns, #products); the position after the last where no factor is over the
    variable.
    """

    structure_array_copies: StructureArrayCopies = field(
        default_factory=StructureArrayCopies
    )
    """
    The copies of :attr:`entry_positions` on the devices of the log-probabilities.
    """

    @classmethod
    def from_factors(
        cls,
        *,
        products: NodeIndices,
        factors: NodeIndices,
        number_of_products: int,
        node_positions: NodeIndices,
        number_of_columns: int,
    ) -> Self | None:
        """
        :param products: The product of every factor.
        :param factors: The node of every factor.
        :param number_of_products: The number of products.
        :param node_positions: The position of the variable of every node among the
            variables of the nodes.
        :param number_of_columns: The number of columns of the table.
        :return: The products, ``None`` if two factors of a product are over one
            variable.
        """
        number_of_variables = int(node_positions.max(initial=-1)) + 1
        variables = node_positions[factors]
        if len(np.unique(products * number_of_variables + variables)) != len(products):
            return None
        columns = np.arange(number_of_columns)
        positions = np.full(
            (number_of_variables, number_of_columns, number_of_products),
            len(node_positions) * number_of_columns,
            dtype=np.int64,
        )
        positions[variables[:, None], columns, products[:, None]] = (
            factors[:, None] * number_of_columns + columns
        )
        return cls(
            node_positions=node_positions,
            entry_positions=positions.reshape(-1, number_of_products),
        )

    def log_likelihoods(
        self, *, columns: LeafStateIndices, log_probabilities: BackendArray
    ) -> SampleNodeValues:
        """
        :param columns: The column of the table that the value of every variable reads,
            shape (#events, #variables).
        :param log_probabilities: The log-probability of every column under every node,
            shape (#nodes, #columns).
        :return: The log-likelihood of every product, shape (#events, #products).
        """
        namespace = array_namespace(log_probabilities)
        device = array_api_compat.device(log_probabilities)
        dtype = log_probabilities.dtype
        number_of_variables, number_of_columns = (
            columns.shape[1],
            log_probabilities.shape[1],
        )
        # an impossible factor is finite, so that the indicators that are zero multiply it
        # to zero, and so low that any sum with it lies below half of it
        impossible = float(namespace.finfo(dtype).min) / (2 * (number_of_variables + 1))
        entries = namespace.concat(
            [
                namespace.reshape(
                    namespace.where(
                        namespace.isfinite(log_probabilities),
                        log_probabilities,
                        impossible,
                    ),
                    (-1,),
                ),
                namespace.zeros((1,), dtype=dtype, device=device),
            ]
        )
        matrix = namespace.reshape(
            self.structure_array_copies.values_at_positions(
                values=entries, positions=self.entry_positions
            ),
            self.entry_positions.shape,
        )
        indicators = namespace.astype(
            namespace.expand_dims(columns, axis=-1)
            == namespace.arange(number_of_columns, device=device),
            dtype,
        )
        sums = FullPrecisionMatrixProduct.from_arrays(arrays=[matrix]).matrix_product(
            first=namespace.reshape(
                indicators, (columns.shape[0], number_of_variables * number_of_columns)
            ),
            second=matrix,
        )
        return namespace.where(sums > impossible / 2, sums, -np.inf)
