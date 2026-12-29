"""
Tests for the edge matrix whose rows with the same child columns form full blocks.
"""

from __future__ import annotations

# %% imports
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from krrood.probabilistic_models.probabilistic_circuit.tensorized.matrix_shape import (
    MatrixShape2D,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.inner_layer.edge_matrix import (
    BlockEdgeMatrix,
    CrossProductRanges,
    DenseEdgeMatrix,
    EdgeBlockStackShape,
    EdgeMatrix,
    EdgeWeighting,
    RowReduction,
    SparseEdgeMatrix,
    SparseEntries,
)

# %% blocks


@pytest.fixture
def rows_of_two_blocks_and_a_row_without_edges() -> SparseEntries:
    """
    Rows 0 and 3 mix columns 1 and 2, rows 1 and 4 mix columns 0, 3 and 4, row 2 has no
    edges; the entries are listed out of order.
    """
    rows = np.array([3, 0, 4, 1, 1, 4, 0, 3, 1, 4])
    columns = np.array([2, 1, 0, 3, 0, 4, 2, 1, 4, 3])
    return SparseEntries(data=np.arange(10.0), rows=rows, columns=columns)


def test_rows_with_the_same_columns_form_one_block(
    rows_of_two_blocks_and_a_row_without_edges: SparseEntries,
):
    """
    The rows that mix the same columns are stacked into one block per set of columns.
    """
    entries = rows_of_two_blocks_and_a_row_without_edges
    matrix = BlockEdgeMatrix.from_edge_positions(
        rows=entries.rows,
        columns=entries.columns,
        shape=MatrixShape2D(number_of_rows=5, number_of_columns=5),
    )
    shapes = sorted(
        stack.block_rows.shape + stack.block_columns.shape[1:]
        for stack in matrix.stacks
    )
    assert shapes == [(1, 2, 2), (1, 2, 3)]


@pytest.mark.parametrize("reduction", list(RowReduction), ids=str)
def test_block_reduction_is_the_sparse_reduction(
    rows_of_two_blocks_and_a_row_without_edges: SparseEntries, reduction: RowReduction
):
    """
    Reducing values of the columns by row gives what the sparse matrix of the same edges
    gives, the identity for the row without edges.
    """
    entries = rows_of_two_blocks_and_a_row_without_edges
    values = np.random.default_rng(0).normal(size=(3, 5))
    results = []
    for matrix_type in (SparseEdgeMatrix, BlockEdgeMatrix):
        matrix = matrix_type.from_edge_positions(
            rows=entries.rows,
            columns=entries.columns,
            shape=MatrixShape2D(number_of_rows=5, number_of_columns=5),
        )
        stored = matrix.stored_values(entries=entries, padding=0.0)
        results.append(
            matrix.reduce_by_row(
                values=matrix.values_of_columns(values=values) + stored,
                reduction=reduction,
            )
        )
    np.testing.assert_allclose(results[1], results[0])


def test_stored_values_follow_their_edges(
    rows_of_two_blocks_and_a_row_without_edges: SparseEntries,
):
    """
    The value of every edge read back is the value given for it, whatever order the
    entries were given in.
    """
    entries = rows_of_two_blocks_and_a_row_without_edges
    matrix = BlockEdgeMatrix.from_edge_positions(
        rows=entries.rows,
        columns=entries.columns,
        shape=MatrixShape2D(number_of_rows=5, number_of_columns=5),
    )
    edge_values = matrix.edge_values(
        stored=matrix.stored_values(entries=entries, padding=0.0)
    )
    expected = {
        (int(row), int(column)): value
        for row, column, value in zip(entries.rows, entries.columns, entries.data)
    }
    assert {
        (int(row), int(column)): value
        for row, column, value in zip(matrix.rows, matrix.columns, edge_values)
    } == expected


@pytest.fixture
def sums_of_a_region_graph() -> BlockEdgeMatrix:
    """
    Four regions of three sums, every sum mixing the nine products of its region, the
    products of the regions laid out one region after another.
    """
    regions, sums_per_region, products_per_region = 4, 3, 9
    rows = np.repeat(np.arange(regions * sums_per_region), products_per_region)
    columns = np.repeat(
        np.arange(regions), sums_per_region * products_per_region
    ) * products_per_region + np.tile(
        np.arange(products_per_region), regions * sums_per_region
    )
    return BlockEdgeMatrix.from_edge_positions(
        rows=rows,
        columns=columns,
        shape=MatrixShape2D(
            number_of_rows=regions * sums_per_region,
            number_of_columns=regions * products_per_region,
        ),
    )


def test_sums_of_one_shape_are_one_stack(sums_of_a_region_graph: BlockEdgeMatrix):
    """
    Sums like those of a region graph, every one mixing all products of its region, are
    stacked into a single stack of one block per region.
    """
    [stack] = sums_of_a_region_graph.stacks
    assert stack.block_rows.shape == (4, 3)
    assert stack.block_columns.shape == (4, 9)


def test_blocks_of_consecutive_regions_have_contiguous_columns(
    sums_of_a_region_graph: BlockEdgeMatrix,
    rows_of_two_blocks_and_a_row_without_edges: SparseEntries,
):
    """
    The stack of a region graph's sums reads the columns of its blocks as one range, as
    does a block of the columns 1 and 2, while the block of the columns 0, 3 and 4 skips
    some.
    """
    entries = rows_of_two_blocks_and_a_row_without_edges
    scattered = BlockEdgeMatrix.from_edge_positions(
        rows=entries.rows,
        columns=entries.columns,
        shape=MatrixShape2D(number_of_rows=5, number_of_columns=5),
    )
    [stack] = sums_of_a_region_graph.stacks
    assert stack.has_contiguous_columns
    assert {
        tuple(stack.block_columns[0].tolist()): stack.has_contiguous_columns
        for stack in scattered.stacks
    } == {(1, 2): True, (0, 3, 4): False}


@pytest.mark.parametrize("reduction", list(RowReduction), ids=str)
@pytest.mark.parametrize(
    "combination", [None, RowReduction.SUM, RowReduction.PRODUCT], ids=str
)
def test_block_reduction_of_child_values_is_the_sparse_reduction(
    sums_of_a_region_graph: BlockEdgeMatrix,
    products_of_three_ranges: BlockEdgeMatrix,
    rows_of_two_blocks_and_a_row_without_edges: SparseEntries,
    reduction: RowReduction,
    combination: RowReduction | None,
):
    """
    Reducing the values of the children of every node, weighted by the values of their
    edges or not, gives what the sparse matrix of the same edges gives, whether the
    columns of the blocks are contiguous, scattered or the cross products of ranges.
    """
    entries = rows_of_two_blocks_and_a_row_without_edges
    scattered = BlockEdgeMatrix.from_edge_positions(
        rows=entries.rows,
        columns=entries.columns,
        shape=MatrixShape2D(number_of_rows=5, number_of_columns=5),
    )
    generator = np.random.default_rng(0)
    for block in (scattered, sums_of_a_region_graph, products_of_three_ranges):
        sparse = SparseEdgeMatrix.from_edge_positions(
            rows=block.rows, columns=block.columns, shape=block.shape
        )
        edge_entries = SparseEntries(
            data=generator.normal(size=block.number_of_edges),
            rows=block.rows,
            columns=block.columns,
        )
        values = generator.normal(size=(3, block.shape.number_of_columns))
        results = [
            matrix.reduce_child_values_by_row(
                values=values,
                reduction=reduction,
                weighting=(
                    None
                    if combination is None
                    else EdgeWeighting(
                        stored=matrix.stored_values(entries=edge_entries, padding=0.0),
                        combination=combination,
                    )
                ),
            )
            for matrix in (sparse, block)
        ]
        np.testing.assert_allclose(results[1], results[0])


def test_gradients_of_block_reduction_are_those_of_the_sparse_reduction(
    sums_of_a_region_graph: BlockEdgeMatrix,
):
    """
    The gradients of a log-weighted sum with respect to the values of the children and
    the weights of the edges are those the sparse matrix of the same edges gives.
    """
    block = sums_of_a_region_graph
    sparse = SparseEdgeMatrix.from_edge_positions(
        rows=block.rows, columns=block.columns, shape=block.shape
    )
    generator = np.random.default_rng(1)
    log_weights = generator.normal(size=block.number_of_edges)
    values = generator.normal(size=(5, block.shape.number_of_columns))

    def gradients(matrix: BlockEdgeMatrix | SparseEdgeMatrix) -> tuple:
        """
        :return: The gradients of the summed reduction by the values and the weights,
            in double precision.
        """

        def total(values: jnp.ndarray, log_weights: jnp.ndarray) -> jnp.ndarray:
            """
            :return: The sum of the log-weighted sums of all nodes and rows.
            """
            return jnp.sum(
                matrix.reduce_child_values_by_row(
                    values=values,
                    reduction=RowReduction.LOG_SUM_EXP,
                    weighting=EdgeWeighting(
                        stored=log_weights, combination=RowReduction.SUM
                    ),
                )
            )

        return jax.grad(total, argnums=(0, 1))(
            jnp.asarray(values), jnp.asarray(log_weights)
        )

    with jax.enable_x64(True):
        for expected, result in zip(gradients(sparse), gradients(block)):
            np.testing.assert_allclose(np.asarray(result), np.asarray(expected))


# %% cross products of ranges


def cross_product_edges(*, ranges: CrossProductRanges) -> BlockEdgeMatrix:
    """
    :param ranges: The ranges whose cross products the rows are.
    :return: The matrix with one row per combination of one column of every range of a
        group, the rows in the order of the groups and the combinations.
    """
    block_columns = ranges.block_columns
    number_of_blocks, ranges_per_group = block_columns.shape
    return BlockEdgeMatrix.from_edge_positions(
        rows=np.repeat(np.arange(number_of_blocks), ranges_per_group),
        columns=block_columns.reshape(-1),
        shape=MatrixShape2D(
            number_of_rows=number_of_blocks,
            number_of_columns=int(block_columns.max()) + 1,
        ),
    )


@pytest.fixture
def products_of_three_ranges() -> BlockEdgeMatrix:
    """
    Two groups of three ranges of two columns, every row the product of one column of
    every range of its group.
    """
    return cross_product_edges(
        ranges=CrossProductRanges(
            first_columns=np.array([[2, 4, 6], [8, 10, 12]]), columns_per_range=2
        )
    )


def test_cross_products_of_ranges_list_every_combination_in_order():
    """
    The columns of the blocks of two groups of two ranges of two columns combine every
    column of the first range of a group with every column of its second range.
    """
    ranges = CrossProductRanges(
        first_columns=np.array([[1, 3], [5, 7]]), columns_per_range=2
    )
    assert ranges.block_columns.tolist() == [
        [1, 3],
        [1, 4],
        [2, 3],
        [2, 4],
        [5, 7],
        [5, 8],
        [6, 7],
        [6, 8],
    ]


@pytest.mark.parametrize(
    "first_columns",
    [
        np.array([[2, 6], [10, 14], [18, 22]]),
        np.array([[2, 6, 10], [14, 18, 22], [26, 30, 34]]),
        np.array([[20, 0], [5, 9], [0, 9]]),
        np.array([[20, 0, 9], [0, 9, 24]]),
    ],
    ids=["adjacent_pairs", "adjacent_triples", "scattered_pairs", "scattered_triples"],
)
def test_rows_that_combine_every_column_of_ranges_are_found_as_cross_products(
    first_columns: np.ndarray, array_backend: ModuleType
):
    """
    A stack of single rows that combine one column of every range of a group, every
    combination once, reports those ranges, wherever they start and whether or not
    groups share them, and adds up the values of their columns.
    """
    ranges = CrossProductRanges(first_columns=first_columns, columns_per_range=4)
    matrix = cross_product_edges(ranges=ranges)
    [stack] = matrix.stacks
    found = stack.cross_product_ranges
    assert found.columns_per_range == ranges.columns_per_range
    np.testing.assert_array_equal(found.first_columns, ranges.first_columns)

    values = np.random.default_rng(0).normal(size=(5, matrix.shape.number_of_columns))
    sums = matrix.reduce_child_values_by_row(
        values=array_backend.asarray(values), reduction=RowReduction.SUM
    )
    np.testing.assert_allclose(
        np.asarray(sums), values[:, ranges.block_columns].sum(axis=-1), rtol=1e-5
    )


def test_blocks_that_are_not_cross_products_report_none(
    sums_of_a_region_graph: BlockEdgeMatrix,
    rows_of_two_blocks_and_a_row_without_edges: SparseEntries,
):
    """
    Blocks of several rows, single rows whose columns skip some of their range or miss a
    combination, and a single row of many columns are no cross products of ranges.
    """
    entries = rows_of_two_blocks_and_a_row_without_edges
    scattered = BlockEdgeMatrix.from_edge_positions(
        rows=entries.rows,
        columns=entries.columns,
        shape=MatrixShape2D(number_of_rows=5, number_of_columns=5),
    )
    incomplete = BlockEdgeMatrix.from_edge_positions(
        rows=np.array([0, 0, 1, 1, 2, 2]),
        columns=np.array([0, 2, 0, 3, 1, 2]),
        shape=MatrixShape2D(number_of_rows=3, number_of_columns=4),
    )
    one_wide_row = BlockEdgeMatrix.from_edge_positions(
        rows=np.zeros(100, dtype=np.int64),
        columns=np.arange(100),
        shape=MatrixShape2D(number_of_rows=1, number_of_columns=100),
    )
    stacks = (
        sums_of_a_region_graph.stacks
        + scattered.stacks
        + incomplete.stacks
        + one_wide_row.stacks
    )
    assert [stack.cross_product_ranges for stack in stacks] == [None] * len(stacks)


# %% log-weighted sums of impossible values


def test_log_weighted_sums_of_impossible_children_or_edges_are_impossible(
    sums_of_a_region_graph: BlockEdgeMatrix,
):
    """
    A log-weighted sum whose children or edges all have zero probability has zero
    probability, and one with some impossible children or edges the sum of the rest, as
    the sparse matrix of the same edges gives.
    """
    block = sums_of_a_region_graph
    sparse = SparseEdgeMatrix.from_edge_positions(
        rows=block.rows, columns=block.columns, shape=block.shape
    )
    generator = np.random.default_rng(2)
    log_weights = generator.normal(size=block.number_of_edges)
    log_weights[: 2 * 9] = -np.inf
    log_weights[2 * 9 + 3] = -np.inf
    values = generator.normal(size=(2, block.shape.number_of_columns))
    values[0, 9:18] = -np.inf
    values[1, 20] = -np.inf
    results = [
        matrix.reduce_child_values_by_row(
            values=values,
            reduction=RowReduction.LOG_SUM_EXP,
            weighting=EdgeWeighting(
                stored=matrix.stored_values(
                    entries=SparseEntries(
                        data=log_weights, rows=block.rows, columns=block.columns
                    ),
                    padding=-np.inf,
                ),
                combination=RowReduction.SUM,
            ),
        )
        for matrix in (sparse, block)
    ]
    np.testing.assert_allclose(results[1], results[0])


# %% children with one parent


@pytest.fixture
def products_with_children_of_their_own() -> BlockEdgeMatrix:
    """
    Nodes 2 and 0 have two children, node 3 has three and node 1 has none, their
    children scattered over the columns and none of them shared.
    """
    return BlockEdgeMatrix.from_edge_positions(
        rows=np.array([2, 0, 3, 3, 0, 2, 3]),
        columns=np.arange(7),
        shape=MatrixShape2D(number_of_rows=4, number_of_columns=7),
    )


def test_every_child_knows_its_only_parent(
    products_with_children_of_their_own: BlockEdgeMatrix,
):
    """
    The only parent of every column is the row of its one edge.
    """
    matrix = products_with_children_of_their_own
    np.testing.assert_array_equal(matrix.only_parents[matrix.columns], matrix.rows)


def test_shared_children_have_no_only_parent(sums_of_a_region_graph: BlockEdgeMatrix):
    """
    A matrix with a column of several edges reports no only parents.
    """
    assert sums_of_a_region_graph.only_parents is None


def test_a_column_without_an_edge_has_no_only_parent():
    """
    A matrix with a column without an edge reports no only parents.
    """
    matrix = BlockEdgeMatrix.from_edge_positions(
        rows=np.array([0, 0]),
        columns=np.array([0, 2]),
        shape=MatrixShape2D(number_of_rows=1, number_of_columns=3),
    )
    assert matrix.only_parents is None


@pytest.mark.parametrize("batch_shape", [(), (5,)], ids=["one row", "rows"])
def test_sums_of_children_with_one_parent_are_the_sparse_reduction(
    products_with_children_of_their_own: BlockEdgeMatrix,
    batch_shape: tuple[int, ...],
    array_backend: ModuleType,
):
    """
    Adding children to their only parent gives the sums of the sparse matrix, impossible
    for a node with an impossible child and zero for a node without children.
    """
    block = products_with_children_of_their_own
    sparse = SparseEdgeMatrix.from_edge_positions(
        rows=block.rows, columns=block.columns, shape=block.shape
    )
    values = np.random.default_rng(5).normal(size=batch_shape + (7,))
    values[..., 3] = -np.inf

    result = block.reduce_child_values_by_row(
        values=array_backend.asarray(values), reduction=RowReduction.SUM
    )

    np.testing.assert_allclose(
        np.asarray(result),
        sparse.reduce_child_values_by_row(values=values, reduction=RowReduction.SUM),
        rtol=1e-5,
    )


def test_the_gradient_of_a_child_is_that_of_its_only_parent(
    products_with_children_of_their_own: BlockEdgeMatrix,
):
    """
    In jax and torch, every child gets the gradient of the one sum it is part of.
    """
    torch = pytest.importorskip("torch")
    matrix = products_with_children_of_their_own
    values = np.random.default_rng(6).normal(size=(2, 7)).astype(np.float32)
    factors = np.array([2.0, 3.0, 5.0, 7.0], dtype=np.float32)
    expected = np.broadcast_to(factors[matrix.only_parents], values.shape)

    by_jax = jax.grad(
        lambda children: jnp.sum(
            matrix.reduce_child_values_by_row(
                values=children, reduction=RowReduction.SUM
            )
            * factors
        )
    )(jnp.asarray(values))
    children = torch.tensor(values, requires_grad=True)
    sums = matrix.reduce_child_values_by_row(
        values=children, reduction=RowReduction.SUM
    )
    (sums * torch.tensor(factors)).sum().backward()

    np.testing.assert_allclose(np.asarray(by_jax), expected)
    np.testing.assert_allclose(children.grad.numpy(), expected)


# %% log-weighted means


def stored_log_weights(*, matrix: EdgeMatrix, entries: SparseEntries) -> np.ndarray:
    """
    :param matrix: A matrix with an edge for every entry.
    :param entries: The log-weight of every edge.
    :return: The log-weights as the matrix stores them.
    """
    return matrix.stored_values(entries=entries, padding=-np.inf)


@pytest.mark.parametrize(
    "matrix_type", [BlockEdgeMatrix, DenseEdgeMatrix, SparseEdgeMatrix]
)
def test_log_weighted_means_normalize_the_weights_of_every_row(
    matrix_type: type[EdgeMatrix],
    sums_of_a_region_graph: BlockEdgeMatrix,
    array_backend: ModuleType,
):
    """
    The log-weighted mean of a row is the logarithm of the mean of its children under
    its normalized weights, and impossible where no weight or no weighted child is
    possible.
    """
    block = sums_of_a_region_graph
    generator = np.random.default_rng(3)
    log_weights = generator.normal(size=block.number_of_edges)
    log_weights[:9] = -np.inf
    values = generator.normal(size=(3, block.shape.number_of_columns))
    values[0, 9:18] = -np.inf
    weights = np.zeros(block.shape.to_tuple())
    weights[block.rows, block.columns] = np.exp(log_weights)
    weights[1:] /= weights[1:].sum(axis=1, keepdims=True)
    with np.errstate(divide="ignore"):
        expected = np.log(np.exp(values) @ weights.T)

    matrix = matrix_type.from_edge_positions(
        rows=block.rows, columns=block.columns, shape=block.shape
    )
    result = matrix.log_weighted_means_by_row(
        values=array_backend.asarray(values),
        log_weights=array_backend.asarray(
            stored_log_weights(
                matrix=matrix,
                entries=SparseEntries(
                    data=log_weights, rows=block.rows, columns=block.columns
                ),
            )
        ),
    )

    np.testing.assert_allclose(np.asarray(result), expected, rtol=1e-5)


def gradients_of_log_weighted_means(
    *, matrix: EdgeMatrix, values: np.ndarray, log_weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """
    :return: The gradients of the sum of the possible log-weighted means by the values
        and by the log-weights, in double precision.
    """

    def total(values: jnp.ndarray, log_weights: jnp.ndarray) -> jnp.ndarray:
        """
        :return: The sum of the possible log-weighted means.
        """
        means = matrix.log_weighted_means_by_row(values=values, log_weights=log_weights)
        return jnp.sum(jnp.where(jnp.isfinite(means), means, 0.0))

    with jax.enable_x64(True):
        by_values, by_log_weights = jax.grad(total, argnums=(0, 1))(
            jnp.asarray(values), jnp.asarray(log_weights)
        )
        return np.asarray(by_values), np.asarray(by_log_weights)


def test_gradients_of_log_weighted_means_are_those_of_the_sparse_matrix(
    sums_of_a_region_graph: BlockEdgeMatrix,
):
    """
    The gradients by the children and the weights are the same for block and sparse
    edges.
    """
    block = sums_of_a_region_graph
    sparse = SparseEdgeMatrix.from_edge_positions(
        rows=block.rows, columns=block.columns, shape=block.shape
    )
    generator = np.random.default_rng(4)
    log_weights = generator.normal(size=block.number_of_edges)
    values = generator.normal(size=(3, block.shape.number_of_columns))

    expected, result = (
        gradients_of_log_weighted_means(
            matrix=matrix, values=values, log_weights=log_weights
        )
        for matrix in (sparse, block)
    )

    np.testing.assert_allclose(result[0], expected[0])
    np.testing.assert_allclose(result[1], expected[1], atol=1e-12)


def test_a_row_without_a_possible_weight_leaves_the_gradients_finite(
    sums_of_a_region_graph: BlockEdgeMatrix,
):
    """
    A row of a block whose weights are all impossible adds nothing to the gradients.
    """
    block = sums_of_a_region_graph
    generator = np.random.default_rng(4)
    log_weights = generator.normal(size=block.number_of_edges)
    log_weights[:9] = -np.inf
    values = generator.normal(size=(3, block.shape.number_of_columns))

    by_values, by_log_weights = gradients_of_log_weighted_means(
        matrix=block, values=values, log_weights=log_weights
    )

    assert np.all(np.isfinite(by_values))
    np.testing.assert_array_equal(by_log_weights[:9], 0.0)


# %% log-weighted means of cross products


def mixtures_of_groups(
    *, ranges: CrossProductRanges, groups_per_block: int
) -> BlockEdgeMatrix:
    """
    :param ranges: The ranges of factors whose products are mixed.
    :param groups_per_block: How many groups of products every block mixes.
    :return: The matrix with two nodes per block, each mixing every product of the
        groups of its block.
    """
    columns_per_block = groups_per_block * ranges.combinations_per_group
    number_of_columns = ranges.number_of_groups * ranges.combinations_per_group
    number_of_nodes = 2 * number_of_columns // columns_per_block
    nodes = np.arange(number_of_nodes)
    first_columns = nodes // 2 * columns_per_block
    return BlockEdgeMatrix.from_edge_positions(
        rows=np.repeat(nodes, columns_per_block),
        columns=(first_columns[:, None] + np.arange(columns_per_block)).reshape(-1),
        shape=MatrixShape2D(
            number_of_rows=number_of_nodes, number_of_columns=number_of_columns
        ),
    )


@pytest.fixture(
    params=[
        np.arange(0, 24, 3).reshape(4, 2),
        np.arange(0, 36, 3).reshape(4, 3),
        np.array([[12, 0], [3, 6], [6, 15], [20, 9]]),
    ],
    ids=["pairs", "triples", "scattered_pairs"],
)
def ranges_of_factors(request) -> CrossProductRanges:
    """
    Four groups of two or three ranges of three factors, the ranges one after another or
    anywhere.
    """
    return CrossProductRanges(first_columns=request.param, columns_per_range=3)


@pytest.fixture
def log_factors(ranges_of_factors: CrossProductRanges) -> np.ndarray:
    """
    The logarithms of the factors in four rows: ordinary ones; ones whose groups differ
    by more than the exponent range of a float; one impossible factor and one impossible
    range; only impossible factors.
    """
    factors = np.random.default_rng(7).normal(
        size=(4, int(ranges_of_factors.columns.max()) + 1)
    )
    first_group, second_group = ranges_of_factors.first_columns[:2]
    for first_column in first_group:
        factors[1, first_column : first_column + 3] -= 2000.0
    factors[2, first_group[0]] = -np.inf
    factors[2, second_group[0] : second_group[0] + 3] = -np.inf
    factors[3] = -np.inf
    return factors


@pytest.mark.parametrize("groups_per_block", [1, 2, 4])
def test_log_weighted_means_of_cross_products_are_those_of_the_products(
    ranges_of_factors: CrossProductRanges,
    log_factors: np.ndarray,
    groups_per_block: int,
    array_backend: ModuleType,
):
    """
    Multiplying the factors gives the log-weighted means of the products, whether a
    block mixes one group of products or several.
    """
    products = cross_product_edges(ranges=ranges_of_factors)
    matrix = mixtures_of_groups(
        ranges=ranges_of_factors, groups_per_block=groups_per_block
    )
    log_weights = np.random.default_rng(8).normal(size=matrix.number_of_edges)
    log_weights[:2] = -np.inf

    result = matrix.mixture_of_cross_products(factor_edges=products).log_weighted_means(
        log_factors=array_backend.asarray(log_factors),
        log_weights=array_backend.asarray(log_weights),
    )

    expected = matrix.log_weighted_means_by_row(
        values=products.reduce_child_values_by_row(
            values=log_factors, reduction=RowReduction.SUM
        ),
        log_weights=log_weights,
    )
    np.testing.assert_allclose(np.asarray(result), expected, rtol=1e-5)


def test_gradients_of_means_of_cross_products_are_those_of_the_products(
    ranges_of_factors: CrossProductRanges, log_factors: np.ndarray
):
    """
    The gradients by the factors and the weights are those of the means of the products,
    impossible factors included.
    """
    products = cross_product_edges(ranges=ranges_of_factors)
    matrix = mixtures_of_groups(ranges=ranges_of_factors, groups_per_block=2)
    mixture = matrix.mixture_of_cross_products(factor_edges=products)
    log_weights = np.random.default_rng(8).normal(size=matrix.number_of_edges)

    def total_by_factors(
        log_factors: jnp.ndarray, log_weights: jnp.ndarray
    ) -> jnp.ndarray:
        """
        :return: The sum of the possible means, the factors multiplied.
        """
        means = mixture.log_weighted_means(
            log_factors=log_factors, log_weights=log_weights
        )
        return jnp.sum(jnp.where(jnp.isfinite(means), means, 0.0))

    def total_by_products(
        log_factors: jnp.ndarray, log_weights: jnp.ndarray
    ) -> jnp.ndarray:
        """
        :return: The sum of the possible means, the logarithms of the factors added.
        """
        means = matrix.log_weighted_means_by_row(
            values=products.reduce_child_values_by_row(
                values=log_factors, reduction=RowReduction.SUM
            ),
            log_weights=log_weights,
        )
        return jnp.sum(jnp.where(jnp.isfinite(means), means, 0.0))

    with jax.enable_x64(True):
        results, expected = (
            jax.grad(total, argnums=(0, 1))(
                jnp.asarray(log_factors), jnp.asarray(log_weights)
            )
            for total in (total_by_factors, total_by_products)
        )
        for result, reference in zip(results, expected):
            assert np.all(np.isfinite(np.asarray(result)))
            np.testing.assert_allclose(
                np.asarray(result), np.asarray(reference), atol=1e-12
            )


@pytest.mark.parametrize("factor_edges_type", [SparseEdgeMatrix, BlockEdgeMatrix])
def test_mixtures_read_only_the_cross_products_they_mix(
    factor_edges_type: type[EdgeMatrix], array_backend: ModuleType
):
    """
    Nodes that mix one or two groups of cross products multiply the factors of those,
    though other products with another number of factors are between them.
    """
    ranges = CrossProductRanges(
        first_columns=np.array([[6, 0], [3, 9], [0, 9]]), columns_per_range=3
    )
    factors_of_products = ranges.block_columns.tolist()
    factors_of_products.insert(9, [1, 4, 7])
    factors_of_products.append([2, 5])
    products = factor_edges_type.from_edge_positions(
        rows=np.repeat(
            np.arange(len(factors_of_products)),
            [len(factor) for factor in factors_of_products],
        ),
        columns=np.concatenate(factors_of_products),
        shape=MatrixShape2D(
            number_of_rows=len(factors_of_products), number_of_columns=12
        ),
    )
    matrix = BlockEdgeMatrix.from_edge_positions(
        rows=np.repeat([0, 1], [18, 9]),
        columns=np.concatenate([np.arange(10, 28), np.arange(9)]),
        shape=MatrixShape2D(
            number_of_rows=2, number_of_columns=len(factors_of_products)
        ),
    )
    log_factors = np.random.default_rng(3).normal(size=(5, 12))
    log_weights = np.random.default_rng(4).normal(size=matrix.number_of_edges)

    result = matrix.mixture_of_cross_products(factor_edges=products).log_weighted_means(
        log_factors=array_backend.asarray(log_factors),
        log_weights=array_backend.asarray(log_weights),
    )

    expected = matrix.log_weighted_means_by_row(
        values=products.reduce_child_values_by_row(
            values=log_factors, reduction=RowReduction.SUM
        ),
        log_weights=log_weights,
    )
    np.testing.assert_allclose(np.asarray(result), expected, rtol=1e-5)


def test_a_matrix_that_mixes_parts_of_groups_mixes_no_cross_products(
    ranges_of_factors: CrossProductRanges,
):
    """
    A block that mixes less than a whole group of products needs every product.
    """
    products = cross_product_edges(ranges=ranges_of_factors)
    number_of_products = products.shape.number_of_rows
    matrix = BlockEdgeMatrix.from_edge_positions(
        rows=np.arange(number_of_products) // 3,
        columns=np.arange(number_of_products),
        shape=MatrixShape2D(
            number_of_rows=number_of_products // 3,
            number_of_columns=number_of_products,
        ),
    )
    assert matrix.mixture_of_cross_products(factor_edges=products) is None
