"""
Leaves of continuous variables whose density is piecewise linear, fitted to a smoothed
histogram of the values as in :cite:`molina2018mixed`.
"""

from __future__ import annotations

# %% imports
from dataclasses import dataclass

import numpy as np
from krrood.random_events.interval import Bound, SimpleInterval
from krrood.random_events.variable import Continuous
from sklearn.isotonic import IsotonicRegression

from krrood.probabilistic_models.learning.structure.continuous_leaf_fitting import (
    ContinuousLeafFitting,
)
from krrood.probabilistic_models.learning.structure.training_rows import TrainingRows
from krrood.probabilistic_models.distributions.linear_density import (
    LinearDensityDistribution,
)
from krrood.probabilistic_models.probabilistic_circuit.rx.probabilistic_circuit import (
    ProbabilisticCircuit,
    SumUnit,
    Unit,
    leaf,
)
from krrood.probabilistic_models.probabilistic_circuit.tensorized.array_types import (
    HostSampleValues,
)

# %% piecewise linear density


@dataclass(kw_only=True)
class PiecewiseLinearDensity:
    """
    The density that joins its knots by straight lines and is zero outside of them.
    """

    locations: HostSampleValues
    """
    The increasing locations of the knots.
    """

    densities: HostSampleValues
    """
    The non-negative density at every knot, zero at the first and the last.
    """

    def segment_masses(self) -> HostSampleValues:
        """
        :return: The area under the density between every two neighbouring knots.
        """
        return (self.densities[:-1] + self.densities[1:]) / 2 * np.diff(self.locations)

    def normalized(self) -> PiecewiseLinearDensity:
        """
        :return: The density scaled to an area of one.
        """
        return PiecewiseLinearDensity(
            locations=self.locations,
            densities=self.densities / self.segment_masses().sum(),
        )

    def subcircuit(
        self, *, circuit: ProbabilisticCircuit, variable: Continuous
    ) -> Unit:
        """
        :param circuit: The circuit to add the subcircuit to.
        :param variable: The variable of the density.
        :return: The mixture of the linear densities of the segments with mass,
            weighted by their mass; the one leaf if only one segment has mass.
        """
        masses = self.segment_masses()
        segments = np.flatnonzero(masses > 0)
        leaves = [
            leaf(
                self.segment_distribution(variable=variable, segment=int(segment)),
                circuit,
            )
            for segment in segments
        ]
        if len(leaves) == 1:
            return leaves[0]
        mixture = SumUnit(probabilistic_circuit=circuit)
        for segment, segment_leaf in zip(segments, leaves):
            mixture.add_subcircuit(
                subcircuit=segment_leaf,
                log_weight=float(np.log(masses[segment] / masses.sum())),
            )
        return mixture

    def segment_distribution(
        self, *, variable: Continuous, segment: int
    ) -> LinearDensityDistribution:
        """
        :param variable: The variable of the density.
        :param segment: The index of the segment, the index of its first knot.
        :return: The density on the segment, normalized; its interval is half-open but
            for the last segment's.
        """
        lower, upper = self.locations[segment], self.locations[segment + 1]
        slope = (self.densities[segment + 1] - self.densities[segment]) / (
            upper - lower
        )
        is_last = segment + 2 == len(self.locations)
        return LinearDensityDistribution(
            variable=variable,
            interval=SimpleInterval.from_data(
                lower=float(lower),
                upper=float(upper),
                left=Bound.CLOSED,
                right=Bound.CLOSED if is_last else Bound.OPEN,
            ),
            anchor=float(lower),
            height=float(self.densities[segment]),
            slope=float(slope),
        )


# %% fitting


@dataclass(kw_only=True)
class PiecewiseLinearLeafFitting(ContinuousLeafFitting):
    """
    Fits a piecewise linear density to values: its knots are the bin centers of a
    histogram, at the smoothed frequency per width, and zeros half a bin beyond its
    outer edges; bins only the pseudocount fills extend it to given bounds.
    """

    reaches_training_range: bool = True
    """
    Whether a leaf's histogram reaches the range of its variable in the training rows,
    so that rows between clusters stay possible.

    Otherwise it covers only the values the leaf is fitted to, which fits them better
    and leaves every other value impossible.
    """

    pseudocount: float = 1.0
    """
    The count added to every bin of the histogram, :math:`\\Delta` of
    :cite:`molina2018mixed`.
    """

    most_bins: int = 1000
    """
    The most bins over the values; more bins of numpy's ``auto`` rule become this many
    bins of equal width, as an outlier makes the rule's bins narrow over a wide range.
    """

    is_unimodal: bool = True
    """
    Whether the densities at the centers are replaced by their isotonic regression that
    rises up to the highest of them and falls after it, as in :cite:`molina2018mixed`.
    """

    def density(
        self,
        *,
        values: HostSampleValues,
        weights: HostSampleValues,
        lower: float,
        upper: float,
    ) -> PiecewiseLinearDensity:
        """
        :param values: The values of a continuous variable.
        :param weights: The weight of every value.
        :param lower: The bound the histogram reaches at least below.
        :param upper: The bound the histogram reaches at least above.
        :return: The fitted density; the bins over the values are those of numpy's
            ``auto`` rule, at most :attr:`most_bins` of them.
        """
        edges = np.histogram_bin_edges(values, bins="auto")
        if len(edges) > self.most_bins + 1:
            edges = np.histogram_bin_edges(values, bins=self.most_bins)
        edges = np.concatenate(
            [
                [lower] if lower < edges[0] else [],
                edges,
                [upper] if upper > edges[-1] else [],
            ]
        )
        counts, _ = np.histogram(values, bins=edges, weights=weights)
        widths = np.diff(edges)
        smoothed = (counts + self.pseudocount) / widths
        if self.is_unimodal:
            smoothed = self.unimodal_regression(densities=smoothed)
        return PiecewiseLinearDensity(
            locations=np.concatenate(
                [
                    edges[:1] - widths[0] / 2,
                    (edges[:-1] + edges[1:]) / 2,
                    edges[-1:] + widths[-1] / 2,
                ]
            ),
            densities=np.concatenate([[0.0], smoothed, [0.0]]),
        ).normalized()

    @staticmethod
    def unimodal_regression(*, densities: HostSampleValues) -> HostSampleValues:
        """
        :param densities: The densities at the centers of the bins.
        :return: The least squares fit that rises up to the highest density and falls
            after it.
        """
        mode = int(np.argmax(densities))
        positions = np.arange(len(densities))
        rising = IsotonicRegression(increasing=True).fit_transform(
            positions[: mode + 1], densities[: mode + 1]
        )
        falling = IsotonicRegression(increasing=False).fit_transform(
            positions[mode:], densities[mode:]
        )
        return np.concatenate([rising, falling[1:]])

    def leaf(
        self,
        *,
        circuit: ProbabilisticCircuit,
        training_rows: TrainingRows,
        column: int,
        values: HostSampleValues,
        weights: HostSampleValues,
    ) -> Unit:
        """
        The fitted density is positive over the range of the variable in the training
        rows if :attr:`reaches_training_range`, else over the range of the values.
        """
        if self.reaches_training_range:
            lower = float(training_rows.smallest_values[column])
            upper = float(training_rows.largest_values[column])
        else:
            lower, upper = float(values.min()), float(values.max())
        return self.density(
            values=values, weights=weights, lower=lower, upper=upper
        ).subcircuit(circuit=circuit, variable=training_rows.variables[column])
