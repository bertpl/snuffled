import math

import numpy as np

from snuffled._core.analysis.extraction import PropertyExtractor
from snuffled._core.analysis.sampling import RandomSubIntervalSampler, RootSurroundingsSampler, SamplesAroundRoot
from snuffled._core.models import FunctionProperty, SnuffledFunctionProperties
from snuffled._core.models.root_analysis import Root


class FunctionAnalyser(PropertyExtractor[SnuffledFunctionProperties]):
    """Extract the function properties of a sampled function."""

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(
        self, root_surroundings_sampler: RootSurroundingsSampler, random_sub_interval_sampler: RandomSubIntervalSampler
    ) -> None:
        """Set up the analysis of the function that both samplers sample; they must share 1 function sampler."""
        super().__init__(root_surroundings_sampler.function_sampler)
        self._root_surroundings_sampler = root_surroundings_sampler
        self._random_sub_interval_sampler = random_sub_interval_sampler

    # --------------------------------------------------------------------------
    #  Main Implementation
    # --------------------------------------------------------------------------
    def _new_named_array(self) -> SnuffledFunctionProperties:
        return SnuffledFunctionProperties()

    def extract_property(self, prop: str) -> float:
        match prop:
            case FunctionProperty.HIGH_DYNAMIC_RANGE:
                return self._extract_high_dynamic_range()
            case FunctionProperty.MANY_ZEROES:
                return self._extract_many_zeroes()
            case FunctionProperty.FLAT_INTERVALS:
                return self._extract_flat_intervals()
            case FunctionProperty.NON_MONOTONIC:
                return self._extract_non_monotonic()
            case FunctionProperty.NONLINEAR:
                return self._extract_nonlinear()
            case _:
                raise ValueError(f"Property {prop} not supported")

    # --------------------------------------------------------------------------
    #  Internal methods
    # --------------------------------------------------------------------------
    def _extract_high_dynamic_range(self) -> float:
        """Return where the number of doublings of f lies between that of a line and that of the steepest exponential.

        `RandomSubIntervals` defines these 3 numbers. The score is a position on a logarithmic scale that runs from 0
        for the line to 1 for the steepest exponential, and is limited to [0, 1].

        The function evaluations of a solver that is sensitive to this property grow in proportion to the number of
        doublings of f, so equal steps in the score multiply the evaluations by equal factors.
        """
        sub_intervals = self._random_sub_interval_sampler.random_sub_intervals
        d_avg_f = sub_intervals.d_avg_f
        d_avg_line = sub_intervals.d_avg_line
        d_avg_steepest_exp = sub_intervals.d_avg_steepest_exp

        # <= also returns 0 if every sub-interval is left out: all 3 averages are then 0, and the division below would
        # fail
        if d_avg_f <= d_avg_line:
            return 0.0

        return min(math.log(d_avg_f / d_avg_line) / math.log(d_avg_steepest_exp / d_avg_line), 1.0)

    def _extract_many_zeroes(self) -> float:
        """Return the `FunctionProperty.MANY_ZEROES` score, averaged also over the passes of `RootSurroundingsSampler`.

        The score is exactly 0 if the sample grid shows at most 1 sign change, because rounding noise around a single
        root could otherwise look like many roots.
        """
        if len(self.function_sampler.candidate_root_intervals) <= 1:
            return 0.0

        owned_interval_widths = [
            self._compute_width_of_interval_owned_by_root(root, samples)
            for root, samples_per_pass in zip(
                self.function_sampler.roots, self._root_surroundings_sampler.samples_per_root_and_pass, strict=True
            )
            for samples in samples_per_pass
        ]
        dx = self.function_sampler.dx
        whole_interval_width = self.function_sampler.x_max - self.function_sampler.x_min
        # Bisection takes log2(whole_interval_width / w) halvings to get from the whole interval to a width w. A width
        # below dx counts as dx, because the score only counts the halvings down to dx.
        n_halvings_to_owned_interval = np.log2(whole_interval_width / np.maximum(owned_interval_widths, dx))
        # rounding can put the ratio just above 1
        return min(float(np.mean(n_halvings_to_owned_interval)) / math.log2(whole_interval_width / dx), 1.0)

    def _extract_non_monotonic(self) -> float:
        """Return sqrt(average relative reversal of f / average relative reversal of random values), at most 1.

        `RandomSubIntervals` defines both averages. The square root is chosen so that raising the score by a fixed
        amount multiplies the function evaluations of a solver by a roughly fixed factor.
        """
        sub_intervals = self._random_sub_interval_sampler.random_sub_intervals
        ratio_to_random_values = (
            sub_intervals.avg_relative_reversal / sub_intervals.AVG_RELATIVE_REVERSAL_OF_RANDOM_VALUES
        )
        return min(math.sqrt(ratio_to_random_values), 1.0)

    def _extract_nonlinear(self) -> float:
        """Return the average relative deviation of f from a line, corrected for noise and limited to [0, 1].

        The corrected average is divided by the average relative deviation of the steepest exponential that stays within
        the range of float64, which gives that exponential a score of 1. `RandomSubIntervals` defines that exponential,
        the relative deviation, and the deviation that noise causes per reversal.
        """
        sub_intervals = self._random_sub_interval_sampler.random_sub_intervals
        avg_relative_deviation_caused_by_noise = (
            sub_intervals.RELATIVE_DEVIATION_FROM_LINE_PER_NOISE_REVERSAL * sub_intervals.frac_reversals
        )
        ratio_to_steepest_exp = (
            sub_intervals.avg_relative_deviation_from_line - avg_relative_deviation_caused_by_noise
        ) / sub_intervals.avg_relative_deviation_from_line_of_steepest_exp
        return min(max(ratio_to_steepest_exp, 0.0), 1.0)

    def _extract_flat_intervals(self) -> float:
        """Return the share of the random sub-intervals over which f doesn't change by more than rounding errors.

        The sub-intervals where f has opposite signs at the 2 ends are left out, as `RandomSubIntervals` explains.
        """
        return self._random_sub_interval_sampler.random_sub_intervals.frac_indistinguishable_ends_without_opposite_signs

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    def _compute_width_of_interval_owned_by_root(self, root: Root, samples: SamplesAroundRoot) -> float:
        """Return the width of the interval owned by `root`, which `FunctionProperty.MANY_ZEROES` defines.

        On each side, the interval ends halfway to the nearest other sign change, or at the edge of the whole interval.
        The sample grid misses sign changes that lie closer together than its samples, so this method also uses
        `samples`, which can show a nearer sign change.
        """
        nearest_sign_change_distances = np.minimum(
            self.function_sampler.compute_nearest_sign_change_distances(root), samples.first_wrong_sign_sample_distances
        )
        edge_distances = [root.x - self.function_sampler.x_min, self.function_sampler.x_max - root.x]
        return float(np.sum(np.minimum(0.5 * nearest_sign_change_distances, edge_distances)))
