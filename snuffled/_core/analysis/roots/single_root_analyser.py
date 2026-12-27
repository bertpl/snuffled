from functools import cached_property

import numpy as np

from snuffled._core.analysis.sampling import RandomSubIntervals, SamplesAroundRoot
from snuffled._core.models import AnalysisScales, RootProperty, SnuffledRootProperties
from snuffled._core.utils.constants import LOG2_OF_ZERO

# At this difference in log2(|f|) between the 2 sides of a root, the asymmetry is half of its maximum.
_LOG2_DIFFERENCE_AT_HALF_ASYMMETRY = 8.0

# At this difference between log2(|f|) at a sample and the straight line through the 2 neighboring samples, the
# irregularity is half of its maximum.
_LOG2_DIFFERENCE_AT_HALF_IRREGULARITY = 1.0


class SingleRootAnalyser:
    """`SingleRootAnalyser` computes a value for each `RootProperty` of 1 root.

    A halving is a range of distances to the root whose far end is twice its near end. The neighborhood of the root
    runs from a distance of `dx` to a distance of `AnalysisScales.boundary`.

    A solver that halves its interval in every iteration passes through each halving in the neighborhood once.

    The function is sampled around the root in 1 or more passes, which differ only in the random places of the samples.

    IRREGULAR and ASYMMETRIC are averages over the halvings in the neighborhood, and so is a part of FLAT and STEEP.
    These averages grow with the number of iterations that the property affects.

    The average for IRREGULAR leaves out the halving closest to the root. The irregularity compares a sample with the
    samples in the 2 neighboring halvings, and no sample lies between that halving and the root. If that halving counted
    as 0, no function could reach a score of 1.

    FLAT and STEEP follow from the exponent p, with which |f| grows as distance**p on 1 side of the root:

    - p > 1 for a flat root;
    - p = 1 for a line;
    - 0 < p < 1 for a steep root;
    - p = 0 for a step;
    - p < 0 for a pole.

    The flatness is 1 - 1/p for p > 1, and the steepness is 1 - p for p < 1, limited to 1. FLAT and STEEP each average
    2 parts per side of the root:

    - The local part, `flat_locally` or `steep_locally`, is computed from the p of each halving in the neighborhood.
    - The global part, `flat_globally` or `steep_globally`, is computed from a single p, which says how |f| grows from
      the neighborhood to the rest of the interval on that side. The global part shows a root that is flat or steep
      compared with the rest of f, even if f looks like a line everywhere in the neighborhood.

    DISCONTINUOUS follows from the ratio of |f| at the distance `dx` to |f| at the end of the neighborhood, which says
    how much of the movement of f happens within `dx`. The same ratio lowers STEEP, so that a step doesn't count as a
    steep root.

    IRREGULAR follows from how far log2(|f|) lies from a straight line against log2(distance), and ASYMMETRIC from the
    difference in log2(|f|) between the 2 sides.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(
        self,
        samples_around_root: SamplesAroundRoot,
        random_sub_intervals: RandomSubIntervals,
        analysis_scales: AnalysisScales,
    ) -> None:
        """Set up the analysis of 1 root.

        Args:
            samples_around_root: The samples around the root. Their far distance, at which each side has 1 sample unless
                the side ends earlier, must be `AnalysisScales.boundary`.
            random_sub_intervals: The samples that describe the rest of the interval.
            analysis_scales: Sets the size of the neighborhood of the root.
        """
        self._samples_around_root = samples_around_root
        self._random_sub_intervals = random_sub_intervals
        self._analysis_scales = analysis_scales

    # --------------------------------------------------------------------------
    #  Main API
    # --------------------------------------------------------------------------
    def extract_all(self) -> SnuffledRootProperties:
        """Return the value of the root for each `RootProperty`, averaged over the passes, halvings and sides.

        The value for DISCONTINUOUS doesn't include the correction for irregular roots, which `RootsAnalyser` applies
        to the average over all roots.
        """
        values = {
            RootProperty.IRREGULAR: self._compute_irregular_per_halving(),
            RootProperty.FLAT: self._compute_flat_per_halving(),
            RootProperty.STEEP: self._compute_steep_per_halving(),
            RootProperty.DISCONTINUOUS: self._compute_discontinuous_per_side()[:, np.newaxis],
            RootProperty.ASYMMETRIC: self._compute_asymmetric_per_halving()[:, np.newaxis],
        }
        return SnuffledRootProperties(
            [
                self._average_over_neighborhood(
                    values[prop], is_closest_halving_included=(prop != RootProperty.IRREGULAR)
                )
                for prop in RootProperty
            ]
        )

    # --------------------------------------------------------------------------
    #  Values per side or per halving
    # --------------------------------------------------------------------------
    def _compute_flat_per_halving(self) -> np.ndarray:
        """Return the average of the local and the global flatness, per pass, side and halving."""
        flat_locally = self._compute_flatness(self._local_exponents)
        flat_globally = self._compute_flatness(self._global_exponents)
        return self._average_with_global_part(flat_locally, flat_globally)

    def _compute_steep_per_halving(self) -> np.ndarray:
        """Return the average of the local and the global steepness, lowered for a step, per pass, side and halving."""
        steep_locally = self._compute_steepness(self._local_exponents)
        steep_globally = self._compute_steepness(self._global_exponents)
        # the ratio is limited to 1, because the ratio of a pole is above 1 and would make the factor below negative
        limited_abs_fx_ratio_dx_to_far = np.exp2(np.minimum(self._log2_abs_fx_ratio_dx_to_far, 0.0))
        return self._average_with_global_part(steep_locally, steep_globally) * (
            1.0 - limited_abs_fx_ratio_dx_to_far[:, np.newaxis]
        )

    def _compute_discontinuous_per_side(self) -> np.ndarray:
        """Return r / (1 + r) per side, where r is |f| at the distance dx divided by |f| at the far distance.

        The result is close to 0 for a line, 0.5 for a step, and approaches 1 for a strong pole.
        """
        # 1 / (1 + 1/r) is the same value, but stays finite if r is infinite; the overflow of a very large 1/r gives 0
        with np.errstate(over="ignore"):
            return 1.0 / (1.0 + np.exp2(-self._log2_abs_fx_ratio_dx_to_far))

    def _compute_irregular_per_halving(self) -> np.ndarray:
        """Return d/(d+h) per pass, side and halving, where d is how far log2(|f|) lies from a straight line.

        The line connects the samples in the 2 neighboring halvings, and h is `_LOG2_DIFFERENCE_AT_HALF_IRREGULARITY`.

        The irregularity is 0 at the first and last sample of a side, and where f is exactly 0 at the sample or at
        either of its 2 neighbors.
        """
        # the axis for the sides lets the distances, which are the same on both sides, broadcast to the shape of y
        x = self._samples_around_root.log2_distances_in_dx[:, np.newaxis]
        y = self._samples_around_root.log2_abs_fx
        is_sampled = self._samples_around_root.is_sampled
        difference_from_line = np.zeros_like(y)
        if y.shape[-1] >= 3:
            farther_weight = (x[..., 1:-1] - x[..., :-2]) / (x[..., 2:] - x[..., :-2])
            y_on_line = (1.0 - farther_weight) * y[..., :-2] + farther_weight * y[..., 2:]
            y_lowest = np.minimum(np.minimum(y[..., :-2], y[..., 1:-1]), y[..., 2:])
            # a side is sampled up to its end without gaps, so a sampled farther neighbor implies the other 2 samples
            is_usable = is_sampled[..., 2:] & (y_lowest > LOG2_OF_ZERO)
            difference_from_line[..., 1:-1] = np.where(is_usable, np.abs(y[..., 1:-1] - y_on_line), 0.0)
        return difference_from_line / (difference_from_line + _LOG2_DIFFERENCE_AT_HALF_IRREGULARITY)

    def _compute_asymmetric_per_halving(self) -> np.ndarray:
        """Return d/(d+h) per pass and halving, where d is the difference in log2(|f|) between the sides.

        h is `_LOG2_DIFFERENCE_AT_HALF_ASYMMETRY`. The asymmetry is 0 unless both sides have a sample.
        """
        left, right = np.moveaxis(self._samples_around_root.log2_abs_fx, 1, 0)
        has_both_samples = np.all(self._samples_around_root.is_sampled, axis=1)
        difference = np.where(has_both_samples, np.abs(left - right), 0.0)
        return difference / (difference + _LOG2_DIFFERENCE_AT_HALF_ASYMMETRY)

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    @cached_property
    def _local_exponents(self) -> np.ndarray:
        """Return the exponent p of each halving, per pass and side; a halving without a sample gets 1, as for a line.

        The exponent is the slope between the samples of the 2 neighboring halvings. The first and last sample of a side
        have only 1 neighbor, so the sample itself takes the place of the missing one.
        """
        y = self._samples_around_root.log2_abs_fx
        x = np.broadcast_to(self._samples_around_root.log2_distances_in_dx[:, np.newaxis], y.shape)
        is_sampled = self._samples_around_root.is_sampled

        i_halving = np.arange(y.shape[-1])
        i_nearer = np.maximum(i_halving - 1, 0)
        i_farther = np.minimum(i_halving + 1, y.shape[-1] - 1)
        has_farther = is_sampled[..., i_farther]
        x_farther = np.where(has_farther, x[..., i_farther], x)
        y_farther = np.where(has_farther, y[..., i_farther], y)

        exponents = np.ones_like(y)
        exponents[is_sampled] = self._compute_exponent(
            log2_distance_nearer=x[..., i_nearer][is_sampled],
            log2_abs_fx_nearer=y[..., i_nearer][is_sampled],
            log2_distance_farther=x_farther[is_sampled],
            log2_abs_fx_farther=y_farther[is_sampled],
        )
        return exponents

    @cached_property
    def _global_exponents(self) -> np.ndarray:
        """Return the exponent p between the neighborhood and the rest of the interval, per side.

        The exponent is the slope between 2 points:

        - The near point has the median distance and the median |f| of the samples in the neighborhood.
        - The typical point has the median distance and the median |f| of those end points of the random sub-intervals
          that lie beyond the neighborhood on the same side.

        The exponent is NaN if 1 of the 2 points is missing. The near point is missing if that side has no sample in the
        neighborhood. The typical point is missing if the root lies so close to
        the interval edge that no end of a random sub-interval lies on that side.
        """
        exponents = np.full(2, np.nan)
        for i_side, side in [(0, -1), (1, +1)]:
            near_point = self._samples_around_root.compute_median_point(
                side=side, max_distance=self._analysis_scales.boundary
            )
            typical_point = self._random_sub_intervals.compute_median_point(
                self._samples_around_root.root_x, side=side, min_distance=self._analysis_scales.boundary
            )
            if near_point is not None and typical_point is not None:
                exponents[i_side] = self._compute_exponent(
                    log2_distance_nearer=near_point.log2_distance,
                    log2_abs_fx_nearer=near_point.log2_abs_fx,
                    log2_distance_farther=typical_point.log2_distance,
                    log2_abs_fx_farther=typical_point.log2_abs_fx,
                )
        return exponents

    @cached_property
    def _log2_abs_fx_ratio_dx_to_far(self) -> np.ndarray:
        """Return log2(|f| at the distance dx / |f| at the far distance), per side.

        The result is -inf if f is 0 at the distance dx, also if f is 0 at both distances: a stretch of zeros around the
        root is not a step.
        """
        log2_abs_fx_at_distance_dx = self._samples_around_root.log2_abs_fx_at_distance_dx
        return np.where(
            log2_abs_fx_at_distance_dx == LOG2_OF_ZERO,
            -np.inf,
            log2_abs_fx_at_distance_dx - self._samples_around_root.log2_abs_fx_at_far_sample,
        )

    def _average_over_neighborhood(self, values: np.ndarray, *, is_closest_halving_included: bool) -> float:
        """Return the average over the halvings in the neighborhood of the root, and over the passes.

        At each halving, the values are averaged over the sides that lie inside the interval there. So if the root lies
        close to an interval edge, the side toward the other edge counts for more.

        Args:
            values: 1 value per pass, side and halving. An axis can be left out or have length 1 if the value is the
                same for all its elements.
            is_closest_halving_included: If False, the halving closest to the root counts neither in the weighted sum
                nor in the total weight of the average.

        Returns:
            The average, or 0.0 if no halving is left because the neighborhood ends inside the halving closest to the
            root.
        """
        is_start_in_interval = self._samples_around_root.is_start_in_interval
        values_per_halving = np.sum(values * is_start_in_interval, axis=-2) / np.sum(is_start_in_interval, axis=0)

        # the neighborhood ends inside a halving, whose weight is the fraction of it that lies inside the neighborhood
        n_halvings_in_neighborhood = self._analysis_scales.n_halvings_below_boundary
        weights = np.clip(n_halvings_in_neighborhood - np.arange(values_per_halving.shape[-1]), 0.0, 1.0)
        if is_closest_halving_included:
            total_weight = n_halvings_in_neighborhood
        else:
            weights[0] = 0.0
            total_weight = n_halvings_in_neighborhood - 1.0
            # the neighborhood is this short only for a dx so coarse that `FunctionSampler` rejects it
            if total_weight <= 0.0:
                return 0.0
        averages_per_pass = np.sum(weights * values_per_halving, axis=-1) / total_weight

        # rounding can put the average just above 1
        return min(float(np.mean(averages_per_pass)), 1.0)

    @staticmethod
    def _average_with_global_part(local_values: np.ndarray, global_values: np.ndarray) -> np.ndarray:
        """Return the average of each local value and its side's global value; a global value that is NaN is left out.

        Args:
            local_values: 1 value per pass, side and halving.
            global_values: 1 value per side; NaN for a side without a global part.
        """
        global_values = global_values[:, np.newaxis]
        return np.where(np.isnan(global_values), local_values, 0.5 * (local_values + global_values))

    @staticmethod
    def _compute_flatness(exponents: np.ndarray) -> np.ndarray:
        """Return 1 - 1/p, which is 0 for a line and approaches 1 as the root gets flatter; 0 for p < 1."""
        return 1.0 - 1.0 / np.maximum(exponents, 1.0)

    @staticmethod
    def _compute_steepness(exponents: np.ndarray) -> np.ndarray:
        """Return 1 - p, which is 0 for a line and 1 for a step, limited to values from 0 to 1."""
        return np.clip(1.0 - exponents, 0.0, 1.0)

    @staticmethod
    def _compute_exponent(
        *,
        log2_distance_nearer: np.ndarray | float,
        log2_abs_fx_nearer: np.ndarray | float,
        log2_distance_farther: np.ndarray | float,
        log2_abs_fx_farther: np.ndarray | float,
    ) -> np.ndarray:
        """Return the exponent p with which |f| grows as distance**p between 2 points on the same side of the root.

        The exponent is inf where f is exactly 0 at the nearer point, so that a stretch of zeros counts as infinitely
        flat.
        """
        slopes = (log2_abs_fx_farther - log2_abs_fx_nearer) / (log2_distance_farther - log2_distance_nearer)
        return np.where(log2_abs_fx_nearer == LOG2_OF_ZERO, np.inf, slopes)
