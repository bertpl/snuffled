import sys
from dataclasses import dataclass, replace
from functools import cached_property
from typing import ClassVar

import numpy as np

from snuffled._core.utils.log2_abs import compute_log2_abs
from snuffled._core.utils.rounding_errors import are_indistinguishable

from .median_point import MedianPoint


@dataclass(frozen=True, eq=False, kw_only=True)
class RandomSubIntervals:
    """`RandomSubIntervals` holds random sub-intervals of the whole interval, and f at 3 points of each sub-interval.

    The 3 points are the 2 ends of a sub-interval and its inner point, which lies at a random place between them.

    The number of doublings of a sub-interval says how many times the smaller |f| at its 2 ends has to double to reach
    the larger one. The prefix `d_avg_` stands for the average number of doublings over the sub-intervals:
      - `d_avg_f` is that average for f.
      - `d_avg_line` is that average for a straight line.
      - `d_avg_steepest_exp` is that average for the steepest exponential that starts at 1 and stays within the range of
        float64.

    The line and the exponential are reference functions, with which f can be compared on the same sub-intervals.

    A sub-interval with an end at which f is exactly 0 is left out of all 3 averages, because its number of doublings is
    infinite. The averages are 0.0 if every sub-interval is left out.

    The relative reversal of a sub-interval says how far f moves in one direction and then back, compared to the size of
    f. `avg_relative_reversal` is the average over the sub-intervals, except those where f has opposite signs at the 2
    ends. `frac_reversals` is the share of all sub-intervals in which f reverses its direction.

    For each sub-interval, the relative deviation from a line says how far the movement of f is from that of a straight
    line.

    The relative deviation is the size of the difference between the relative place of the inner point, from 0 at the
    left end to 1 at the right end, and the share of the movement of f that happens before that point:
      - `avg_relative_deviation_from_line` is the average for f, over all sub-intervals.
      - `avg_relative_deviation_from_line_of_steepest_exp` is that average for the exponential that `d_avg_steepest_exp`
        describes.

    `frac_indistinguishable_ends_without_opposite_signs` says how much of f is constant: the share of the sub-intervals
    where the values of f at the 2 ends differ by no more than rounding errors. The sub-intervals where f has opposite
    signs at the 2 ends are left out.

    The signs of f are compared with those of a function with 1 root, by the share of all sub-intervals with opposite
    signs at the 2 ends:
      - `frac_opposite_signs_at_ends` is that share for f.
      - `max_frac_opposite_signs_at_ends_of_function_with_1_root` is the largest such share that a function with 1 root
        can have on the same sub-intervals.

    Each array has 1 value per sub-interval.
    """

    # AVG_RELATIVE_REVERSAL_OF_RANDOM_VALUES is the `avg_relative_reversal` of random values that all have the same sign
    # and whose sizes differ enormously. This average is the product of 2 factors:
    #   - The value at the inner point lies outside the 2 end values in 2 of 3 cases, because it is equally likely to be
    #     the lowest, the middle or the highest of the 3 values of a sub-interval.
    #   - The relative reversal is almost 1 in those cases: it is the difference between the inner value and the closest
    #     end value, divided by the sum of their sizes, and one of these 2 values is negligibly small next to the other.
    AVG_RELATIVE_REVERSAL_OF_RANDOM_VALUES: ClassVar[float] = 2 / 3

    # Noise raises `avg_relative_deviation_from_line`, because f at the inner point can lie between the 2 end values by
    # chance. RELATIVE_DEVIATION_FROM_LINE_PER_NOISE_REVERSAL is the total relative deviation that noise causes this
    # way, divided by the number of reversals that the same noise causes.
    #
    # The value holds for noise that is much larger than the movement that f would have in a sub-interval without that
    # noise, and whose values are spread evenly over a range of any size. The value is the product of 2 factors:
    #   - 1/2, because noise gives 1 sub-interval whose inner value lies between the end values for every 2 reversals.
    #     The inner value is equally likely to be the lowest, the middle or the highest of the 3 values, and f reverses
    #     its direction if the inner value is the lowest or the highest.
    #   - 1/3, because this is the average relative deviation of a sub-interval whose inner value lies between the end
    #     values. The share of the movement before the inner point and the relative place of that point are then 2
    #     independent random numbers between 0 and 1, and such numbers differ by 1/3 on average.
    RELATIVE_DEVIATION_FROM_LINE_PER_NOISE_REVERSAL: ClassVar[float] = (1 / 2) * (1 / 3)

    # FRAC_OPPOSITE_SIGNS_AT_ENDS_OF_RANDOM_SIGNS is the `frac_opposite_signs_at_ends` of values whose signs are random:
    # the signs at the 2 ends are equally likely to be the same or opposite.
    FRAC_OPPOSITE_SIGNS_AT_ENDS_OF_RANDOM_SIGNS: ClassVar[float] = 1 / 2

    # x_min and x_max are the ends of the whole interval
    x_min: float
    x_max: float
    x_left: np.ndarray
    x_right: np.ndarray
    x_inner: np.ndarray
    fx_left: np.ndarray
    fx_right: np.ndarray
    fx_inner: np.ndarray

    # --------------------------------------------------------------------------
    #  Main API
    # --------------------------------------------------------------------------
    @property
    def d_avg_f(self) -> float:
        """Return the average number of doublings of f."""
        # log2(0) gives a warning and an infinite value, but the sub-intervals with such an end are left out below
        with np.errstate(divide="ignore", invalid="ignore"):
            n_doublings = np.abs(np.log2(np.abs(self.fx_left)) - np.log2(np.abs(self.fx_right)))
        return self._average_where(n_doublings, self._is_nonzero_at_both_ends)

    @property
    def d_avg_line(self) -> float:
        """Return the average number of doublings of a straight line, averaged also over all places of its root.

        The number of doublings of a line depends on where its root lies, so no single line can be the reference for
        all lines. Every place between x_min and x_max counts equally.
        """

        def t_log2_t(t: np.ndarray) -> np.ndarray:
            """Return t * log2(t), which is 0 for t = 0."""
            return t * np.log2(np.where(t > 0.0, t, 1.0))

        # places relative to the whole interval, from 0 to 1, keep the calculation below from underflowing or
        # overflowing for a very narrow or a very wide interval
        whole_interval_width = self.x_max - self.x_min
        relative_x_left = (self.x_left - self.x_min) / whole_interval_width
        relative_x_right = (self.x_right - self.x_min) / whole_interval_width

        # For a line with its root at r, a sub-interval has |log2(|relative_x_left - r|) - log2(|relative_x_right - r|)|
        # doublings. The average of that number over all r between 0 and 1 is an integral with an exact solution:
        #   - The integral of log2(t) is t * log2(t) plus a linear term. The linear terms cancel, so only t * log2(t) is
        #     left.
        #   - The difference of the 2 logarithms changes sign where r is the middle of the sub-interval, so the integral
        #     is split there. Both ends are then half the width away from r, which gives the last term.
        n_doublings = (
            t_log2_t(relative_x_right)
            - t_log2_t(relative_x_left)
            + t_log2_t(1.0 - relative_x_left)
            - t_log2_t(1.0 - relative_x_right)
            - 4 * t_log2_t(0.5 * (relative_x_right - relative_x_left))
        )
        return self._average_where(n_doublings, self._is_nonzero_at_both_ends)

    @property
    def d_avg_steepest_exp(self) -> float:
        """Return the average number of doublings of the steepest exponential that starts at 1 and fits in float64.

        That exponential grows from 1 at x_min to the largest float at x_max, which takes `sys.float_info.max_exp`
        doublings: 1024, because the largest float is just below 2**1024.
        """
        return self._average_where(self._n_doublings_of_steepest_exp, self._is_nonzero_at_both_ends)

    @property
    def avg_relative_reversal(self) -> float:
        """Return the average relative reversal of f, which lies between 0 and 1.

        If f at the inner point lies outside the range between the 2 end values, f has reversed its direction. The
        relative reversal of a sub-interval is:
          - |fx_inner - fx_closest_end| / (|fx_inner| + |fx_closest_end|) if f has reversed its direction, where
            fx_closest_end is the end value that differs least from fx_inner;
          - 0 if f has not reversed its direction, or if rounding errors alone can cause the difference.

        A sub-interval is left out if f has opposite signs at its 2 ends, because it then holds a root or a jump through
        0. Otherwise, the jump of 1/x at its pole would count as a reversal, although 1/x only decreases on each side of
        the pole.

        The average is 0.0 if every sub-interval is left out.
        """
        is_reversal = self._is_reversal
        fx_closest_end = self._fx_closest_end

        # Both values are divided by the larger |f| of the 2, so that their difference and sum can't overflow. That |f|
        # is above 0, because the 2 values differ.
        larger_abs_fx = np.maximum(np.abs(self.fx_inner[is_reversal]), np.abs(fx_closest_end[is_reversal]))
        scaled_fx_inner = self.fx_inner[is_reversal] / larger_abs_fx
        scaled_fx_closest_end = fx_closest_end[is_reversal] / larger_abs_fx
        relative_reversals = np.zeros(len(self.fx_inner))
        relative_reversals[is_reversal] = np.abs(scaled_fx_inner - scaled_fx_closest_end) / (
            np.abs(scaled_fx_inner) + np.abs(scaled_fx_closest_end)
        )

        return self._average_where(relative_reversals, ~self._has_opposite_signs_at_ends)

    @property
    def frac_reversals(self) -> float:
        """Return the share of all sub-intervals in which f reverses its direction by more than rounding errors."""
        return float(np.mean(self._is_reversal))

    @property
    def avg_relative_deviation_from_line(self) -> float:
        """Return the average relative deviation of f from a straight line, which lies between 0 and 1.

        The relative deviation of a sub-interval is the difference between the share of the movement of f that happens
        before the inner point, and the relative place of that point. Both are equal for a line.

        The relative deviation is 0 if f reverses its direction, because `avg_relative_reversal` describes that case.
        The relative deviation is also 0 if rounding errors alone can cause the difference between the 2 end values.
        """
        can_deviate = ~self._is_reversal & ~are_indistinguishable(self.fx_left, self.fx_right)

        # The values are divided by the larger |f| of the 2 ends, so that their differences can't overflow. That |f| is
        # above 0, because the 2 values differ.
        larger_abs_fx = np.maximum(np.abs(self.fx_left[can_deviate]), np.abs(self.fx_right[can_deviate]))
        scaled_fx_left = self.fx_left[can_deviate] / larger_abs_fx
        scaled_fx_right = self.fx_right[can_deviate] / larger_abs_fx
        scaled_fx_inner = self.fx_inner[can_deviate] / larger_abs_fx
        movement_shares_before_inner_point = (scaled_fx_inner - scaled_fx_left) / (scaled_fx_right - scaled_fx_left)
        # rounding errors of f can put fx_inner just outside the range between the 2 end values
        movement_shares_before_inner_point = np.clip(movement_shares_before_inner_point, 0.0, 1.0)

        relative_deviations = np.zeros(len(self.fx_inner))
        relative_deviations[can_deviate] = np.abs(
            movement_shares_before_inner_point - self._relative_places_in_sub_interval[can_deviate]
        )
        return float(np.mean(relative_deviations))

    @property
    def avg_relative_deviation_from_line_of_steepest_exp(self) -> float:
        """Return the average relative deviation from a line of the exponential that `d_avg_steepest_exp` describes."""
        # The relative deviation doesn't change if all 3 values of a sub-interval are multiplied by the same factor. So
        # the values of the exponential are divided by the value at the right end, which keeps them from overflowing.
        n_doublings = self._n_doublings_of_steepest_exp
        sub_intervals_of_steepest_exp = replace(
            self,
            fx_left=np.exp2(-n_doublings),
            fx_right=np.ones(len(n_doublings)),
            fx_inner=np.exp2(-n_doublings * (1.0 - self._relative_places_in_sub_interval)),
        )
        return sub_intervals_of_steepest_exp.avg_relative_deviation_from_line

    @property
    def frac_indistinguishable_ends_without_opposite_signs(self) -> float:
        """Return the share of sub-intervals whose 2 end values differ by no more than rounding errors.

        A sub-interval is left out if f has opposite signs at its 2 ends, so the result is a share of the other
        sub-intervals.

        If those with opposite signs counted too, a pure step from a negative to a positive value could not reach a
        share of 1, because the sub-intervals that contain its jump have 2 different end values.

        The share is 0.0 if every sub-interval is left out.
        """
        is_indistinguishable = are_indistinguishable(self.fx_left, self.fx_right)
        return self._average_where(is_indistinguishable, ~self._has_opposite_signs_at_ends)

    @property
    def frac_opposite_signs_at_ends(self) -> float:
        """Return the share of all sub-intervals where f has opposite signs at the 2 ends."""
        return float(np.mean(self._has_opposite_signs_at_ends))

    @property
    def max_frac_opposite_signs_at_ends_of_function_with_1_root(self) -> float:
        """Return the largest `frac_opposite_signs_at_ends` of a function with 1 root, over all places of that root.

        Such a function has opposite signs at the ends of exactly those sub-intervals that contain its root. So the
        result is the largest number of sub-intervals that overlap in 1 point, divided by the number of sub-intervals.
        """
        # On average over many random sub-intervals, a root in the middle of the whole interval gives the largest share.
        # On the sub-intervals of this object, a root elsewhere can give a larger share, so all places are considered.
        #
        # The number of overlapping sub-intervals rises only at left ends, so it reaches its maximum at one of them.
        sorted_x_left, sorted_x_right = np.sort(self.x_left), np.sort(self.x_right)
        n_sub_intervals_started = np.searchsorted(sorted_x_left, sorted_x_left, side="right")
        n_sub_intervals_ended = np.searchsorted(sorted_x_right, sorted_x_left, side="left")
        return float(np.max(n_sub_intervals_started - n_sub_intervals_ended)) / len(self.x_left)

    def compute_median_point(self, x: float, *, side: int, min_distance: float) -> MedianPoint | None:
        """Return the medians over the ends of the sub-intervals that lie on 1 side of `x`, beyond `min_distance`.

        The result is None if there is no such end.

        Args:
            x: The place to which the distances are measured, such as a root.
            side: -1 for the ends to the left of `x`, +1 for the ends to the right.
            min_distance: Only ends that lie farther from `x` than this distance count.
        """
        if side == -1:
            included = slice(0, np.searchsorted(self._sorted_x_ends, x - min_distance, side="left"))
        else:
            included = slice(np.searchsorted(self._sorted_x_ends, x + min_distance, side="right"), None)
        return MedianPoint.from_points(
            log2_distances=np.log2(np.abs(self._sorted_x_ends[included] - x)),
            log2_abs_fx=self._log2_abs_fx_at_sorted_ends[included],
        )

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    @cached_property
    def _x_ends(self) -> np.ndarray:
        """Return the left ends of all sub-intervals, followed by the right ends."""
        return np.concatenate([self.x_left, self.x_right])

    @cached_property
    def _sorted_x_ends(self) -> np.ndarray:
        """Return `_x_ends` in increasing order, so that the ends on 1 side of a root are a slice of the array.

        `compute_median_point` runs twice per root, so finding those ends quickly matters for a function with many
        roots.
        """
        return np.sort(self._x_ends)

    @cached_property
    def _log2_abs_fx_at_sorted_ends(self) -> np.ndarray:
        """Return log2(|f|) at each of `_sorted_x_ends`, with LOG2_OF_ZERO where f is exactly 0."""
        fx_ends = np.concatenate([self.fx_left, self.fx_right])
        return compute_log2_abs(fx_ends[np.argsort(self._x_ends)])

    @property
    def _has_opposite_signs_at_ends(self) -> np.ndarray:
        """Return whether f is negative at one end and positive at the other; an f of exactly 0 has no sign."""
        return (np.minimum(self.fx_left, self.fx_right) < 0.0) & (np.maximum(self.fx_left, self.fx_right) > 0.0)

    @property
    def _is_nonzero_at_both_ends(self) -> np.ndarray:
        """Return whether f is nonzero at both ends of each sub-interval."""
        return (self.fx_left != 0.0) & (self.fx_right != 0.0)

    @property
    def _fx_closest_end(self) -> np.ndarray:
        """Return the end value that differs least from `fx_inner`.

        The result is only valid where `fx_inner` lies outside the range between the 2 end values.
        """
        fx_highest_end = np.maximum(self.fx_left, self.fx_right)
        return np.where(self.fx_inner > fx_highest_end, fx_highest_end, np.minimum(self.fx_left, self.fx_right))

    @property
    def _is_reversal(self) -> np.ndarray:
        """Return whether f at the inner point lies outside the 2 end values by more than rounding errors."""
        is_fx_inner_outside_end_values = (self.fx_inner < np.minimum(self.fx_left, self.fx_right)) | (
            self.fx_inner > np.maximum(self.fx_left, self.fx_right)
        )
        return is_fx_inner_outside_end_values & ~are_indistinguishable(self.fx_inner, self._fx_closest_end)

    @property
    def _relative_places_in_sub_interval(self) -> np.ndarray:
        """Return the place of each inner point in its sub-interval, from 0 at the left end to 1 at the right end."""
        return (self.x_inner - self.x_left) / (self.x_right - self.x_left)

    @property
    def _n_doublings_of_steepest_exp(self) -> np.ndarray:
        """Return how many times the exponential that `d_avg_steepest_exp` describes doubles in each sub-interval.

        An exponential doubles at a constant rate, so the number of doublings of a sub-interval is
        `sys.float_info.max_exp` times its share of the width of the whole interval.
        """
        relative_widths = (self.x_right - self.x_left) / (self.x_max - self.x_min)
        return sys.float_info.max_exp * relative_widths

    @staticmethod
    def _average_where(values: np.ndarray, is_included: np.ndarray) -> float:
        """Return the average of `values` over the sub-intervals where `is_included` is True, or 0.0 without any."""
        if np.any(is_included):
            return float(np.mean(values[is_included]))
        else:
            return 0.0
