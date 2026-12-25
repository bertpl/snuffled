import sys
from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass(frozen=True, eq=False)
class RandomSubIntervals:
    """`RandomSubIntervals` holds random parts of the whole interval, and the values of f at the 2 ends of each part.

    The number of doublings of a sub-interval says how many times the smaller |f| at its 2 ends has to double to reach
    the larger one. `d_f` is the average of that number over the sub-intervals. `d_line` and `d_steepest_exp` are the
    same average for 2 reference functions on the same sub-intervals, so that `d_f` can be compared with them.

    A sub-interval with an end at which f is exactly 0 is left out of all 3 averages, because its number of doublings is
    infinite. The averages are 0.0 if every sub-interval is left out.

    Each array has 1 value per sub-interval.
    """

    x_min: float  # the ends of the whole interval
    x_max: float
    x_left: np.ndarray
    x_right: np.ndarray
    fx_left: np.ndarray
    fx_right: np.ndarray

    # --------------------------------------------------------------------------
    #  Main API
    # --------------------------------------------------------------------------
    @cached_property
    def d_f(self) -> float:
        """Return the average number of doublings of f."""
        with np.errstate(divide="ignore", invalid="ignore"):
            n_doublings = np.abs(np.log2(np.abs(self.fx_left)) - np.log2(np.abs(self.fx_right)))
        return self._average_where_f_is_nonzero(n_doublings)

    @cached_property
    def d_line(self) -> float:
        """Return the average number of doublings of a straight line, averaged also over all places of its root.

        For a line with its root at r, a sub-interval has |log2(|x_left - r|) - log2(|x_right - r|)| doublings. The
        average of that over all r between x_min and x_max is an integral with an exact solution, in which
        g(t) = t * log2(t) comes from the integral of a logarithm. The expression inside the outer absolute value
        changes sign where r is the middle of the sub-interval, which gives the term with half the width.
        """

        def g(t: np.ndarray) -> np.ndarray:
            """Return t * log2(t), which is 0 for t = 0."""
            return t * np.log2(np.where(t > 0.0, t, 1.0))

        # the distances are shares of the width of the whole interval, so that they can't underflow or overflow
        left, right = self._to_relative_place(self.x_left), self._to_relative_place(self.x_right)
        n_doublings = g(right) - g(left) + g(1.0 - left) - g(1.0 - right) - 4 * g(0.5 * (right - left))
        return self._average_where_f_is_nonzero(n_doublings)

    @cached_property
    def d_steepest_exp(self) -> float:
        """Return the average number of doublings of the steepest exponential that float64 can hold.

        That exponential grows from 1 at x_min to the largest float at x_max, which takes `sys.float_info.max_exp`
        doublings: 1024, because the largest float is just below 2**1024. An exponential doubles at a constant rate, so
        the number of doublings of a sub-interval is 1024 times its share of the width of the whole interval.
        """
        relative_widths = self._to_relative_place(self.x_right) - self._to_relative_place(self.x_left)
        return self._average_where_f_is_nonzero(sys.float_info.max_exp * relative_widths)

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    def _to_relative_place(self, x: np.ndarray) -> np.ndarray:
        """Return where each x lies in the whole interval, from 0 at x_min to 1 at x_max."""
        return (x - self.x_min) / (self.x_max - self.x_min)

    def _average_where_f_is_nonzero(self, values: np.ndarray) -> float:
        """Return the average over the sub-intervals with a nonzero f at both ends, or 0.0 if there are none."""
        is_nonzero_at_both_ends = (self.fx_left != 0.0) & (self.fx_right != 0.0)
        if np.any(is_nonzero_at_both_ends):
            return float(np.mean(values[is_nonzero_at_both_ends]))
        else:
            return 0.0
