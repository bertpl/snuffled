import sys
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False, kw_only=True)
class RandomSubIntervals:
    """`RandomSubIntervals` holds random parts of the whole interval, and the values of f at the 2 ends of each part.

    The number of doublings of a sub-interval says how many times the smaller |f| at its 2 ends has to double to reach
    the larger one. The prefix `d_avg_` stands for the average number of doublings over the sub-intervals:
      - `d_avg_f` is that average for f.
      - `d_avg_line` is that average for a straight line.
      - `d_avg_steepest_exp` is that average for the steepest exponential that starts at 1 and stays within the range of
        float64.

    The line and the exponential are reference functions, with which f can be compared on the same sub-intervals.

    A sub-interval with an end at which f is exactly 0 is left out of all 3 averages, because its number of doublings is
    infinite. The averages are 0.0 if every sub-interval is left out.

    Each array has 1 value per sub-interval.
    """

    # x_min and x_max are the ends of the whole interval
    x_min: float
    x_max: float
    x_left: np.ndarray
    x_right: np.ndarray
    fx_left: np.ndarray
    fx_right: np.ndarray

    # --------------------------------------------------------------------------
    #  Main API
    # --------------------------------------------------------------------------
    @property
    def d_avg_f(self) -> float:
        """Return the average number of doublings of f."""
        # log2(0) gives a warning and an infinite value, but the sub-intervals with such an end are left out below
        with np.errstate(divide="ignore", invalid="ignore"):
            n_doublings = np.abs(np.log2(np.abs(self.fx_left)) - np.log2(np.abs(self.fx_right)))
        return self._average_where_f_is_nonzero(n_doublings)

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
        return self._average_where_f_is_nonzero(n_doublings)

    @property
    def d_avg_steepest_exp(self) -> float:
        """Return the average number of doublings of the steepest exponential that starts at 1 and fits in float64.

        That exponential grows from 1 at x_min to the largest float at x_max, which takes `sys.float_info.max_exp`
        doublings: 1024, because the largest float is just below 2**1024.

        An exponential doubles at a constant rate, so the number of doublings of a sub-interval is 1024 times its share
        of the width of the whole interval.
        """
        relative_widths = (self.x_right - self.x_left) / (self.x_max - self.x_min)
        return self._average_where_f_is_nonzero(sys.float_info.max_exp * relative_widths)

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    def _average_where_f_is_nonzero(self, n_doublings: np.ndarray) -> float:
        """Return the average over the sub-intervals with a nonzero f at both ends, or 0.0 if there are none."""
        is_nonzero_at_both_ends = (self.fx_left != 0.0) & (self.fx_right != 0.0)
        if np.any(is_nonzero_at_both_ends):
            return float(np.mean(n_doublings[is_nonzero_at_both_ends]))
        else:
            return 0.0
