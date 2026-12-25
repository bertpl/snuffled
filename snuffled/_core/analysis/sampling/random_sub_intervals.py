from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class RandomSubIntervals:
    """`RandomSubIntervals` holds random parts of the whole interval, and the values of f at the 2 ends of each part.

    Each array has 1 value per sub-interval.
    """

    widths: np.ndarray
    fx_left: np.ndarray
    fx_right: np.ndarray

    @property
    def mean_n_doublings(self) -> float:
        """Return how many times the smaller |f| has to double to reach the larger one, averaged over the sub-intervals.

        A sub-interval with an end at which f is exactly 0 is skipped, because its number of doublings is infinite. The
        average is 0.0 if every sub-interval is skipped.
        """
        is_nonzero_at_both_ends = (self.fx_left != 0.0) & (self.fx_right != 0.0)
        if not np.any(is_nonzero_at_both_ends):
            return 0.0

        log2_abs_fx_left = np.log2(np.abs(self.fx_left[is_nonzero_at_both_ends]))
        log2_abs_fx_right = np.log2(np.abs(self.fx_right[is_nonzero_at_both_ends]))
        return float(np.mean(np.abs(log2_abs_fx_left - log2_abs_fx_right)))
