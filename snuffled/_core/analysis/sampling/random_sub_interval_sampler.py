import math
from functools import cached_property

import numpy as np

from snuffled._core.utils.rng import rand_float64
from snuffled._core.utils.rng_seed import RngSeed

from .function_sampler import FunctionSampler
from .random_sub_intervals import RandomSubIntervals

# RandomSubIntervalSampler samples 1 sub-interval per _N_FUN_SAMPLES_PER_ADDED_SUB_INTERVAL samples of the sample grid.
# Each sub-interval takes 3 function evaluations on top of those of the sample grid.
_N_FUN_SAMPLES_PER_ADDED_SUB_INTERVAL = 5


class RandomSubIntervalSampler:
    """`RandomSubIntervalSampler` samples the function at 3 points of random sub-intervals, and keeps the samples.

    The 3 points are the 2 ends of the sub-interval and its inner point, which lies at a random place between them.

    The widths of the sub-intervals are spread evenly on a logarithmic scale, so that widths of 1 to 10 times the
    smallest width count as much in an average over the sub-intervals as widths of 10 to 100 times the smallest width.

    Each sub-interval lies at a random place in the whole interval, whether or not there is a root nearby.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(self, function_sampler: FunctionSampler, rng_seed: RngSeed, *, min_width: float) -> None:
        """Set up the sampling of sub-intervals from `min_width` up to the width of the whole interval.

        `rng_seed` determines the widths and the places of the sub-intervals, and the places of their inner points.
        """
        self.function_sampler = function_sampler
        self._min_width = min_width
        self._rng_state = rng_seed.get_derived_seed("random_sub_interval_sampler").new_rng_state()

    # --------------------------------------------------------------------------
    #  Main API
    # --------------------------------------------------------------------------
    @cached_property
    def random_sub_intervals(self) -> RandomSubIntervals:
        """Return the sub-intervals, in order of decreasing width; the function is sampled on first use."""
        x_min, x_max = self.function_sampler.x_min, self.function_sampler.x_max
        whole_interval_width = x_max - x_min
        n_sub_intervals = self.function_sampler.n_fun_samples // _N_FUN_SAMPLES_PER_ADDED_SUB_INTERVAL

        # --- widths -----------------------------
        # The range of widths is divided into n_sub_intervals equal parts on a logarithmic scale, and each part gets 1
        # random width. The widths are then spread more evenly than independent random widths, so that a score varies
        # less with the seed.
        n_halvings = math.log2(whole_interval_width / self._min_width)
        random_offsets = np.array([rand_float64(self._rng_state) for _ in range(n_sub_intervals)])
        widths = whole_interval_width * np.exp2(
            -n_halvings * (np.arange(n_sub_intervals) + random_offsets) / n_sub_intervals
        )

        # --- places -----------------------------
        relative_places = np.array([rand_float64(self._rng_state) for _ in range(n_sub_intervals)])
        x_left = x_min + (whole_interval_width - widths) * relative_places
        # rounding can put an end just outside the whole interval
        x_left = np.minimum(x_left, x_max)
        x_right = np.minimum(x_left + widths, x_max)

        # --- inner points -----------------------
        relative_places_in_sub_interval = np.array([rand_float64(self._rng_state) for _ in range(n_sub_intervals)])
        # rounding can put an inner point just outside its sub-interval
        x_inner = np.minimum(x_left + (x_right - x_left) * relative_places_in_sub_interval, x_right)

        # --- samples ----------------------------
        return RandomSubIntervals(
            x_min=x_min,
            x_max=x_max,
            x_left=x_left,
            x_right=x_right,
            x_inner=x_inner,
            fx_left=np.array(self.function_sampler.f(x_left.tolist()), dtype=np.float64),
            fx_right=np.array(self.function_sampler.f(x_right.tolist()), dtype=np.float64),
            fx_inner=np.array(self.function_sampler.f(x_inner.tolist()), dtype=np.float64),
        )
