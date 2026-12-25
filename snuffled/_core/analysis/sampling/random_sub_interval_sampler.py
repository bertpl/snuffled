import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from snuffled._core.utils.rng import rand_float64
from snuffled._core.utils.rng_seed import RngSeed

from .function_sampler import FunctionSampler

# RandomSubIntervalSampler samples 1 sub-interval per _N_FUN_SAMPLES_PER_SUB_INTERVAL samples of the sample grid. Each
# sub-interval takes 2 function evaluations, so the sub-intervals add 40% to the evaluations of the sample grid.
_N_FUN_SAMPLES_PER_SUB_INTERVAL = 5


@dataclass(frozen=True, eq=False)
class RandomSubIntervals:
    """`RandomSubIntervals` holds random parts of the whole interval, and the values of f at the 2 ends of each part.

    Each array has 1 value per sub-interval.
    """

    widths: np.ndarray
    fx_left: np.ndarray  # f at the left end
    fx_right: np.ndarray  # f at the right end


class RandomSubIntervalSampler:
    """`RandomSubIntervalSampler` samples the function at the ends of random sub-intervals, and keeps the samples.

    The widths of the sub-intervals are spread evenly on a logarithmic scale, so that every scale counts equally in an
    average over the sub-intervals. Each sub-interval lies at a random place in the whole interval, whether or not
    there is a root nearby.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(self, function_sampler: FunctionSampler, rng_seed: RngSeed, *, min_width: float) -> None:
        """Set up the sampling of sub-intervals from `min_width` up to the width of the whole interval.

        `rng_seed` determines the widths and the places of the sub-intervals.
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
        n_sub_intervals = self.function_sampler.n_fun_samples // _N_FUN_SAMPLES_PER_SUB_INTERVAL

        # --- widths -----------------------------
        # The range of widths is divided into n_sub_intervals equal parts on a logarithmic scale, and each part gets 1
        # random width. The widths are then spread more evenly than independent random widths, so that a score varies
        # less with the seed.
        n_halvings = math.log2(whole_interval_width / self._min_width)
        widths = whole_interval_width * np.exp2(
            -n_halvings * (np.arange(n_sub_intervals) + self._draw_random_values(n_sub_intervals)) / n_sub_intervals
        )

        # --- places -----------------------------
        x_left = x_min + (whole_interval_width - widths) * self._draw_random_values(n_sub_intervals)
        # rounding can put an end just outside the whole interval
        x_left = np.minimum(x_left, x_max)
        x_right = np.minimum(x_left + widths, x_max)

        # --- samples ----------------------------
        return RandomSubIntervals(
            widths=widths,
            fx_left=np.array(self.function_sampler.f(x_left.tolist()), dtype=np.float64),
            fx_right=np.array(self.function_sampler.f(x_right.tolist()), dtype=np.float64),
        )

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    def _draw_random_values(self, n: int) -> np.ndarray:
        """Return the next `n` random values in [0, 1)."""
        return np.array([rand_float64(self._rng_state) for _ in range(n)])
