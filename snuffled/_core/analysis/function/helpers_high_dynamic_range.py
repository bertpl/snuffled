import numpy as np

from snuffled._core.analysis.sampling import RandomSubIntervals

# high_dynamic_range_score returns 0.5 if |f| doubles this many times, on average, between the 2 ends of a sub-interval.
# With this value, a line scores at most about 0.05 if dx is at most 1e-6 times the width of the whole interval, and the
# score still rises gradually for functions whose |f| spans hundreds of doublings.
_MEAN_N_DOUBLINGS_AT_HALF_SCORE = 16.0


def high_dynamic_range_score(random_sub_intervals: RandomSubIntervals) -> float:
    """Return how strongly |f| differs between the 2 ends of a sub-interval, as a score in [0, 1).

    The number of doublings of a sub-interval says how many times the smaller |f| has to double to reach the larger one.
    The score follows from the average number of doublings, D, as D / (D + _MEAN_N_DOUBLINGS_AT_HALF_SCORE).

    The doublings are averaged before they are turned into a score. Turning each sub-interval into a score first would
    make 40 and 400 doublings count almost the same.

    A sub-interval with an end at which f is exactly 0 is skipped, because its number of doublings is infinite. The
    score is 0.0 if every sub-interval is skipped.
    """
    is_nonzero = (random_sub_intervals.fx_left != 0.0) & (random_sub_intervals.fx_right != 0.0)
    if not np.any(is_nonzero):
        return 0.0

    log2_abs_fx_left = np.log2(np.abs(random_sub_intervals.fx_left[is_nonzero]))
    log2_abs_fx_right = np.log2(np.abs(random_sub_intervals.fx_right[is_nonzero]))
    mean_n_doublings = float(np.mean(np.abs(log2_abs_fx_left - log2_abs_fx_right)))
    return mean_n_doublings / (mean_n_doublings + _MEAN_N_DOUBLINGS_AT_HALF_SCORE)
