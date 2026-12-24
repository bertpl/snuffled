import math

import numba
import numpy as np

# nonlinearity_score gives a bracket a strength of 0.5 when log2(|f|) differs between the 2 ends of the bracket by this
# much more than it does for a line through the root. This value lets the score rise gradually, from slightly nonlinear
# functions up to functions whose |f| spans hundreds of factors of 2.
_EXCESS_LOG2_RATIO_AT_HALF_STRENGTH = 16.0


# This function is not a method of FunctionAnalyser, because numba cannot compile methods.
@numba.njit
def nonlinearity_score(x_values: np.ndarray, fx_values: np.ndarray, x_roots: np.ndarray) -> float:
    """Return the nonlinearity score, a value in [0, 1), or 0.0 if there are no roots.

    A solver brackets a root between 2 points at which f has opposite signs, and many solvers draw a line between those
    points to estimate the root. The estimate is poor if |f| differs much more between the 2 points than it does for a
    line through the root.

    Each sample forms a bracket with the interval end on the other side of the root:

      - the excess of a bracket is how much more log2(|f|) differs between its 2 ends than it does for a line through
        the root, or 0 if it differs less;
      - the strength of the nonlinearity is excess / (excess + _EXCESS_LOG2_RATIO_AT_HALF_STRENGTH);
      - the score is the average strength over the samples, weighted by the width of the range around each sample, and
        then over the roots.

    A bracket with an end at which f is exactly 0 is skipped, because log2(|f|) is infinite there. A root for which
    every bracket is skipped counts as 0 in the average over the roots.

    Args:
        x_values: (n,)-sized array of x-values, sorted in ascending order; the first and last are the interval ends.
        fx_values: (n,)-sized array of the corresponding f(x)-values.
        x_roots: The x-values, inside the interval, of the roots at which f changes sign.
    """
    if len(x_roots) == 0:
        return 0.0

    # np.log2 would warn about each f(x) that is exactly 0 if numba's JIT is disabled
    log2_abs_fx = np.array([math.log2(abs(fx)) if fx != 0.0 else -math.inf for fx in fx_values])

    # The samples are not evenly spaced, so the weight of a sample is the width of the range that is closer to that
    # sample than to any other. Without weights, the densely sampled regions would dominate the average.
    sample_widths = np.zeros(len(x_values))
    sample_widths[:-1] += 0.5 * np.diff(x_values)
    sample_widths[1:] += 0.5 * np.diff(x_values)

    sum_of_averages = 0.0
    for x_root in x_roots:
        weighted_sum, used_samples_width = 0.0, 0.0
        for i in range(len(x_values)):
            # --- select the bracket -------------
            if x_values[i] > x_root:
                i_opposite_end = 0
            else:
                i_opposite_end = len(x_values) - 1
            if x_values[i] == x_root or x_values[i_opposite_end] == x_root:
                continue  # the sample or the interval end is the root itself, so they bracket nothing
            if fx_values[i] == 0.0 or fx_values[i_opposite_end] == 0.0:
                continue

            # --- add the bracket's strength -----
            abs_log2_ratio = abs(log2_abs_fx[i] - log2_abs_fx[i_opposite_end])
            abs_log2_ratio_of_line = abs(math.log2(abs((x_values[i] - x_root) / (x_values[i_opposite_end] - x_root))))
            excess_log2_ratio = max(abs_log2_ratio - abs_log2_ratio_of_line, 0.0)
            strength = excess_log2_ratio / (excess_log2_ratio + _EXCESS_LOG2_RATIO_AT_HALF_STRENGTH)
            weighted_sum += sample_widths[i] * strength
            used_samples_width += sample_widths[i]
        if used_samples_width > 0.0:
            sum_of_averages += weighted_sum / used_samples_width
    return sum_of_averages / len(x_roots)
