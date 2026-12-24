import math

import numba
import numpy as np

# The strength of the nonlinearity, as nonlinearity_score defines it, is 0.5 when `excess_log2_difference` has this
# value. With 16, the score rises gradually, from slightly nonlinear functions up to functions whose |f| spans hundreds
# of factors of 2.
_EXCESS_LOG2_DIFFERENCE_AT_HALF_STRENGTH = 16.0


# This function is not a method of FunctionAnalyser, because numba cannot compile methods.
@numba.njit
def nonlinearity_score(x_values: np.ndarray, fx_values: np.ndarray, x_roots: np.ndarray) -> float:
    """Return the nonlinearity score, a value in [0, 1), or 0.0 if there are no roots.

    A solver brackets a root between 2 points at which f has opposite signs, and many solvers draw a line between those
    points to estimate the root. The estimate is poor if |f| differs much more between the 2 points than it does for a
    line through the root.

    The score is computed from the brackets between each sample and the interval end on the other side of the root. It
    measures how much more |f| differs between the 2 ends of a bracket than it does for a line through the root, on a
    logarithmic scale, and averages this over the samples and then over the roots.

    A bracket with an end at which f is exactly 0 is skipped, because log2(|f|) is infinite there. A root for which
    every bracket is skipped counts as 0 in the average over the roots.

    Args:
        x_values: (n,)-sized array of x-values, sorted in ascending order; the first and last are the interval ends.
        fx_values: (n,)-sized array of the corresponding f(x)-values.
        x_roots: The x-values, inside the interval, of the roots at which f changes sign.
    """
    if len(x_roots) == 0:
        return 0.0

    log2_abs_fx = np.array([math.log2(abs(fx)) if fx != 0.0 else -math.inf for fx in fx_values])

    # the weight of a sample is the width of the range that is closer to that sample than to any other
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

            # --- add its nonlinearity strength ---
            log2_difference = abs(log2_abs_fx[i] - log2_abs_fx[i_opposite_end])
            log2_difference_of_line = abs(math.log2(abs((x_values[i] - x_root) / (x_values[i_opposite_end] - x_root))))
            excess_log2_difference = max(log2_difference - log2_difference_of_line, 0.0)
            strength = excess_log2_difference / (excess_log2_difference + _EXCESS_LOG2_DIFFERENCE_AT_HALF_STRENGTH)
            weighted_sum += sample_widths[i] * strength
            used_samples_width += sample_widths[i]
        if used_samples_width > 0.0:
            sum_of_averages += weighted_sum / used_samples_width
    return sum_of_averages / len(x_roots)
