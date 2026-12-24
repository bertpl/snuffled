import math

import numba
import numpy as np

# At this difference in log2(|f|) between the 2 ends of a bracket, beyond the difference that a line gives, the
# nonlinearity counts for half of its maximum. The value lets the score rise gradually, from slightly nonlinear
# functions up to functions whose |f| spans hundreds of bits.
_EXCESS_BITS_AT_HALF_STRENGTH = 16.0


@numba.njit
def nonlinearity_score(x_values: np.ndarray, fx_values: np.ndarray, root_positions: np.ndarray) -> float:
    """Return the nonlinearity score, a value in [0, 1), or 0.0 if there are no roots.

    A solver brackets a root between 2 points at which f has opposite signs, and many solvers draw a line between those
    points to estimate where the root is. The estimate is poor if |f| differs much more between the 2 points than it
    does for a line through the root.

    The score looks at the brackets between each sample and the interval end on the other side of the root:

      - `excess_bits` is the difference in log2(|f|) between the 2 ends of the bracket, minus the difference that a line
        through the root gives, and at least 0;
      - the strength of the nonlinearity is excess_bits / (excess_bits + _EXCESS_BITS_AT_HALF_STRENGTH);
      - the score is the average strength over the samples, each weighted by the width that it stands for, and then over
        the roots.

    A bracket with an end at which f is exactly 0 is skipped, because log2(|f|) is infinite there.

    Args:
        x_values: (n,)-sized array of x-values, sorted in ascending order; the first and last are the interval ends.
        fx_values: (n,)-sized array of the corresponding f(x)-values.
        root_positions: The x-value of each root.
    """
    if len(root_positions) == 0:
        return 0.0

    log2_abs_fx = np.array([math.log2(abs(fx)) if fx != 0.0 else -math.inf for fx in fx_values])

    # a sample stands for the range up to halfway to each neighbor
    sample_widths = np.zeros(len(x_values))
    sample_widths[:-1] += 0.5 * np.diff(x_values)
    sample_widths[1:] += 0.5 * np.diff(x_values)

    sum_of_averages = 0.0
    for x_root in root_positions:
        weighted_sum, total_width = 0.0, 0.0
        for i in range(len(x_values)):
            # --- select the bracket -------------
            if x_values[i] > x_root:
                i_end = 0
            else:
                i_end = len(x_values) - 1
            if x_values[i] == x_root or x_values[i_end] == x_root:
                continue  # the sample or the interval end is the root itself, so they bracket nothing
            if fx_values[i] == 0.0 or fx_values[i_end] == 0.0:
                continue

            # --- add its strength ---------------
            distance_ratio = abs((x_values[i] - x_root) / (x_values[i_end] - x_root))
            excess_bits = max(abs(log2_abs_fx[i] - log2_abs_fx[i_end]) - abs(math.log2(distance_ratio)), 0.0)
            strength = excess_bits / (excess_bits + _EXCESS_BITS_AT_HALF_STRENGTH)
            weighted_sum += sample_widths[i] * strength
            total_width += sample_widths[i]
        if total_width > 0.0:
            sum_of_averages += weighted_sum / total_width
    return sum_of_averages / len(root_positions)
