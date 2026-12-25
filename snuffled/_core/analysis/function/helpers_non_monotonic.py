import numba
import numpy as np

from .helpers_movement_shares import compute_signed_movement_shares


# The functions in this module are not methods of FunctionAnalyser, because numba cannot compile methods.
@numba.njit
def non_monotonicity_score(fx_values: np.ndarray, fx_diff_signs: np.ndarray) -> float:
    """Return how much the function moves back and forth, as a score in [0, 1].

    Computed as the equally weighted mean of the following 3 scores:
      - up/down ratio in terms of f(x)       (equal up and down = 1.0)
      - up/down ratio in terms of x          (equal up and down = 1.0)
      - number of up/down flips              (>=50% of samples have flips = 1.0).

    Args:
        fx_values: The samples of f, in order of x. Every difference between consecutive samples counts in the up/down
            ratio in terms of f(x), including differences no larger than rounding errors.
        fx_diff_signs: The sign of each difference between consecutive samples, which is -1 or 1, but 0 for a difference
            that is no larger than rounding errors. There must be at least 2 elements.
    """
    return (
        non_monotonicity_score_up_down_fx(compute_signed_movement_shares(fx_values))
        + non_monotonicity_score_up_down_x(fx_diff_signs)
        + non_monotonicity_score_n_up_down_flips(fx_diff_signs)
    ) / 3


@numba.njit(inline="always")
def non_monotonicity_score_up_down_fx(signed_movement_shares: np.ndarray) -> float:
    """Return the smaller of the total movements up and down, divided by the larger one.

    Each element of `signed_movement_shares` is the difference between 2 consecutive values of f, divided by the total
    up-and-down movement of f. That division doesn't change the score, because it scales the movements up and down by
    the same factor.
    """
    total_up_fx = sum(np.maximum(0, signed_movement_shares))
    total_down_fx = sum(np.maximum(0, -signed_movement_shares))
    if (total_up_fx == 0.0) or (total_down_fx == 0.0):
        return 0.0
    else:
        return float(min(total_up_fx, total_down_fx) / max(total_up_fx, total_down_fx))


@numba.njit(inline="always")
def non_monotonicity_score_up_down_x(fx_diff_signs: np.ndarray) -> float:
    total_up_x = sum(np.maximum(0, fx_diff_signs))
    total_down_x = sum(np.maximum(0, -fx_diff_signs))
    if (total_up_x == 0.0) or (total_down_x == 0.0):
        return 0.0
    else:
        return float(min(total_up_x, total_down_x) / max(total_up_x, total_down_x))


@numba.njit(inline="always")
def non_monotonicity_score_n_up_down_flips(fx_diff_signs: np.ndarray) -> float:
    """Return how often the function changes direction, as a score in [0, 1].

    A change of direction, or flip, is a sign 1 that follows a sign -1, or the reverse. Any signs 0 in between are
    skipped.

    A sequence of n signs, including any signs 0, has at most n-1 flips, and [-1, 1, -1, ...] reaches that maximum. If
    the signs are random, as for noise, only about half as many are expected, so 0.5*(n-1) flips already give a score
    of 1.

    `fx_diff_signs` must have at least 2 elements, because n-1 would otherwise be 0.

    Examples:
        [-1,  1, -1,  1, -1]                ->    1.0      (because the score is limited to 1)
        [-1, -1,  1,  1, -1]                ->    1.0
        [-1,  1,  1,  1,  1]                ->    0.5
        [-1,  0,  1,  1,  1]                ->    0.5
    """
    nonzero_signs = fx_diff_signs[fx_diff_signs != 0]
    n_flips = np.sum(nonzero_signs[1:] != nonzero_signs[:-1])
    return float(min(1.0, n_flips / (0.5 * (len(fx_diff_signs) - 1))))
