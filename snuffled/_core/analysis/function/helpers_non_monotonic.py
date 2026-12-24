import numba
import numpy as np


# The functions in this module are not methods of FunctionAnalyser, because numba cannot compile methods.
@numba.njit
def non_monotonicity_score(fx_diff: np.ndarray, fx_diff_signs: np.ndarray) -> float:
    """Computes the non-monotonicity score.

    Computed as the equally weighted mean of the following 3 scores:
      - up/down ratio in terms of f(x)       (equal up and down = 1.0)
      - up/down ratio in terms of x          (equal up and down = 1.0)
      - number of up/down flips              (>=50% of samples have flips = 1.0).

    Note that it is perfectly possible for this score to be 1.0 or very, very close, e.g. in case of an extremely noisy
    function.

    Args:
        fx_diff: The differences between consecutive samples of f.
        fx_diff_signs: The sign of each element of fx_diff: -1, 1, or 0 if the element is no larger than rounding
            errors.

    Returns:
        The score, in [0, 1].
    """
    return (
        non_monotonicity_score_up_down_fx(fx_diff)
        + non_monotonicity_score_up_down_x(fx_diff_signs)
        + non_monotonicity_score_n_up_down_flips(fx_diff_signs)
    ) / 3


@numba.njit(inline="always")
def non_monotonicity_score_up_down_fx(fx_diff: np.ndarray) -> float:
    total_up_fx = sum(np.maximum(0, fx_diff))
    total_down_fx = sum(np.maximum(0, -fx_diff))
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
    skipped when flips are counted, but they do count in n below.

    A sequence of n signs has at most n-1 flips, and [-1, 1, -1, ...] reaches that maximum. If the signs are random, as
    for noise, only about half as many are expected, so 0.5*(n-1) flips already give a score of 1.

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
