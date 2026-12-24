import numba
import numpy as np


@numba.njit
def non_monotonicity_score(fx_diff: np.ndarray, fx_diff_signs: np.ndarray) -> float:
    """Computes the non-monotonicity score.

    Computed as the equally weighted mean of the following 3 scores:
      - up/down ratio in terms of f(x)       (equal up and down = 1.0)
      - up/down ratio in terms of x          (equal up and down = 1.0)
      - number of up/down flips              (>=50% of samples have flips = 1.0).

    Note that it is perfectly possible for this score to be 1.0 or very, very close, e.g. in case of an extremely noisy
    function.
    :param fx_diff: np.diff(fx_values)
    :param fx_diff_signs: the sign of each element of fx_diff: -1, 1, or 0 for a step no larger than rounding errors
    :return: (float) score in [0, 1]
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

    A change of direction is a step up that follows a step down, or the reverse. Steps with sign 0 in between don't
    matter.

    A sequence of n signs has at most n-1 changes of direction, for [-1, 1, -1, ...]. If the signs are random, as for
    noise, only about half as many are expected, so 0.5*(n-1) changes already give a score of 1.

    Examples:
        [-1,  1, -1,  1, -1]                ->    1.0      (because the score is limited to 1)
        [-1, -1,  1,  1, -1]                ->    1.0
        [-1,  1,  1,  1,  1]                ->    0.5
        [-1,  0,  1,  1,  1]                ->    0.5
    """
    nonzero_signs = fx_diff_signs[fx_diff_signs != 0]
    n_flips = np.sum(nonzero_signs[1:] != nonzero_signs[:-1])
    return float(min(1.0, n_flips / (0.5 * (len(fx_diff_signs) - 1))))
