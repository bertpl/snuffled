import numpy as np

from .constants import EPS, SMALLEST_NORMAL_FLOAT

# The rounding error of an f(x)-value is taken to be at most this share of |f(x)|. The computation of f(x) usually
# rounds several times, by up to 0.5 * EPS each time, so this share leaves room for about 20 such errors.
_FX_REL_ROUNDING_TOLERANCE = 10.0 * EPS


def are_indistinguishable(fx_values_1: np.ndarray, fx_values_2: np.ndarray) -> np.ndarray:
    """Return, for each pair of values of f, whether rounding errors alone can cause their difference.

    The values of a pair can't be told apart if they differ by no more than the sum of their rounding tolerances.

    Args:
        fx_values_1: The first value of each pair. All values must be finite.
        fx_values_2: The second value of each pair, in an array of the same length. All values must be finite.
    """
    # The overflow warning is ignored, because a difference that overflows to +-inf still exceeds the tolerances, so it
    # isn't mistaken for a rounding error.
    with np.errstate(over="ignore"):
        abs_differences = np.abs(fx_values_1 - fx_values_2)
    return abs_differences <= compute_rounding_tolerances(fx_values_1) + compute_rounding_tolerances(fx_values_2)


def compute_rounding_tolerances(fx_values: np.ndarray) -> np.ndarray:
    """Return the size of the rounding error that each value of f may have.

    The size is _FX_REL_ROUNDING_TOLERANCE * |f(x)|. An |f(x)| below SMALLEST_NORMAL_FLOAT is first replaced by
    SMALLEST_NORMAL_FLOAT: for such small values, the float spacing stops shrinking, while
    _FX_REL_ROUNDING_TOLERANCE * |f(x)| keeps shrinking and rounds to 0 for most subnormal values.
    """
    return _FX_REL_ROUNDING_TOLERANCE * np.maximum(np.abs(fx_values), SMALLEST_NORMAL_FLOAT)
