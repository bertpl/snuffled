import math

import numba
import numpy as np

__LOG2_ATANH_025 = math.log2(math.atanh(0.25))
__LOG2_ATANH_075 = math.log2(math.atanh(0.75))


@numba.njit(inline="always")
def smooth_sign(x: float, inner_tol: float, outer_tol: float) -> float:
    """Implements a smooth version of np.sign.

    Two tolerances are used to determine when and how fast to transition from 0 to ±1.

            x                smooth_sign

        >> +outer_tol            +1.0
           +outer_tol            +0.75
           +inner_tol            +0.25
            0.0                   0.0
           -inner_tol            -0.25
           -outer_tol            -0.75
        << -outer_tol            -1.0

    We assume 0 < inner_tol < 4*inner_tol <= outer_tol.

    If this is not the case, we correct this such that outer_tol = 4*inner_tol.

    When inner_tol > 0, the caller must pass outer_tol > 0: with outer_tol == 0, this correction sets both tolerances
    to 0.

    The result does not change when x and both tolerances are multiplied by the same power of 2, also for
    subnormal tolerances.
    """
    if x == 0:
        return 0
    if (inner_tol == 0) and (outer_tol == 0):
        # regular np.sign is desired?
        return np.sign(x)
    # split off sign and add back later
    x_abs, x_sign = abs(x), np.sign(x)

    # if both tolerances are below 2**-500, multiply x_abs and both tolerances by 2**600, so that the products
    # 0.25*outer_tol and inner_tol*outer_tol further down cannot underflow to 0;
    # the result depends only on the ratios of x_abs, inner_tol and outer_tol, and multiplying by a power of 2 is
    # exact, so this scaling leaves the result unchanged; after scaling, both tolerances stay below 2**100, so their
    # products cannot overflow, and an x_abs that overflows to inf takes the x_abs >= 100*outer_tol shortcut below
    # and still gives 1.0
    if max(inner_tol, outer_tol) < 2.0**-500:
        x_abs *= 2.0**600
        inner_tol *= 2.0**600
        outer_tol *= 2.0**600

    # process inner_tol or outer_tol
    if inner_tol == 0:
        # we know for sure that outer_tol cannot be 0 in this case, which we'd catch earlier
        inner_tol = 0.25 * outer_tol
    elif inner_tol >= 0.25 * outer_tol:
        # inner_tol > 0, since the branch above handles inner_tol == 0;
        # outer_tol > 0 is a caller requirement (see docstring)
        mid_tol = math.sqrt(inner_tol * outer_tol)
        inner_tol = 0.5 * mid_tol
        outer_tol = 2.0 * mid_tol

    # compute f(x_abs) = math.tanh(g(z)) with z=x_abs/inner
    # with g(z) = exp2(s(log2(z)))
    #  and s a spline function
    if x_abs >= 100 * outer_tol:
        # shortcut -> this will always be 1.0
        abs_result = 1.0
    else:
        # regular case
        log2_z = np.log2(x_abs / inner_tol)
        log2_t = np.log2(outer_tol / inner_tol)  # t = outer_tol/inner_tol

        c = (__LOG2_ATANH_075 - __LOG2_ATANH_025) / log2_t
        s = __LOG2_ATANH_025 + (c * log2_z) + (1 - c) * (_base_spline(log2_z - log2_t) - _base_spline(-log2_z))
        abs_result = math.tanh(np.exp2(s))

    # add sign again
    return x_sign * abs_result


@numba.njit
def smooth_sign_array(x: np.ndarray, inner_tol: np.ndarray, outer_tol: np.ndarray) -> np.ndarray:
    """Apply smooth_sign() element-wise to equally sized arrays."""
    result = np.zeros_like(x)
    for i in range(len(x)):
        result[i] = smooth_sign(x[i], inner_tol[i], outer_tol[i])
    return result


def distance_between_ranges(x_min: float, x_max: float, y_min: float, y_max: float) -> float:
    """Return the distance between ranges (x_min, x_max) and (y_min, y_max).

    The distance is the gap between the closest pair of points, one from each range, and 0 when the ranges overlap.
    Each range must be ordered, with x_min <= x_max and y_min <= y_max.
    """
    if x_max < y_min:
        # (x_min, x_max) < (y_min, y_max)  --> closest 2 points are x_max, y_min
        return y_min - x_max
    elif y_max < x_min:
        # (y_min, y_max) < (x_min, x_max)  --> closest 2 points are y_max, x_min
        return x_min - y_max
    else:
        # neither range lies fully below the other, so the ranges overlap
        return 0.0


# ==================================================================================================
#  Internal helpers
# ==================================================================================================
@numba.njit(inline="always")
def _base_spline(_x: float) -> float:
    """Smoothed RELU-like spline basis function.

                               0 for x <= 0
        quadratically increasing for x in [0,1]
             linear with slope 1 for x >= 1

    Continuously differentiable function.
    """
    if _x <= 0:
        return 0.0
    elif _x <= 1:
        return 0.5 * _x * _x
    else:
        return _x - 0.5
