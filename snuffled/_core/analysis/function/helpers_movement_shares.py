import math

import numba
import numpy as np


# This function is not a method of FunctionAnalyser, because numba cannot compile methods.
@numba.njit
def compute_movement_shares(fx_values: np.ndarray) -> np.ndarray:
    """Return the size of each difference between 2 consecutive values of f, divided by the total movement of f.

    The total movement is the sum of the sizes of all differences, so the returned shares add up to 1. Every share is 0
    if all values are equal.

    The shares are correct for any finite values, whereas the differences or their sum can overflow for values close to
    the largest float.

    Args:
        fx_values: The finite values of f, in order of x. There must be at least 2.
    """
    # --- scale ----------------------------------
    # The scale is a power of 2, so that multiplying by it adds no rounding errors. It brings the largest |f| to between
    # 0.5 and 1, so that nothing below can overflow.
    #
    # If all values of f are tiny, that scale can be too large for a float, so its exponent is limited, and the largest
    # |f| then stays below 0.5.
    #
    # The loops below avoid the temporary arrays that the equivalent NumPy calls would allocate, because the
    # discontinuity score calls this function in every iteration of its sampling.
    largest_abs_fx = 0.0
    for fx in fx_values:
        largest_abs_fx = max(largest_abs_fx, abs(fx))
    _, exponent = math.frexp(largest_abs_fx)
    scale = math.ldexp(1.0, min(-exponent, 1000))

    # --- shares ---------------------------------
    shares = np.empty(len(fx_values) - 1, dtype=np.float64)
    total_movement = 0.0
    for i in range(len(shares)):
        shares[i] = abs(fx_values[i + 1] * scale - fx_values[i] * scale)
        total_movement += shares[i]
    if total_movement > 0.0:
        for i in range(len(shares)):
            shares[i] /= total_movement
    return shares
