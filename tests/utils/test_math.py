import numpy as np
import pytest

from snuffled._core.utils.math import distance_between_ranges, smooth_sign, smooth_sign_array


@pytest.mark.parametrize(
    "x, inner_tol, outer_tol, min_result, max_result",
    [
        (0.0, 0.1, 0.2, 0.0, 0.0),
        (0.0, 0.0, 0.2, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0, 0.0),
        (0.1, 0.0, 0.0, 1.0, 1.0),
        (0.1, 0.1, 0.4, 0.25, 0.25),
        (0.2, 0.1, 0.4, 0.40, 0.60),
        (0.4, 0.1, 0.4, 0.75, 0.75),
        (0.1, 0.2, 0.2, 0.25, 0.25),
        (0.2, 0.2, 0.2, 0.40, 0.60),
        (0.4, 0.2, 0.2, 0.75, 0.75),
        (0.1, 0.0, 0.4, 0.25, 0.25),
        (0.2, 0.0, 0.4, 0.40, 0.60),
        (0.4, 0.0, 0.4, 0.75, 0.75),
        (100, 0.1, 0.4, 1.00, 1.00),
        (0.02, 0.2, 2.5, 0.00, 0.05),
        (0.2, 0.2, 2.5, 0.25, 0.25),
        (2.5, 0.2, 2.5, 0.75, 0.75),
        (1e3, 0.1, 0.4, 1.00, 1.00),
    ],
)
def test_smooth_sign(x: float, inner_tol: float, outer_tol: float, min_result: float, max_result: float):
    # --- act --------------------------
    result_pos_x = smooth_sign(x, inner_tol, outer_tol)
    result_neg_x = smooth_sign(-x, inner_tol, outer_tol)
    # --- assert -----------------------
    assert min_result * (1 - 1e-14) <= result_pos_x <= max_result * (1 + 1e-14)
    assert result_neg_x == -result_pos_x


@pytest.mark.parametrize("k", [100, 400, 600, 800, 1000])
@pytest.mark.parametrize(
    "x, inner_tol, outer_tol",
    [
        (0.2, 0.0, 0.4),  # inner_tol is derived from outer_tol
        (0.2, 0.1, 0.4),  # both tolerances are used as given
        (0.2, 0.2, 0.2),  # both tolerances are replaced by their geometric mean
        (0.02, 0.2, 2.5),
        (100, 0.1, 0.4),  # far above outer_tol
    ],
)
def test_smooth_sign_unchanged_by_scaling_down(x: float, inner_tol: float, outer_tol: float, k: int):
    """smooth_sign gives the same result when x and both tolerances are multiplied by 2**-k."""
    # --- arrange ----------------------
    scale = 2.0**-k

    # --- act --------------------------
    result = smooth_sign(x, inner_tol, outer_tol)
    result_scaled = smooth_sign(scale * x, scale * inner_tol, scale * outer_tol)

    # --- assert -----------------------
    assert result_scaled == result


@pytest.mark.parametrize("outer_steps", [1, 2])
def test_smooth_sign_with_smallest_subnormal_tolerances(outer_steps: int):
    """smooth_sign returns a value between 0.25 and 0.75 for x between tolerances of a few times 2**-1074."""
    # --- arrange ----------------------
    step = 2.0**-1074  # the smallest positive float
    x = step
    outer_tol = outer_steps * step

    # --- act --------------------------
    result = smooth_sign(x, 0.0, outer_tol)

    # --- assert -----------------------
    assert 0.25 <= result <= 0.75


@pytest.mark.parametrize(
    "x, inner_tol, outer_tol, expected_result",
    [
        (
            np.array([0.0, 0.1, 0.4, 100.0]),
            np.array([0.1, 0.1, 0.1, 0.1]),
            np.array([0.4, 0.4, 0.4, 0.4]),
            np.array([0.0, 0.25, 0.75, 1.0]),
        ),
    ],
)
def test_smooth_sign_array(x: np.ndarray, inner_tol: np.ndarray, outer_tol: np.ndarray, expected_result: np.ndarray):
    # --- act --------------------------
    result = smooth_sign_array(x, inner_tol, outer_tol)

    # --- assert -----------------------
    assert np.allclose(result, expected_result, rtol=1e-14)


@pytest.mark.parametrize(
    "x_min, x_max, y_min, y_max, expected_distance",
    [
        (0.0, 1.0, 3.0, 4.0, 2.0),  # the first range below the second
        (3.0, 4.0, 0.0, 1.0, 2.0),  # the first range above the second
        (0.0, 2.0, 1.0, 3.0, 0.0),  # overlapping ranges
    ],
)
def test_distance_between_ranges(x_min: float, x_max: float, y_min: float, y_max: float, expected_distance: float):
    """distance_between_ranges returns the gap between 2 separate ranges, and 0 for overlapping ones."""
    # --- act --------------------------
    distance = distance_between_ranges(x_min, x_max, y_min, y_max)

    # --- assert -----------------------
    assert distance == expected_distance
