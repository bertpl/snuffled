import numpy as np
import pytest

from snuffled._core.analysis.function.helpers_movement_shares import compute_signed_movement_shares
from snuffled._core.utils.constants import LARGEST_FLOAT


@pytest.mark.parametrize(
    "fx_values, expected_shares",
    [
        ([0.0, 1.0], [1.0]),
        ([1.0, 0.0, 3.0, 3.0], [-0.25, 0.75, 0.0]),
        ([5.0, 5.0, 5.0], [0.0, 0.0]),
        ([0.0, 0.0, 0.0], [0.0, 0.0]),
        # the differences are twice the largest float
        ([-LARGEST_FLOAT, LARGEST_FLOAT, -LARGEST_FLOAT], [0.5, -0.5]),
    ],
)
def test_compute_signed_movement_shares(fx_values: list[float], expected_shares: list[float]):
    """The shares have the sign of each difference, and their sizes add up to 1 unless all values are equal."""
    # --- act --------------------------
    shares = compute_signed_movement_shares(np.array(fx_values))

    # --- assert -----------------------
    assert shares.tolist() == expected_shares


@pytest.mark.parametrize("k", [-1074, -1022, -500, 500, 1021])
def test_compute_signed_movement_shares_unchanged_by_scaling(k: int):
    """The shares are the same for 2**k*f as for f, from the smallest to the largest floats."""
    # --- arrange ----------------------
    fx_values = np.array([1.0, -2.0, 0.0, 3.0, 3.0, 1.0])

    # --- act --------------------------
    shares = compute_signed_movement_shares(fx_values)
    shares_of_scaled_f = compute_signed_movement_shares(np.ldexp(fx_values, k))

    # --- assert -----------------------
    assert shares_of_scaled_f.tolist() == shares.tolist()
