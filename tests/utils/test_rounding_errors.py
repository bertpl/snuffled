import numpy as np
import pytest

from snuffled._core.utils.constants import EPS, LARGEST_FLOAT, SMALLEST_NORMAL_FLOAT
from snuffled._core.utils.rounding_errors import are_indistinguishable, compute_rounding_tolerances


def test_compute_rounding_tolerances():
    """A tolerance is 10 * EPS * |f(x)|, and at least 10 * EPS * SMALLEST_NORMAL_FLOAT."""
    # --- act --------------------------
    tolerances = compute_rounding_tolerances(np.array([-2.0, 0.0, 1e-310, 3.0]))

    # --- assert -----------------------
    min_tolerance = 10 * EPS * SMALLEST_NORMAL_FLOAT
    assert tolerances.tolist() == [20 * EPS, min_tolerance, min_tolerance, 30 * EPS]


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    "fx_1, fx_2, is_indistinguishable",
    [
        (1.0, 1.0, True),
        (0.0, 0.0, True),
        (1.0, 1.0 + 19 * EPS, True),
        (1.0, 1.0 + 21 * EPS, False),
        (1.0, -1.0, False),
        (0.0, 1e-300, False),
        (0.0, 2.0**-1074, True),  # the smallest float differs from 0 by only 1 float spacing
        (LARGEST_FLOAT, -LARGEST_FLOAT, False),  # the difference is larger than the largest float
    ],
)
def test_are_indistinguishable(fx_1: float, fx_2: float, is_indistinguishable: bool):
    """The result is True if 2 values differ by no more than the sum of their tolerances, in either order."""
    # --- act --------------------------
    result = are_indistinguishable(np.array([fx_1, fx_2]), np.array([fx_2, fx_1]))

    # --- assert -----------------------
    assert result.tolist() == [is_indistinguishable, is_indistinguishable]
