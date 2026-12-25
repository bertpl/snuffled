import numpy as np
import pytest

from snuffled._core.analysis.sampling import RandomSubIntervals


@pytest.mark.parametrize(
    "fx_left, fx_right, expected_mean_n_doublings_of_abs_fx",
    [
        ([1.0], [1.0], 0.0),
        ([-3.0], [3.0], 0.0),  # the signs of f don't matter
        ([1.0], [2.0**16], 16.0),
        ([2.0**16], [-1.0], 16.0),
        ([1.0, 1.0], [1.0, 2.0**32], 16.0),
        ([0.0, 1.0, 1.0], [1.0, 0.0, 2.0**16], 16.0),  # a sub-interval with a 0 at either end is skipped
        ([0.0, 1.0], [0.0, 0.0], 0.0),  # every sub-interval is skipped
        ([2.0**-1074], [2.0**-1058], 16.0),  # both values are subnormal
    ],
)
def test_random_sub_intervals_mean_n_doublings_of_abs_fx(
    fx_left: list[float], fx_right: list[float], expected_mean_n_doublings_of_abs_fx: float
):
    """The average number of doublings matches its known value for the given values of f at the ends."""
    # --- arrange ----------------------
    sub_intervals = RandomSubIntervals(
        widths=np.ones(len(fx_left)), fx_left=np.array(fx_left), fx_right=np.array(fx_right)
    )

    # --- act / assert -----------------
    assert sub_intervals.mean_n_doublings_of_abs_fx == pytest.approx(expected_mean_n_doublings_of_abs_fx, abs=1e-12)
