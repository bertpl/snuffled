import numpy as np
import pytest

from snuffled._core.analysis.sampling import MedianPoint


@pytest.mark.parametrize("n_points", [1, 4, 5])
@pytest.mark.parametrize("exponent", [-1.0, 0.3, 3.0])
def test_median_point_of_power(n_points: int, exponent: float):
    """The median point of points on a power of the distance lies on that power, also for an even number of points."""
    # --- arrange ----------------------
    log2_distances = np.random.default_rng(0).uniform(-30.0, 0.0, n_points)

    # --- act --------------------------
    point = MedianPoint.from_points(log2_distances=log2_distances, log2_abs_fx=exponent * log2_distances)

    # --- assert -----------------------
    assert point.log2_distance == pytest.approx(np.median(log2_distances))
    assert point.log2_abs_fx == pytest.approx(exponent * point.log2_distance)


def test_median_point_without_points():
    """Without points, there is no median point."""
    # --- act / assert -----------------
    assert MedianPoint.from_points(log2_distances=np.array([]), log2_abs_fx=np.array([])) is None
