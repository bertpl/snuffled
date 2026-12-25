import numpy as np
import pytest

from snuffled._core.analysis.sampling import RandomSubIntervals


def _new_sub_intervals(
    *, x_left: list[float], x_right: list[float], fx_left: list[float], fx_right: list[float]
) -> RandomSubIntervals:
    """Return the given sub-intervals of the whole interval [-1, 1]."""
    return RandomSubIntervals(
        x_min=-1.0,
        x_max=1.0,
        x_left=np.array(x_left),
        x_right=np.array(x_right),
        fx_left=np.array(fx_left),
        fx_right=np.array(fx_right),
    )


@pytest.mark.parametrize(
    "fx_left, fx_right, expected_d_avg_f",
    [
        ([1.0], [1.0], 0.0),
        ([-3.0], [3.0], 0.0),  # the signs of f don't matter
        ([1.0], [2.0**16], 16.0),
        ([2.0**16], [-1.0], 16.0),
        ([1.0, 1.0], [1.0, 2.0**32], 16.0),
        ([0.0, 1.0, 1.0], [1.0, 0.0, 2.0**16], 16.0),  # a sub-interval with a 0 at either end is left out
        ([2.0**-1074], [2.0**-1058], 16.0),  # both values are subnormal
    ],
)
def test_random_sub_intervals_d_avg_f(fx_left: list[float], fx_right: list[float], expected_d_avg_f: float):
    """The average number of doublings of f matches its known value for the given values of f at the ends."""
    # --- arrange ----------------------
    n = len(fx_left)
    sub_intervals = _new_sub_intervals(x_left=[-1.0] * n, x_right=[1.0] * n, fx_left=fx_left, fx_right=fx_right)

    # --- act / assert -----------------
    assert sub_intervals.d_avg_f == pytest.approx(expected_d_avg_f, abs=1e-12)


@pytest.mark.parametrize(
    "x_left, x_right",
    [
        (-1.0, 1.0),
        (-1.0, -0.5),
        (0.3, 1.0),
        (-0.2, 0.7),
        (0.1, 0.11),
    ],
)
def test_random_sub_intervals_d_avg_line(x_left: float, x_right: float):
    """`d_avg_line` equals the average number of doublings of many lines with evenly spread roots."""
    # --- arrange ----------------------
    roots = (np.arange(1_000_000) + 0.5) / 500_000 - 1.0
    average_over_lines = np.mean(np.abs(np.log2(np.abs(x_left - roots)) - np.log2(np.abs(x_right - roots))))

    # --- act --------------------------
    d_avg_line = _new_sub_intervals(x_left=[x_left], x_right=[x_right], fx_left=[1.0], fx_right=[1.0]).d_avg_line

    # --- assert -----------------------
    assert d_avg_line == pytest.approx(average_over_lines, rel=1e-3)


@pytest.mark.parametrize("x_left, x_right", [(-1.0, 1.0), (-0.2, 0.7), (0.1, 0.11)])
def test_random_sub_intervals_d_avg_steepest_exp(x_left: float, x_right: float):
    """`d_avg_steepest_exp` equals the number of doublings of an exponential that grows from 1 to 2**1024."""
    # --- act --------------------------
    sub_intervals = _new_sub_intervals(x_left=[x_left], x_right=[x_right], fx_left=[1.0], fx_right=[1.0])
    d_avg_steepest_exp = sub_intervals.d_avg_steepest_exp

    # --- assert -----------------------
    # that exponential doubles 1024 times over the whole interval [-1, 1], which is 512 times per unit of x
    assert d_avg_steepest_exp == pytest.approx(512 * (x_right - x_left), rel=1e-12)


def test_random_sub_intervals_leave_out_same_sub_intervals():
    """A sub-interval with a 0 at an end is left out of all 3 averages."""
    # --- arrange ----------------------
    x_left, x_right = [-1.0, 0.1], [1.0, 0.2]
    both_sub_intervals = _new_sub_intervals(x_left=x_left, x_right=x_right, fx_left=[1.0, 0.0], fx_right=[4.0, 1.0])
    only_first_sub_interval = _new_sub_intervals(x_left=x_left[:1], x_right=x_right[:1], fx_left=[1.0], fx_right=[4.0])

    # --- act / assert -----------------
    assert (both_sub_intervals.d_avg_f, both_sub_intervals.d_avg_line, both_sub_intervals.d_avg_steepest_exp) == (
        only_first_sub_interval.d_avg_f,
        only_first_sub_interval.d_avg_line,
        only_first_sub_interval.d_avg_steepest_exp,
    )


def test_random_sub_intervals_all_have_an_end_with_zero():
    """All 3 averages are 0 if every sub-interval has an end at which f is 0."""
    # --- arrange ----------------------
    sub_intervals = _new_sub_intervals(x_left=[-1.0, 0.1], x_right=[1.0, 0.2], fx_left=[0.0, 1.0], fx_right=[0.0, 0.0])

    # --- act / assert -----------------
    assert (sub_intervals.d_avg_f, sub_intervals.d_avg_line, sub_intervals.d_avg_steepest_exp) == (0.0, 0.0, 0.0)


@pytest.mark.parametrize("scale", [1e-150, 1e150])
def test_random_sub_intervals_reference_functions_unchanged_by_width(scale: float):
    """The averages of both reference functions are the same for a very narrow or a very wide interval."""
    # --- arrange ----------------------
    x_left, x_right = np.array([-1.0, 0.1]), np.array([1.0, 0.2])
    ones = np.ones(2)
    sub_intervals, scaled_sub_intervals = [
        RandomSubIntervals(
            x_min=-factor,
            x_max=factor,
            x_left=factor * x_left,
            x_right=factor * x_right,
            fx_left=ones,
            fx_right=ones,
        )
        for factor in [1.0, scale]
    ]

    # --- act / assert -----------------
    assert scaled_sub_intervals.d_avg_line == pytest.approx(sub_intervals.d_avg_line, rel=1e-12)
    assert scaled_sub_intervals.d_avg_steepest_exp == pytest.approx(sub_intervals.d_avg_steepest_exp, rel=1e-12)
