from dataclasses import replace

import numpy as np
import pytest

from snuffled._core.analysis.sampling import RandomSubIntervals
from snuffled._core.utils.constants import EPS, LARGEST_FLOAT


def _new_sub_intervals(
    *,
    x_left: list[float],
    x_right: list[float],
    fx_left: list[float],
    fx_right: list[float],
    fx_inner: list[float] | None = None,
) -> RandomSubIntervals:
    """Return the given sub-intervals of the whole interval [-1, 1], with the inner point in the middle of each.

    By default, f has the same value at the inner point as at the left end.
    """
    return RandomSubIntervals(
        x_min=-1.0,
        x_max=1.0,
        x_left=np.array(x_left),
        x_right=np.array(x_right),
        x_inner=0.5 * (np.array(x_left) + np.array(x_right)),
        fx_left=np.array(fx_left),
        fx_right=np.array(fx_right),
        fx_inner=np.array(fx_left if fx_inner is None else fx_inner),
    )


def _new_random_sub_intervals(n: int, rng: np.random.Generator, **fx_values: np.ndarray) -> RandomSubIntervals:
    """Return `n` random sub-intervals of [-1, 1] with random inner points, and the given values of f."""
    x_left, x_inner, x_right = np.sort(rng.uniform(-1.0, 1.0, size=(3, n)), axis=0)
    return RandomSubIntervals(x_min=-1.0, x_max=1.0, x_left=x_left, x_right=x_right, x_inner=x_inner, **fx_values)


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
            x_inner=factor * 0.5 * (x_left + x_right),
            fx_left=ones,
            fx_right=ones,
            fx_inner=ones,
        )
        for factor in [1.0, scale]
    ]

    # --- act / assert -----------------
    assert scaled_sub_intervals.d_avg_line == pytest.approx(sub_intervals.d_avg_line, rel=1e-12)
    assert scaled_sub_intervals.d_avg_steepest_exp == pytest.approx(sub_intervals.d_avg_steepest_exp, rel=1e-12)


@pytest.mark.parametrize("scale", [1.0, -1.0, 2.0**-900, 2.0**900])
@pytest.mark.parametrize(
    "fx_left, fx_inner, fx_right, expected_avg_relative_reversal",
    [
        # f only rises or only falls
        ([1.0], [2.0], [3.0], 0.0),
        ([3.0], [2.0], [1.0], 0.0),
        ([1.0], [1.0], [3.0], 0.0),
        ([0.0], [0.0], [0.0], 0.0),
        # f reverses direction at the inner point, and is compared with the closest end value
        ([1.0], [2.0], [1.0], 1 / 3),
        ([2.0], [6.0], [3.0], 1 / 3),
        ([3.0], [1.0], [8.0], 1 / 2),
        ([1.0], [-1.0], [2.0], 1.0),
        ([0.0], [1.0], [0.0], 1.0),
        ([-1.0], [2.0], [0.0], 1.0),
        # rounding errors alone can cause the difference between 1 and 1 + 10 * EPS, but not between 1 and 1 + 40 * EPS
        ([1.0], [1.0 + 10 * EPS], [1.0], 0.0),
        ([1.0], [1.0 + 40 * EPS], [1.0], 20 * EPS),
        # the average is taken over all sub-intervals, but those with opposite signs at the ends are left out
        ([1.0, 1.0], [2.0, 2.0], [1.0, 3.0], 1 / 6),
        ([1.0, -1.0], [2.0, 5.0], [1.0, 1.0], 1 / 3),
        ([-1.0], [5.0], [1.0], 0.0),
    ],
)
def test_random_sub_intervals_avg_relative_reversal(
    fx_left: list[float],
    fx_inner: list[float],
    fx_right: list[float],
    expected_avg_relative_reversal: float,
    scale: float,
):
    """The average relative reversal matches its known value, also if f is negated or multiplied by a power of 2."""
    # --- arrange ----------------------
    n = len(fx_left)
    sub_intervals = _new_sub_intervals(
        x_left=[-1.0] * n,
        x_right=[1.0] * n,
        fx_left=[scale * fx for fx in fx_left],
        fx_right=[scale * fx for fx in fx_right],
        fx_inner=[scale * fx for fx in fx_inner],
    )

    # --- act / assert -----------------
    assert sub_intervals.avg_relative_reversal == pytest.approx(expected_avg_relative_reversal, rel=1e-9, abs=1e-30)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    "fx_end, fx_inner, expected_avg_relative_reversal",
    [
        (LARGEST_FLOAT, -LARGEST_FLOAT, 1.0),
        (LARGEST_FLOAT, 0.5 * LARGEST_FLOAT, 1 / 3),
        (2.0**-1060, 2.0**-1059, 1 / 3),  # both values are subnormal
    ],
)
def test_random_sub_intervals_avg_relative_reversal_extreme_values(
    fx_end: float, fx_inner: float, expected_avg_relative_reversal: float
):
    """The average relative reversal is also correct, without warnings, for the largest and for subnormal floats."""
    # --- arrange ----------------------
    sub_intervals = _new_sub_intervals(
        x_left=[-1.0], x_right=[1.0], fx_left=[fx_end], fx_right=[fx_end], fx_inner=[fx_inner]
    )

    # --- act / assert -----------------
    assert sub_intervals.avg_relative_reversal == pytest.approx(expected_avg_relative_reversal, rel=1e-12)


@pytest.mark.parametrize("scale", [1.0, -1.0, 2.0**-900, 2.0**900])
@pytest.mark.parametrize(
    "fx_left, fx_inner, fx_right, expected_frac_reversals, expected_avg_relative_deviation",
    [
        # f moves in 1 direction; the inner point lies in the middle, so half of the movement of a line happens before
        # that point
        ([1.0], [2.0], [3.0], 0.0, 0.0),
        ([3.0], [2.0], [1.0], 0.0, 0.0),
        ([-1.0], [0.0], [1.0], 0.0, 0.0),
        ([0.0], [1.0], [4.0], 0.0, 0.25),
        ([4.0], [1.0], [0.0], 0.0, 0.25),
        ([1.0], [1.0], [3.0], 0.0, 0.5),
        ([1.0], [3.0], [3.0], 0.0, 0.5),
        # f reverses direction at the inner point
        ([1.0], [4.0], [3.0], 1.0, 0.0),
        ([1.0], [2.0], [1.0], 1.0, 0.0),
        # f doesn't move, except by rounding errors
        ([0.0], [0.0], [0.0], 0.0, 0.0),
        ([1.0], [1.0], [1.0 + 10 * EPS], 0.0, 0.0),
        ([1.0], [1.0 + 10 * EPS], [1.0], 0.0, 0.0),
        # f at the inner point lies outside the 2 end values, but only by rounding errors
        ([1.0], [1.0 - 10 * EPS], [3.0], 0.0, 0.5),
        # both averages are taken over all sub-intervals, also those with opposite signs at the ends
        ([-1.0, 0.0], [2.0, 0.0], [1.0, 1.0], 0.5, 0.25),
    ],
)
def test_random_sub_intervals_reversals_and_deviation_from_line(
    fx_left: list[float],
    fx_inner: list[float],
    fx_right: list[float],
    expected_frac_reversals: float,
    expected_avg_relative_deviation: float,
    scale: float,
):
    """The share of reversals and the average deviation match their known values, also if f is scaled or negated."""
    # --- arrange ----------------------
    n = len(fx_left)
    sub_intervals = _new_sub_intervals(
        x_left=[-1.0] * n,
        x_right=[1.0] * n,
        fx_left=[scale * fx for fx in fx_left],
        fx_right=[scale * fx for fx in fx_right],
        fx_inner=[scale * fx for fx in fx_inner],
    )

    # --- act / assert -----------------
    assert sub_intervals.frac_reversals == expected_frac_reversals
    assert sub_intervals.avg_relative_deviation_from_line == pytest.approx(expected_avg_relative_deviation, abs=1e-12)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    "fx_left, fx_inner, fx_right, expected_avg_relative_deviation",
    [
        (-LARGEST_FLOAT, 0.0, LARGEST_FLOAT, 0.0),
        (-LARGEST_FLOAT, -LARGEST_FLOAT, LARGEST_FLOAT, 0.5),
        (0.0, 2.0**-1060, 2.0**-1058, 0.25),  # the values are subnormal
    ],
)
def test_random_sub_intervals_avg_relative_deviation_from_line_extreme_values(
    fx_left: float, fx_inner: float, fx_right: float, expected_avg_relative_deviation: float
):
    """The average deviation is also correct, without warnings, for the largest and for subnormal floats."""
    # --- arrange ----------------------
    sub_intervals = _new_sub_intervals(
        x_left=[-1.0], x_right=[1.0], fx_left=[fx_left], fx_right=[fx_right], fx_inner=[fx_inner]
    )

    # --- act / assert -----------------
    assert sub_intervals.avg_relative_deviation_from_line == pytest.approx(expected_avg_relative_deviation, rel=1e-12)


@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize("scale", [1.0, -1.0, 2.0**-900, 2.0**900])
@pytest.mark.parametrize(
    "fx_left, fx_right, expected_frac",
    [
        ([1.0], [1.0], 1.0),
        ([0.0], [0.0], 1.0),
        ([1.0], [2.0], 0.0),
        ([0.0], [1.0], 0.0),  # an f of exactly 0 has no sign, so this sub-interval isn't left out
        # rounding errors alone can cause the difference between 1 and 1 + 10 * EPS, but not between 1 and 1 + 40 * EPS
        ([1.0], [1.0 + 10 * EPS], 1.0),
        ([1.0], [1.0 + 40 * EPS], 0.0),
        # a sub-interval with opposite signs at the ends is left out
        ([1.0, 1.0, 1.0, -1.0], [1.0, 2.0, 3.0, 1.0], 1 / 3),
        ([-1.0, 1.0], [1.0, -1.0], 0.0),
    ],
)
def test_random_sub_intervals_frac_indistinguishable_ends_without_opposite_signs(
    fx_left: list[float], fx_right: list[float], expected_frac: float, scale: float
):
    """The share of indistinguishable end values is as expected, also if f is negated or multiplied by a power of 2."""
    # --- arrange ----------------------
    n = len(fx_left)
    sub_intervals = _new_sub_intervals(
        x_left=[-1.0] * n,
        x_right=[1.0] * n,
        fx_left=[scale * fx for fx in fx_left],
        fx_right=[scale * fx for fx in fx_right],
    )

    # --- act / assert -----------------
    assert sub_intervals.frac_indistinguishable_ends_without_opposite_signs == pytest.approx(expected_frac, rel=1e-12)


@pytest.mark.parametrize("scale", [1.0, -1.0, 2.0**-900, 2.0**900])
@pytest.mark.parametrize(
    "fx_left, fx_right, expected_frac",
    [
        ([1.0], [2.0], 0.0),
        ([-1.0], [2.0], 1.0),
        ([0.0], [1.0], 0.0),  # an f of exactly 0 has no sign
        ([0.0], [0.0], 0.0),
        ([-1.0, 1.0, 1.0, 0.0], [2.0, -3.0, 1.0, -1.0], 1 / 2),
    ],
)
def test_random_sub_intervals_frac_opposite_signs_at_ends(
    fx_left: list[float], fx_right: list[float], expected_frac: float, scale: float
):
    """The share of opposite signs matches its known value, also if f is negated or multiplied by a power of 2."""
    # --- arrange ----------------------
    n = len(fx_left)
    sub_intervals = _new_sub_intervals(
        x_left=[-1.0] * n,
        x_right=[1.0] * n,
        fx_left=[scale * fx for fx in fx_left],
        fx_right=[scale * fx for fx in fx_right],
    )

    # --- act / assert -----------------
    assert sub_intervals.frac_opposite_signs_at_ends == expected_frac


@pytest.mark.parametrize(
    "x_left, x_right, expected_max_frac",
    [
        ([-1.0], [1.0], 1.0),
        ([-1.0, 0.5], [0.0, 1.0], 1 / 2),
        ([-1.0, -0.5, 0.5], [0.0, 1.0, 1.0], 2 / 3),
        ([-1.0, -0.5, -0.2, 0.7], [0.0, 1.0, 0.3, 0.8], 3 / 4),
    ],
)
def test_random_sub_intervals_max_frac_opposite_signs_at_ends_of_function_with_1_root(
    x_left: list[float], x_right: list[float], expected_max_frac: float
):
    """The result is the largest share of the sub-intervals that overlap in 1 point."""
    # --- arrange ----------------------
    ones = [1.0] * len(x_left)
    sub_intervals = _new_sub_intervals(x_left=x_left, x_right=x_right, fx_left=ones, fx_right=ones)

    # --- act / assert -----------------
    assert sub_intervals.max_frac_opposite_signs_at_ends_of_function_with_1_root == pytest.approx(expected_max_frac)


def test_random_sub_intervals_max_frac_opposite_signs_at_ends_equals_largest_of_many_lines():
    """The largest `frac_opposite_signs_at_ends` over many lines with different roots equals the calculated maximum."""
    # --- arrange ----------------------
    n = 200
    rng = np.random.default_rng(42)
    ones = np.ones(n)
    sub_intervals = _new_random_sub_intervals(n, rng, fx_left=ones, fx_inner=ones, fx_right=ones)

    # --- act --------------------------
    max_frac = sub_intervals.max_frac_opposite_signs_at_ends_of_function_with_1_root
    fracs_opposite_signs_of_lines = [
        replace(
            sub_intervals, fx_left=sub_intervals.x_left - root, fx_right=sub_intervals.x_right - root
        ).frac_opposite_signs_at_ends
        for root in np.linspace(-1.0, 1.0, 20_001)
    ]

    # --- assert -----------------------
    assert max(fracs_opposite_signs_of_lines) == max_frac


def test_random_sub_intervals_deviation_from_line_per_noise_reversal():
    """For random values of f, the deviation per reversal equals `RELATIVE_DEVIATION_FROM_LINE_PER_NOISE_REVERSAL`."""
    # --- arrange ----------------------
    n = 1_000_000
    rng = np.random.default_rng(42)
    fx_left, fx_inner, fx_right = rng.uniform(-1.0, 1.0, size=(3, n))
    sub_intervals = _new_random_sub_intervals(n, rng, fx_left=fx_left, fx_inner=fx_inner, fx_right=fx_right)

    # --- act --------------------------
    frac_reversals = sub_intervals.frac_reversals
    avg_relative_deviation = sub_intervals.avg_relative_deviation_from_line

    # --- assert -----------------------
    assert frac_reversals == pytest.approx(2 / 3, abs=0.002)
    assert avg_relative_deviation == pytest.approx(1 / 9, abs=0.002)
    assert avg_relative_deviation / frac_reversals == pytest.approx(
        RandomSubIntervals.RELATIVE_DEVIATION_FROM_LINE_PER_NOISE_REVERSAL, abs=0.002
    )


def test_random_sub_intervals_avg_relative_deviation_from_line_of_steepest_exp():
    """The steepest exponential has the average deviation of an exponential that doubles 1024 times over [-1, 1]."""
    # --- arrange ----------------------
    n = 1000
    rng = np.random.default_rng(42)
    ones = np.ones(n)
    sub_intervals = _new_random_sub_intervals(n, rng, fx_left=ones, fx_inner=ones, fx_right=ones)
    # the exponential grows from 2**-512 to 2**512, which gives the same deviations as growing from 1 to 2**1024
    sub_intervals_of_exponential = replace(
        sub_intervals,
        fx_left=np.exp2(512 * sub_intervals.x_left),
        fx_inner=np.exp2(512 * sub_intervals.x_inner),
        fx_right=np.exp2(512 * sub_intervals.x_right),
    )

    # --- act / assert -----------------
    assert sub_intervals.avg_relative_deviation_from_line_of_steepest_exp == pytest.approx(
        sub_intervals_of_exponential.avg_relative_deviation_from_line, rel=1e-9
    )


# ==================================================================================================
#  Median point
# ==================================================================================================
@pytest.mark.parametrize("side, expected_exponent", [(-1, 1.0), (1, 3.0)])
@pytest.mark.parametrize("x", [-0.6, 0.0, 0.25])
def test_random_sub_intervals_compute_median_point(side: int, expected_exponent: float, x: float):
    """The medians on 1 side of a root lie on the power with which f grows there, wherever the root lies."""

    # --- arrange ----------------------
    def fun(x_ends: np.ndarray) -> np.ndarray:
        """Return a function that is a line to the left of its root at x, and a cubic to the right of that root."""
        return np.where(x_ends < x, x_ends - x, (x_ends - x) ** 3)

    rng = np.random.default_rng(0)
    x_left, x_inner, x_right = np.sort(rng.uniform(-1.0, 1.0, size=(3, 100)), axis=0)
    sub_intervals = RandomSubIntervals(
        x_min=-1.0,
        x_max=1.0,
        x_left=x_left,
        x_right=x_right,
        x_inner=x_inner,
        fx_left=fun(x_left),
        fx_right=fun(x_right),
        fx_inner=fun(x_inner),
    )

    # --- act --------------------------
    median_point = sub_intervals.compute_median_point(x, side=side, min_distance=1e-3)

    # --- assert -----------------------
    distances = side * (np.concatenate([x_left, x_right]) - x)
    assert median_point.log2_distance == pytest.approx(np.median(np.log2(distances[distances > 1e-3])))
    assert median_point.log2_abs_fx == pytest.approx(expected_exponent * median_point.log2_distance)


def test_random_sub_intervals_compute_median_point_ignores_other_points():
    """The ends of sub-intervals on the other side or within `min_distance` don't change the median point."""
    # --- arrange ----------------------
    sub_intervals = _new_sub_intervals(x_left=[-0.5], x_right=[0.5], fx_left=[7.0], fx_right=[2.0])
    sub_intervals_with_more_ends = _new_sub_intervals(
        x_left=[-0.5, -0.9, 0.01], x_right=[0.5, -0.8, 0.1], fx_left=[7.0, 1.0, 5.0], fx_right=[2.0, 3.0, 6.0]
    )

    # --- act --------------------------
    median_point = sub_intervals.compute_median_point(0.0, side=1, min_distance=0.1)
    median_point_with_more_ends = sub_intervals_with_more_ends.compute_median_point(0.0, side=1, min_distance=0.1)

    # --- assert -----------------------
    assert median_point == median_point_with_more_ends
    assert (median_point.log2_distance, median_point.log2_abs_fx) == (-1.0, 1.0)


def test_random_sub_intervals_compute_median_point_without_ends():
    """The median point is None if no end lies beyond the smallest distance on that side."""
    # --- arrange ----------------------
    sub_intervals = _new_sub_intervals(x_left=[-0.5], x_right=[0.5], fx_left=[1.0], fx_right=[1.0])

    # --- act / assert -----------------
    assert sub_intervals.compute_median_point(0.5, side=1, min_distance=1e-3) is None
    assert sub_intervals.compute_median_point(0.0, side=-1, min_distance=0.6) is None
