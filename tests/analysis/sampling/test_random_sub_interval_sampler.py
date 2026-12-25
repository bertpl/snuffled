import math
from collections.abc import Callable

import numpy as np
import pytest

from snuffled._core.analysis.sampling import FunctionSampler, RandomSubIntervalSampler
from snuffled._core.utils.rng_seed import RngSeed


def _new_function_sampler(
    fun: Callable[[float], float], *, x_min: float = -1.0, x_max: float = 1.0, n_fun_samples: int = 10_000
) -> FunctionSampler:
    """Return a function sampler of `fun` on [x_min, x_max]."""
    return FunctionSampler(
        fun, x_min=x_min, x_max=x_max, dx=1e-9, rng_seed=RngSeed(42), n_fun_samples=n_fun_samples, n_roots=100
    )


@pytest.mark.parametrize("n_fun_samples, expected_n_sub_intervals", [(10, 2), (1000, 200), (10_000, 2000)])
def test_random_sub_interval_sampler_n_sub_intervals(n_fun_samples: int, expected_n_sub_intervals: int):
    """The number of sub-intervals follows from the number of function samples."""
    # --- arrange ----------------------
    function_sampler = _new_function_sampler(lambda x: x, n_fun_samples=n_fun_samples)

    # --- act --------------------------
    sub_intervals = RandomSubIntervalSampler(function_sampler, RngSeed(43), min_width=1e-4).random_sub_intervals

    # --- assert -----------------------
    for values in (
        sub_intervals.x_left,
        sub_intervals.x_right,
        sub_intervals.x_inner,
        sub_intervals.fx_left,
        sub_intervals.fx_right,
        sub_intervals.fx_inner,
    ):
        assert len(values) == expected_n_sub_intervals


@pytest.mark.parametrize("min_width", [1e-6, 1e-2])
def test_random_sub_interval_sampler_widths(min_width: float):
    """The widths run from `min_width` to the width of the whole interval, evenly spread on a logarithmic scale."""
    # --- arrange ----------------------
    function_sampler = _new_function_sampler(lambda x: x, x_min=-1.0, x_max=3.0)

    # --- act --------------------------
    sub_intervals = RandomSubIntervalSampler(function_sampler, RngSeed(43), min_width=min_width).random_sub_intervals

    # --- assert -----------------------
    widths = sub_intervals.x_right - sub_intervals.x_left
    assert np.all((widths >= min_width * (1 - 1e-9)) & (widths <= 4.0))
    log2_widths = np.log2(widths)
    n_per_quarter, _ = np.histogram(log2_widths, bins=4, range=(math.log2(min_width), 2.0))
    assert n_per_quarter == pytest.approx([500] * 4, abs=1)


def test_random_sub_interval_sampler_places():
    """Each sub-interval lies at a random place in the whole interval, and holds the values of f at its own 2 ends."""
    # --- arrange ----------------------
    function_sampler = _new_function_sampler(lambda x: 2 * x, x_min=-1.0, x_max=3.0)

    # --- act --------------------------
    sub_intervals = RandomSubIntervalSampler(function_sampler, RngSeed(43), min_width=1e-4).random_sub_intervals

    # --- assert -----------------------
    assert (sub_intervals.x_min, sub_intervals.x_max) == (-1.0, 3.0)
    x_left, x_right = sub_intervals.x_left, sub_intervals.x_right
    assert np.all((x_left >= -1.0) & (x_left < x_right) & (x_right <= 3.0))
    assert np.array_equal(sub_intervals.fx_left, 2 * x_left)
    assert np.array_equal(sub_intervals.fx_right, 2 * x_right)
    # a relative place is 0 at the left edge of the whole interval, and 1 at the right edge
    relative_places = (x_left + 1.0) / (4.0 - (x_right - x_left))
    n_per_quarter, _ = np.histogram(relative_places, bins=4, range=(0.0, 1.0))
    assert n_per_quarter == pytest.approx([500] * 4, abs=100)


def test_random_sub_interval_sampler_inner_points():
    """Each inner point lies at a random place in its own sub-interval, and comes with the value of f there."""
    # --- arrange ----------------------
    function_sampler = _new_function_sampler(lambda x: 2 * x, x_min=-1.0, x_max=3.0)

    # --- act --------------------------
    sub_intervals = RandomSubIntervalSampler(function_sampler, RngSeed(43), min_width=1e-4).random_sub_intervals

    # --- assert -----------------------
    x_left, x_right, x_inner = sub_intervals.x_left, sub_intervals.x_right, sub_intervals.x_inner
    assert np.all((x_left <= x_inner) & (x_inner <= x_right))
    assert np.array_equal(sub_intervals.fx_inner, 2 * x_inner)
    # a relative place is 0 at the left end of the sub-interval, and 1 at the right end
    n_per_quarter, _ = np.histogram((x_inner - x_left) / (x_right - x_left), bins=4, range=(0.0, 1.0))
    assert n_per_quarter == pytest.approx([500] * 4, abs=100)


def test_random_sub_interval_sampler_samples_once():
    """A second use of the sub-intervals doesn't draw new ones or evaluate the function again."""
    # --- arrange ----------------------
    function_sampler = _new_function_sampler(lambda x: x)
    random_sub_interval_sampler = RandomSubIntervalSampler(function_sampler, RngSeed(43), min_width=1e-4)

    # --- act --------------------------
    first_sub_intervals = random_sub_interval_sampler.random_sub_intervals
    n_evaluations = len(function_sampler.function_cache())
    second_sub_intervals = random_sub_interval_sampler.random_sub_intervals

    # --- assert -----------------------
    assert second_sub_intervals is first_sub_intervals
    assert len(function_sampler.function_cache()) == n_evaluations
