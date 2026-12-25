import math
from collections.abc import Callable
from functools import partial

import numpy as np
import pytest

from snuffled._core.analysis import FunctionSampler
from snuffled._core.utils.constants import EPS, SMALLEST_NORMAL_FLOAT
from snuffled._core.utils.rng_seed import RngSeed


# ==================================================================================================
#  FunctionSampler - Basics
# ==================================================================================================
def test_function_sampler_f(test_fun_quad):
    # --- arrange ----------------------
    x_min, x_max = -2.0, 1.0
    sampler = FunctionSampler(
        test_fun_quad, x_min, x_max, dx=1e-9, rng_seed=RngSeed(42), n_fun_samples=1000, n_roots=100
    )

    # --- act / assert -----------------
    assert sampler.f(-1.0) == test_fun_quad(-1.0)
    assert sampler.f(-1.0) == test_fun_quad(-1.0)  # check if cached version also works
    assert sampler.f(0.8) == test_fun_quad(0.8)
    assert sampler.f(1.0) == test_fun_quad(1.0)


def test_function_sampler_f_out_of_range(test_fun_quad):
    # --- arrange ----------------------
    x_min, x_max = -2.0, 1.0
    sampler = FunctionSampler(
        test_fun_quad, x_min, x_max, dx=1e-9, rng_seed=RngSeed(42), n_fun_samples=1000, n_roots=100
    )

    # --- act / assert -----------------
    with pytest.raises(ValueError):
        _ = sampler.f(x_min - 1e-6)

    with pytest.raises(ValueError):
        _ = sampler.f(x_max + 1e-6)


@pytest.mark.parametrize(
    "x_values",
    [
        [],
        [0.123],
        [-0.1, 0.2345, 0.5234],
    ],
)
def test_function_sampler_f_list(test_fun_quad, x_values: list[float]):
    # --- arrange ----------------------
    sampler = FunctionSampler(
        test_fun_quad, x_min=-2.0, x_max=1.0, dx=1e-10, rng_seed=RngSeed(42), n_fun_samples=10, n_roots=100
    )
    expected_result = [test_fun_quad(x) for x in x_values]

    # --- act --------------------------
    result = sampler.f(x_values)

    # --- assert -----------------------
    assert isinstance(result, list)
    assert len(result) == len(x_values)
    assert np.array_equal(result, expected_result)


def test_function_sampler_f_list_out_of_range(test_fun_quad):
    # --- arrange ----------------------
    sampler = FunctionSampler(
        test_fun_quad, x_min=-2.0, x_max=1.0, dx=1e-10, rng_seed=RngSeed(42), n_fun_samples=10, n_roots=100
    )
    # --- act / assert -----------------
    with pytest.raises(ValueError):
        # out of bounds left
        _ = sampler.f([0.0, -0.5, 0.5, -2.345, 0.8])

    with pytest.raises(ValueError):
        # out of bounds right
        _ = sampler.f([0.0, -0.5, 0.5, 2.345, 0.8])


@pytest.mark.parametrize("dx", [1e-3, 1e-6, 1e-9, 1e-12])
def test_function_sampler_x_values(test_fun_quad, dx: float):
    # --- arrange ----------------------
    x_min, x_max = -2.0, 1.0
    n = 1000
    sampler = FunctionSampler(test_fun_quad, x_min, x_max, dx=dx, rng_seed=RngSeed(42), n_fun_samples=n, n_roots=100)
    sampler_2 = FunctionSampler(test_fun_quad, x_min, x_max, dx=dx, rng_seed=RngSeed(42), n_fun_samples=n, n_roots=100)

    # --- act --------------------------
    x_values = sampler.x_values
    x_values_2 = sampler.x_values
    x_values_3 = sampler_2.x_values  # a new sampler with the same seed draws the same grid

    # --- assert -----------------------
    assert np.array_equal(x_values, x_values_2)
    assert np.array_equal(x_values, x_values_3)
    assert len(x_values) == n
    assert np.allclose(x_values[0], x_min)
    assert np.allclose(x_values[-1], x_max)
    assert np.all(np.diff(x_values) > 0)  # values are sorted & strictly different


@pytest.mark.parametrize("warmup_cache", [False, True])
def test_function_sampler_fx_values(test_fun_quad, warmup_cache: bool):
    # --- arrange ----------------------
    x_min, x_max = -2.0, 1.0
    n = 1000
    dx = 1e-6
    sampler = FunctionSampler(test_fun_quad, x_min, x_max, dx=dx, rng_seed=RngSeed(42), n_fun_samples=n, n_roots=100)

    if warmup_cache:
        _ = sampler.f(x_min)
        _ = sampler.f(0.123456)

    # --- act --------------------------
    x_values = sampler.x_values
    fx_values = sampler.fx_values

    # --- assert -----------------------
    for x, fx in zip(x_values, fx_values):
        assert np.isclose(test_fun_quad(x), fx), (
            f"Function value mismatch at x={x}: expected {test_fun_quad(x)}, got {fx}"
        )


@pytest.mark.parametrize(
    "x_before, x_after",
    [
        ([], []),
        ([0.12345], []),
        ([], [0.12345]),
        ([0.12345], [0.12345]),
        ([1.0], []),
        ([], [1.0]),
        ([-2.0, -1.25437], [0.3579, 1.0]),
    ],
)
def test_function_sampler_function_cache(test_fun_quad, x_before: list[float], x_after: list[float]):
    """Check that .function_cache() holds every (x, f(x)) pair from .fx_values and from the .f(.) calls around it."""

    # --- arrange ----------------------
    sampler = FunctionSampler(
        test_fun_quad, x_min=-2.0, x_max=1.0, dx=1e-10, rng_seed=RngSeed(42), n_fun_samples=10, n_roots=100
    )

    # --- act --------------------------
    # fetch data before reading x_values, fx_values
    x_fx_before = [(x, sampler.f(x)) for x in x_before]

    x_values = sampler.x_values
    fx_values = sampler.fx_values

    # fetch data after reading x_values, fx_values
    x_fx_after = [(x, sampler.f(x)) for x in x_after]

    # get cache contents
    cache_contents = sampler.function_cache()

    # --- assert -----------------------
    assert set(cache_contents) == {(x, test_fun_quad(x)) for x in x_before + list(x_values) + x_after}
    assert set(cache_contents) == {(x, fx) for x, fx in zip(x_values, fx_values)} | set(x_fx_before) | set(x_fx_after)


@pytest.mark.parametrize("n", [100, 1_000, 10_000, 100_000])
def test_function_sampler_robust_estimated_fx_max(n: int):
    # --- arrange ----------------------
    def f_linear(x):
        return x

    x_min = -1.0
    x_max = 1.0
    dx = 1e-9
    sampler = FunctionSampler(f_linear, x_min, x_max, dx=dx, rng_seed=RngSeed(42), n_fun_samples=n, n_roots=100)

    # the relative deviation of the estimated max from the true max of 1.0 scales as 1/sqrt(n), but its
    # constant factor depends on the sampled grid, so the bound allows 4 times 1/sqrt(n)
    max_rel_deviation = 4 / math.sqrt(n)

    # --- act --------------------------
    estimated_max = sampler.robust_estimated_fx_max

    # --- assert -----------------------
    assert estimated_max == pytest.approx(1.0, rel=max_rel_deviation)


# ==================================================================================================
#  FunctionSampler - Tolerances
# ==================================================================================================
def test_function_sampler_tol_array_local(test_fun_quad):
    # --- arrange ----------------------
    x_min, x_max = -2.0, 1.0
    n = 1000
    dx = 1e-6
    rel_tol_scale = 10.0
    sampler = FunctionSampler(
        test_fun_quad,
        x_min,
        x_max,
        dx=dx,
        rng_seed=RngSeed(42),
        n_fun_samples=n,
        rel_tol_scale=rel_tol_scale,
        n_roots=100,
    )

    expected_tol_array = np.maximum(abs(sampler.fx_values), SMALLEST_NORMAL_FLOAT) * EPS * rel_tol_scale

    # --- act --------------------------
    tol_array = sampler.tol_array_local

    # --- assert -----------------------
    assert np.array_equal(tol_array, expected_tol_array)


def test_function_sampler_tol_array_global(test_fun_quad):
    # --- arrange ----------------------
    x_min, x_max = -2.0, 1.0
    n = 1000
    dx = 1e-6
    rel_tol_scale = 10.0
    sampler = FunctionSampler(
        test_fun_quad,
        x_min,
        x_max,
        dx=dx,
        rng_seed=RngSeed(42),
        n_fun_samples=n,
        rel_tol_scale=rel_tol_scale,
        n_roots=100,
    )

    expected_tol_array = max(sampler.robust_estimated_fx_max, SMALLEST_NORMAL_FLOAT) * EPS * rel_tol_scale * np.ones(n)

    # --- act --------------------------
    tol_array = sampler.tol_array_global

    # --- assert -----------------------
    assert np.array_equal(tol_array, expected_tol_array)


# ==================================================================================================
#  FunctionSampler - Roots
# ==================================================================================================
def f_roots_linear(x: float) -> float:
    return x - 0.1


def f_roots_step(x: float) -> float:
    if x >= 0.1232465789:
        return 1.0
    else:
        return -1.0


def f_roots_sine(x: float, c: float) -> float:
    return math.sin(c * x)


def f_near_underflow(x: float) -> float:
    # function that does _not_ suffer from underflow itself, but _will_ cause underflow when computing f(x)*f(y)
    # for x & y inside [-1, 1]
    return (1e-200) * (x - 0.1)


@pytest.mark.parametrize("n_roots", [10, 100])
@pytest.mark.parametrize(
    "fun",
    [
        f_roots_linear,
        f_roots_step,
        partial(f_roots_sine, c=1.0),
        partial(f_roots_sine, c=10.0),
        partial(f_roots_sine, c=1e3),
        f_near_underflow,
    ],
)
def test_function_sampler_roots(fun: Callable[[float], float], n_roots: int):
    # --- arrange ----------------------
    sampler = FunctionSampler(
        fun, x_min=-1, x_max=1, dx=1e-10, rng_seed=RngSeed(42), n_fun_samples=1000, n_roots=n_roots, rel_tol_scale=10.0
    )
    candidate_root_intervals = sampler.candidate_root_intervals

    # --- act --------------------------
    roots = sampler.roots

    # --- assert -----------------------
    assert len(roots) == min(n_roots, len(candidate_root_intervals))
    for root in roots:
        fx_min, fx_max = fun(root.x_min), fun(root.x_max)
        assert fx_min == root.fx_min
        assert fx_max == root.fx_max
        assert -1.0 <= root.x_min <= root.x_max <= 1.0
        assert root.x_max - root.x_min < (4 * EPS)  # all roots are expected to be sharp
        assert np.sign(fx_min) * np.sign(fx_max) == -1


def test_function_sampler_grid_and_root_search_samples():
    """The samples of the grid and the root search are recorded, and don't include samples that are taken later."""
    # --- arrange ----------------------
    sampler = FunctionSampler(
        f_roots_linear, x_min=-1, x_max=1, dx=1e-10, rng_seed=RngSeed(42), n_fun_samples=1000, n_roots=100
    )
    _ = sampler.roots
    samples_by_end_of_root_search = sampler.function_cache()

    # --- act --------------------------
    _ = sampler.f(0.123456)
    samples = sampler.grid_and_root_search_samples

    # --- assert -----------------------
    assert samples == samples_by_end_of_root_search
    assert set(samples) > set(zip(sampler.x_values, sampler.fx_values))


# ==================================================================================================
#  FunctionSampler - Distances to other sign changes
# ==================================================================================================
@pytest.mark.parametrize(
    "root_positions, expected_distances",
    [
        ([0.1], [(math.inf, math.inf)]),
        ([-0.4, 0.2, 0.6], [(math.inf, 0.6), (0.6, 0.4), (0.4, math.inf)]),
        ([0.2, 0.2 + 1e-7], [(math.inf, 1e-7), (1e-7, math.inf)]),  # these 2 roots are very close together
    ],
)
def test_function_sampler_compute_nearest_sign_change_distances(
    root_positions: list[float], expected_distances: list[tuple[float, float]]
):
    """The distances run from a root to the next root on each side, and are inf if there is none."""
    # --- arrange ----------------------
    sampler = FunctionSampler(
        lambda x: math.prod(x - r for r in root_positions),
        x_min=-1.0,
        x_max=1.0,
        dx=1e-10,
        rng_seed=RngSeed(42),
        n_fun_samples=1000,
        n_roots=100,
    )
    # add a sample between the 2 close roots, because the grid would miss these roots
    sampler.x_values = np.unique([*sampler.x_values, *[r + 5e-8 for r in root_positions]])

    # --- act --------------------------
    distances = [sampler.compute_nearest_sign_change_distances(root) for root in sampler.roots]

    # --- assert -----------------------
    assert np.array(distances) == pytest.approx(np.array(expected_distances), abs=1e-12)


def test_function_sampler_compute_nearest_sign_change_distances_uses_all_sign_changes():
    """The distances also take into account a sign change where `roots` did not search for a root."""
    # --- arrange ----------------------
    # there are 32 roots, 1/16 apart, of which only 10 are analyzed
    sampler = FunctionSampler(
        lambda x: math.sin(16 * math.pi * (x - 0.01)),
        x_min=-1.0,
        x_max=1.0,
        dx=1e-10,
        rng_seed=RngSeed(42),
        n_fun_samples=5000,
        n_roots=10,
    )
    inner_roots = [root for root in sampler.roots if abs(root.x) < 0.9]

    # --- act --------------------------
    distances = [sampler.compute_nearest_sign_change_distances(root) for root in inner_roots]

    # --- assert -----------------------
    assert len(sampler.candidate_root_intervals) > len(sampler.roots) == 10
    assert np.array(distances) == pytest.approx(np.full((len(inner_roots), 2), 1 / 16), abs=1e-2)
