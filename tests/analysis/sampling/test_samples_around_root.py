import math
from collections.abc import Callable

import numpy as np
import pytest

from snuffled._core.analysis.sampling import FunctionSampler, SamplesAroundRoot
from snuffled._core.utils.rng_seed import RngSeed
from snuffled._core.utils.root_finding import find_odd_root

_DX = 2.0**-30


def _new_function_sampler(fun: Callable[[float], float], *, x_min: float = -1.0, x_max: float = 1.0) -> FunctionSampler:
    """Return a function function_sampler of `fun` on [x_min, x_max]."""
    return FunctionSampler(
        fun=fun, x_min=x_min, x_max=x_max, dx=_DX, rng_seed=RngSeed(1), n_fun_samples=100, n_roots=100
    )


def _sample_around_single_root(function_sampler: FunctionSampler, seed: int = 0) -> SamplesAroundRoot:
    """Return the samples around the only root that the sample grid of `function_sampler` shows."""
    (root,) = function_sampler.roots
    return SamplesAroundRoot.from_root(root, function_sampler, RngSeed(seed))


# ==================================================================================================
#  Halvings and values
# ==================================================================================================
def test_samples_around_root_in_middle():
    """A root in the middle has 1 sample in each halving on both sides, up to the interval edge."""
    # --- act --------------------------
    samples = _sample_around_single_root(_new_function_sampler(lambda x: 8 * x))

    # --- assert -----------------------
    assert samples.log2_farther_edge_distance_in_dx == pytest.approx(30, abs=1e-6)
    assert np.array_equal(np.floor(samples.log2_distances_in_dx), np.arange(len(samples.log2_distances_in_dx)))
    assert np.all(samples.is_sampled[:, :30])
    assert np.all(samples.is_start_in_interval[:, :30])
    # log2(|f|) = log2(8 * distance) = 3 + log2(distance / dx) + log2(dx)
    assert samples.log2_abs_fx[:, :30] == pytest.approx(
        np.tile(3 + samples.log2_distances_in_dx[:30] - 30, (2, 1)), abs=1e-6
    )


def test_samples_around_root_near_edge():
    """The side toward a near edge exists only up to that edge, and the halvings run up to the farther edge."""
    # --- act --------------------------
    samples = _sample_around_single_root(_new_function_sampler(lambda x: x, x_min=-(2.0**-20)))

    # --- assert -----------------------
    assert samples.log2_farther_edge_distance_in_dx == pytest.approx(30, abs=1e-6)
    assert np.sum(samples.is_start_in_interval, axis=1).tolist() == [10, 30]
    assert np.all(np.sum(samples.is_sampled, axis=1) <= [10, 30])
    assert np.all(np.sum(samples.is_sampled, axis=1) >= [9, 29])


def test_samples_around_root_zeros():
    """LOG2_OF_ZERO marks the samples at which f is exactly 0, and such samples don't end a side."""
    # --- act --------------------------
    samples = _sample_around_single_root(_new_function_sampler(lambda x: 0.0 if abs(x) < 2.0**-10 else x))

    # --- assert -----------------------
    is_zero = samples.log2_abs_fx == SamplesAroundRoot.LOG2_OF_ZERO
    assert np.all(is_zero[:, :19])
    assert not np.any(is_zero[:, 21:30])
    assert np.all(samples.is_sampled[:, :30])


# ==================================================================================================
#  End of a side
# ==================================================================================================
def test_samples_around_root_ends_halfway_to_root_of_grid():
    """A side ends halfway to the next root that the sample grid shows, and the halvings beyond stay unsampled."""
    # --- arrange ----------------------
    function_sampler = _new_function_sampler(lambda x: x * (x - 0.5))
    root = min(function_sampler.roots, key=lambda r: abs(r.x))

    # --- act --------------------------
    samples = SamplesAroundRoot.from_root(root, function_sampler, RngSeed(0))

    # --- assert -----------------------
    distances = _DX * np.exp2(samples.log2_distances_in_dx)
    assert np.array_equal(samples.is_sampled[1], distances <= 0.25)
    assert np.array_equal(samples.is_sampled[0], distances <= 1.0)


@pytest.mark.parametrize("seed", range(5))
def test_samples_around_root_ends_halfway_to_wrong_sign(seed: int):
    """A side ends halfway to the first sample whose sign shows a root that the sample grid misses."""
    # --- arrange ----------------------
    width = 2.0**-12  # f is negative from `width` to 8 * `width`, which the coarse grid doesn't show
    function_sampler = _new_function_sampler(lambda x: -1.0 if width < x < 8 * width else x)
    root = find_odd_root(function_sampler.f, x_min=-0.5 * width, x_max=0.4 * width, dx_min=1e-30)
    function_sampler.roots = [root]  # without this, bisection can find another of the 3 roots

    # --- act --------------------------
    samples = SamplesAroundRoot.from_root(root, function_sampler, RngSeed(seed))

    # --- assert -----------------------
    distances = _DX * np.exp2(samples.log2_distances_in_dx)
    first_wrong_sign_sample_distance = np.min(distances[distances > width])
    assert np.array_equal(samples.is_sampled[1], distances <= 0.5 * first_wrong_sign_sample_distance)
    assert np.sum(samples.is_sampled[0]) >= 29
    assert samples.first_wrong_sign_sample_distances.tolist() == [math.inf, first_wrong_sign_sample_distance]


@pytest.mark.parametrize("seed", range(5))
def test_samples_around_root_keeps_wrong_sign_sample_distance_of_dropped_side(seed: int):
    """The distance to a sample with the wrong sign is reported, also if the side has too few samples to be kept."""
    # --- arrange ----------------------
    # f is negative from dx to 4 * dx, so the first sample on the right side has the wrong sign
    function_sampler = _new_function_sampler(lambda x: -1.0 if _DX < x < 4 * _DX else x)
    root = find_odd_root(function_sampler.f, x_min=-0.5 * _DX, x_max=0.4 * _DX, dx_min=1e-30)
    function_sampler.roots = [root]  # without this, bisection can find another of the 3 roots

    # --- act --------------------------
    samples = SamplesAroundRoot.from_root(root, function_sampler, RngSeed(seed))

    # --- assert -----------------------
    first_distance = _DX * np.exp2(samples.log2_distances_in_dx[0])
    assert not np.any(samples.is_sampled[1])
    assert samples.first_wrong_sign_sample_distances.tolist() == [math.inf, first_distance]


@pytest.mark.parametrize("seed", range(5))
def test_samples_around_root_ignores_single_sample(seed: int):
    """A side with a single sample counts as a side without samples, because 1 sample shows no slope."""
    # --- arrange ----------------------
    function_sampler = _new_function_sampler(
        lambda x: x, x_min=-2 * _DX
    )  # only the first halving fits on the left side

    # --- act --------------------------
    samples = _sample_around_single_root(function_sampler, seed)

    # --- assert -----------------------
    assert not np.any(samples.is_sampled[0])
    assert np.sum(samples.is_sampled[1]) >= 29


def test_samples_around_root_finite_for_extreme_values():
    """The logarithms are finite for the smallest subnormal and the largest values of f."""
    # --- act --------------------------
    samples_small = _sample_around_single_root(_new_function_sampler(lambda x: math.copysign(5e-324, x)))
    samples_large = _sample_around_single_root(_new_function_sampler(lambda x: math.copysign(math.inf, x)))

    # --- assert -----------------------
    assert np.all(np.isfinite(samples_small.log2_abs_fx))
    assert np.all(np.isfinite(samples_large.log2_abs_fx))
