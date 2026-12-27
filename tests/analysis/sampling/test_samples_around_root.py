import math
from collections.abc import Callable

import numpy as np
import pytest

from snuffled._core.analysis.sampling import FunctionSampler, SamplesAroundRoot
from snuffled._core.models.root_analysis import Root
from snuffled._core.utils.constants import LOG2_OF_ZERO
from snuffled._core.utils.rng_seed import RngSeed
from snuffled._core.utils.root_finding import find_odd_root

_DX = 2.0**-30
_FAR_DISTANCE = 2.0**-14.5  # in the middle of halving 15, on a logarithmic scale
_N_HALVINGS = 17  # halvings 0 to 15, and the one after that


# ==================================================================================================
#  Helpers
# ==================================================================================================
def _new_function_sampler(fun: Callable[[float], float], *, x_min: float = -1.0, x_max: float = 1.0) -> FunctionSampler:
    """Return a function sampler of `fun` on [x_min, x_max]."""
    return FunctionSampler(
        fun=fun, x_min=x_min, x_max=x_max, dx=_DX, rng_seed=RngSeed(1), n_fun_samples=100, n_roots=100
    )


def _new_samples(
    function_sampler: FunctionSampler,
    *,
    root: Root | None = None,
    seed: int = 0,
    n_passes: int = 3,
    far_distance: float = _FAR_DISTANCE,
) -> SamplesAroundRoot:
    """Return the samples around `root`, or around the only root that the sample grid shows."""
    if root is None:
        (root,) = function_sampler.roots
    return SamplesAroundRoot.from_root(
        root, function_sampler, RngSeed(seed), n_passes=n_passes, far_distance=far_distance
    )


# ==================================================================================================
#  Halvings and values
# ==================================================================================================
def test_samples_around_root_in_middle():
    """A root in the middle has 1 sample per pass and halving on both sides, up to 1 halving past the far distance."""
    # --- act --------------------------
    samples = _new_samples(_new_function_sampler(lambda x: 8 * x))

    # --- assert -----------------------
    assert samples.log2_abs_fx.shape == samples.is_sampled.shape == (3, 2, _N_HALVINGS)
    assert np.array_equal(np.floor(samples.log2_distances_in_dx), np.tile(np.arange(_N_HALVINGS), (3, 1)))
    assert np.all(samples.is_sampled)
    assert np.all(samples.is_start_in_interval)
    # log2(|f|) = log2(8 * distance) = 3 + log2(distance / dx) + log2(dx)
    for i_side in [0, 1]:
        assert samples.log2_abs_fx[:, i_side] == pytest.approx(3 + samples.log2_distances_in_dx - 30, abs=1e-6)


def test_samples_around_root_passes_differ_only_in_places():
    """Each pass samples at other places, and a pass doesn't depend on the number of passes."""
    # --- arrange ----------------------
    function_sampler = _new_function_sampler(lambda x: x)

    # --- act --------------------------
    samples = _new_samples(function_sampler, n_passes=3)
    samples_first_pass = _new_samples(function_sampler, n_passes=1)

    # --- assert -----------------------
    assert not np.any(samples.log2_distances_in_dx[0] == samples.log2_distances_in_dx[1])
    assert np.array_equal(samples.log2_distances_in_dx[:1], samples_first_pass.log2_distances_in_dx)
    assert np.array_equal(samples.log2_abs_fx[:1], samples_first_pass.log2_abs_fx)


@pytest.mark.parametrize("log2_edge_distance_in_dx, expected_n_halvings_left", [(10, 10), (25, _N_HALVINGS)])
def test_samples_around_root_near_edge(log2_edge_distance_in_dx: int, expected_n_halvings_left: int):
    """The side toward a near edge exists only up to that edge, and the other side up to beyond the far distance."""
    # --- arrange ----------------------
    function_sampler = _new_function_sampler(lambda x: x, x_min=-_DX * 2.0**log2_edge_distance_in_dx)

    # --- act --------------------------
    samples = _new_samples(function_sampler)

    # --- assert -----------------------
    assert np.sum(samples.is_start_in_interval, axis=1).tolist() == [expected_n_halvings_left, _N_HALVINGS]
    n_sampled = np.sum(samples.is_sampled, axis=2)
    assert np.all(n_sampled <= [expected_n_halvings_left, _N_HALVINGS])
    assert np.all(n_sampled >= [expected_n_halvings_left - 1, _N_HALVINGS])


def test_samples_around_root_zeros():
    """LOG2_OF_ZERO marks the samples at which f is exactly 0, and such samples don't end a side."""
    # --- act --------------------------
    samples = _new_samples(_new_function_sampler(lambda x: 0.0 if abs(x) < 2.0**-20 else x))

    # --- assert -----------------------
    is_zero = samples.log2_abs_fx == LOG2_OF_ZERO
    assert np.all(is_zero[..., :9])
    assert not np.any(is_zero[..., 11:])
    assert np.all(samples.is_sampled)


def test_samples_around_root_finite_for_extreme_values():
    """The logarithms are finite for the smallest subnormal and the largest values of f."""
    # --- act --------------------------
    samples_small = _new_samples(_new_function_sampler(lambda x: math.copysign(5e-324, x)))
    samples_large = _new_samples(_new_function_sampler(lambda x: math.copysign(math.inf, x)))

    # --- assert -----------------------
    assert np.all(np.isfinite(samples_small.log2_abs_fx))
    assert np.all(np.isfinite(samples_large.log2_abs_fx))


# ==================================================================================================
#  End of a side
# ==================================================================================================
def test_samples_around_root_ends_halfway_to_root_of_grid():
    """A side ends halfway to the next root that the sample grid shows, and the halvings beyond stay unsampled."""
    # --- arrange ----------------------
    function_sampler = _new_function_sampler(lambda x: x * (x - 0.5))
    root = min(function_sampler.roots, key=lambda r: abs(r.x))

    # --- act --------------------------
    samples = _new_samples(function_sampler, root=root, far_distance=0.75)

    # --- assert -----------------------
    distances = _DX * np.exp2(samples.log2_distances_in_dx)  # per pass and halving
    assert np.array_equal(samples.is_sampled[:, 1], distances <= 0.25)
    assert np.array_equal(samples.is_sampled[:, 0], distances <= 1.0)


@pytest.mark.parametrize("seed", range(5))
def test_samples_around_root_ends_halfway_to_wrong_sign(seed: int):
    """In each pass, a side ends halfway to the first sample whose sign shows a root that the sample grid misses."""
    # --- arrange ----------------------
    width = 2.0**-20  # f is negative from `width` to 8 * `width`, which the coarse grid doesn't show
    function_sampler = _new_function_sampler(lambda x: -1.0 if width < x < 8 * width else x)
    root = find_odd_root(function_sampler.f, x_min=-0.5 * width, x_max=0.4 * width, dx_min=1e-30)
    function_sampler.roots = [root]  # without this, bisection can find another of the 3 roots

    # --- act --------------------------
    samples = _new_samples(function_sampler, root=root, seed=seed)

    # --- assert -----------------------
    for i_pass, distances in enumerate(_DX * np.exp2(samples.log2_distances_in_dx)):
        first_wrong_sign_sample_distance = np.min(distances[distances > width])
        assert np.array_equal(samples.is_sampled[i_pass, 1], distances <= 0.5 * first_wrong_sign_sample_distance)
    assert np.all(samples.is_sampled[:, 0])


@pytest.mark.parametrize("seed", range(5))
def test_samples_around_root_drops_side_that_starts_with_wrong_sign(seed: int):
    """All samples of a side are dropped if the one nearest to the root has the wrong sign."""
    # --- arrange ----------------------
    # f is negative from dx to 4 * dx, so the first sample on the right side has the wrong sign
    function_sampler = _new_function_sampler(lambda x: -1.0 if _DX < x < 4 * _DX else x)
    root = find_odd_root(function_sampler.f, x_min=-0.5 * _DX, x_max=0.4 * _DX, dx_min=1e-30)
    function_sampler.roots = [root]  # without this, bisection can find another of the 3 roots

    # --- act --------------------------
    samples = _new_samples(function_sampler, root=root, seed=seed)

    # --- assert -----------------------
    assert not np.any(samples.is_sampled[:, 1])
    assert samples.compute_median_point(side=+1, max_distance=_FAR_DISTANCE) is None


@pytest.mark.parametrize("seed", range(5))
def test_samples_around_root_ignores_single_sample(seed: int):
    """A side with a single sample counts as a side without samples, because 1 sample shows no slope."""
    # --- arrange ----------------------
    function_sampler = _new_function_sampler(
        lambda x: x, x_min=-2 * _DX
    )  # only the first halving fits on the left side

    # --- act --------------------------
    samples = _new_samples(function_sampler, seed=seed)

    # --- assert -----------------------
    assert not np.any(samples.is_sampled[:, 0])
    assert np.all(samples.is_sampled[:, 1])
    assert samples.log2_abs_fx_at_distance_dx[0] == samples.log2_abs_fx_at_far_sample[0] == LOG2_OF_ZERO


# ==================================================================================================
#  Samples at exact distances
# ==================================================================================================
def test_samples_around_root_at_exact_distances():
    """Each side has 1 sample at the distance dx, and 1 at the far distance."""
    # --- act --------------------------
    samples = _new_samples(_new_function_sampler(lambda x: x if x < 0 else 8 * x))

    # --- assert -----------------------
    assert samples.log2_abs_fx_at_distance_dx == pytest.approx([-30.0, -27.0])
    assert samples.log2_abs_fx_at_far_sample == pytest.approx([-14.5, -11.5])


def test_samples_around_root_far_sample_moves_closer_with_near_root():
    """If a pass ends before the far distance, the far sample lies at the start of that pass's last sampled halving."""
    # --- arrange ----------------------
    next_root = 2.0**-18.5
    function_sampler = _new_function_sampler(lambda x: x * (next_root - x) * (x + 2.0))
    root = find_odd_root(function_sampler.f, x_min=-0.5 * next_root, x_max=0.6 * next_root, dx_min=1e-30)
    function_sampler.roots = [root]

    # --- act --------------------------
    samples = _new_samples(function_sampler, root=root)

    # --- assert -----------------------
    min_last_halving = np.min(np.sum(samples.is_sampled[:, 1], axis=1)) - 1
    far_sample_distance = _DX * 2.0**min_last_halving
    assert far_sample_distance < next_root
    assert samples.log2_abs_fx_at_far_sample[1] == pytest.approx(
        math.log2(function_sampler.f(root.x + far_sample_distance))
    )
    assert samples.log2_abs_fx_at_far_sample[0] == pytest.approx(
        math.log2(abs(function_sampler.f(root.x - _FAR_DISTANCE)))
    )


@pytest.mark.parametrize("seed", range(5))
def test_samples_around_root_far_sample_ignores_passes_that_miss_other_roots(seed: int):
    """The far sample lies before the nearest other root, even if some passes miss the other roots."""
    # --- arrange ----------------------
    spacing = 2.0**-14.7  # the next root lies just before the far distance
    function_sampler = _new_function_sampler(lambda x: math.sin(math.pi * x / spacing))
    root = find_odd_root(function_sampler.f, x_min=-0.5 * spacing, x_max=0.4 * spacing, dx_min=1e-30)
    function_sampler.roots = [root]
    # hide the other roots that the sample grid shows, so that only a pass's own samples can reveal another root
    function_sampler.compute_nearest_sign_change_distances = lambda _: np.array([np.inf, np.inf])

    # --- act --------------------------
    samples = _new_samples(function_sampler, root=root, seed=seed, n_passes=20)

    # --- assert -----------------------
    n_sampled_halvings = np.sum(samples.is_sampled, axis=2)  # each row is a pass, each column is a side
    for i_side in [0, 1]:
        far_sample_distance = _DX * 2.0 ** (np.min(n_sampled_halvings[:, i_side]) - 1)
        assert np.max(n_sampled_halvings[:, i_side]) == _N_HALVINGS  # at least 1 pass misses the other roots
        assert far_sample_distance < spacing
        assert samples.log2_abs_fx_at_far_sample[i_side] == pytest.approx(
            math.log2(math.sin(math.pi * far_sample_distance / spacing)), abs=1e-6
        )


def test_samples_around_root_far_sample_ignores_passes_without_samples():
    """A pass without samples on a side doesn't affect where the far sample of that side lies."""
    # --- act / assert -----------------
    compute_far_sample_distance = SamplesAroundRoot._compute_far_sample_distance
    assert compute_far_sample_distance(np.array([0, 12, 14]), dx=_DX, far_distance=_FAR_DISTANCE) == _DX * 2.0**11
    assert compute_far_sample_distance(np.array([0, 17]), dx=_DX, far_distance=_FAR_DISTANCE) == _FAR_DISTANCE
    assert compute_far_sample_distance(np.array([0, 0]), dx=_DX, far_distance=_FAR_DISTANCE) is None


@pytest.mark.parametrize("fx_in_band", [0.0, -1.0])
def test_samples_around_root_wrong_sign_at_exact_distance_counts_as_zero(fx_in_band: float):
    """An f of 0 and an f with the wrong sign at an exact distance both give LOG2_OF_ZERO."""
    # --- arrange ----------------------
    # the random samples don't hit the narrow band around the far distance on the right side
    function_sampler = _new_function_sampler(lambda x: fx_in_band if abs(x / _FAR_DISTANCE - 1.0) < 1e-6 else x)

    # --- act --------------------------
    samples = _new_samples(function_sampler)

    # --- assert -----------------------
    assert samples.log2_abs_fx_at_far_sample == pytest.approx([-14.5, LOG2_OF_ZERO])
    assert np.all(samples.is_sampled)


# ==================================================================================================
#  Median point
# ==================================================================================================
@pytest.mark.parametrize("side", [-1, 1])
def test_samples_around_root_compute_median_point(side: int):
    """The median point covers the samples of 1 side in all passes, up to the given distance."""
    # --- arrange ----------------------
    max_distance = _DX * 2.0**5.5
    samples = _new_samples(_new_function_sampler(lambda x: x if x < 0 else x**3))

    # --- act --------------------------
    median_point = samples.compute_median_point(side=side, max_distance=max_distance)

    # --- assert -----------------------
    distances = _DX * np.exp2(samples.log2_distances_in_dx)  # per pass and halving
    assert median_point.log2_distance == pytest.approx(np.median(np.log2(distances[distances <= max_distance])))
    assert median_point.log2_abs_fx == pytest.approx((1 if side == -1 else 3) * median_point.log2_distance)
