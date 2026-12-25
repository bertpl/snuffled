import math
from collections.abc import Callable

import numpy as np
import pytest

from snuffled._core.analysis import FunctionSampler
from snuffled._core.analysis.function.helpers_high_dynamic_range import high_dynamic_range_score
from snuffled._core.analysis.sampling import RandomSubIntervals
from snuffled._core.models import FunctionProperty
from snuffled._core.utils.rng_seed import RngSeed
from tests.analysis.helpers import new_function_analyser
from tests.helpers import noise_from_float


def _compute_score(fun: Callable[[float], float], *, dx: float = 1e-9) -> float:
    """Return the `HIGH_DYNAMIC_RANGE` score of `fun` on [-1, 1]."""
    function_sampler = FunctionSampler(
        fun, x_min=-1.0, x_max=1.0, dx=dx, rng_seed=RngSeed(42), n_fun_samples=10_000, n_roots=100
    )
    return new_function_analyser(function_sampler).extract_property(FunctionProperty.HIGH_DYNAMIC_RANGE)


# ==================================================================================================
#  Score of given sub-intervals
# ==================================================================================================
@pytest.mark.parametrize(
    "fx_left, fx_right, expected_score",
    [
        ([1.0], [1.0], 0.0),
        ([-3.0], [3.0], 0.0),  # the signs of f don't matter
        ([1.0], [2.0**16], 0.5),
        ([2.0**16], [-1.0], 0.5),
        ([1.0, 1.0], [1.0, 2.0**32], 0.5),  # the doublings are averaged before they are turned into a score
        ([0.0, 1.0, 1.0], [1.0, 0.0, 2.0**16], 0.5),  # a sub-interval with a 0 at either end is skipped
        ([0.0, 1.0], [0.0, 0.0], 0.0),  # every sub-interval is skipped
        ([2.0**-1074], [2.0**-1058], 0.5),  # both values are subnormal
    ],
)
def test_high_dynamic_range_score(fx_left: list[float], fx_right: list[float], expected_score: float):
    """The score matches its known value for sub-intervals with the given values of f at their ends."""
    # --- arrange ----------------------
    sub_intervals = RandomSubIntervals(
        widths=np.ones(len(fx_left)), fx_left=np.array(fx_left), fx_right=np.array(fx_right)
    )

    # --- act / assert -----------------
    assert high_dynamic_range_score(sub_intervals) == pytest.approx(expected_score, abs=1e-12)


# ==================================================================================================
#  Functions with a known answer
# ==================================================================================================
@pytest.mark.parametrize("k", [1, 10, 30, 100, 300])
def test_function_analyser_high_dynamic_range_exponential(k: int):
    """The score of exp(k*x), which has no roots, follows from the average width of the sub-intervals."""
    # --- arrange ----------------------
    # |f| doubles k * log2(e) times per unit of x, wherever a sub-interval lies. For widths that are spread evenly on a
    # logarithmic scale from a to b, the average width is (b - a) / ln(b / a).
    min_width, max_width = math.sqrt(1e-9 * 2.0), 2.0
    mean_width = (max_width - min_width) / math.log(max_width / min_width)
    mean_n_doublings = k * math.log2(math.e) * mean_width

    # --- act --------------------------
    score = _compute_score(lambda x: math.exp(k * x))

    # --- assert -----------------------
    assert score == pytest.approx(mean_n_doublings / (mean_n_doublings + 16), abs=0.001)


@pytest.mark.parametrize(
    "fun",
    [
        lambda x: 3.0,
        lambda x: -1.0 if x < 0 else 1.0,
        lambda x: 0.0,
        lambda x: 1.0 if x == 0.0 else 0.0,  # f is 0 nearly everywhere, so every sub-interval is skipped
    ],
)
def test_function_analyser_high_dynamic_range_is_zero(fun: Callable[[float], float]):
    """The score is 0 for a function whose |f| is the same everywhere, or 0 nearly everywhere."""
    # --- act / assert -----------------
    assert _compute_score(fun) == 0.0


@pytest.mark.parametrize("dx", [1e-14, 1e-9, 2e-6])
@pytest.mark.parametrize("x_root", [-0.999, -0.3, 0.0, 0.5, 0.95, 1.0, 5.0])
def test_function_analyser_high_dynamic_range_line(x_root: float, dx: float):
    """The score of a line stays low wherever its root lies, for a `dx` of at most 1e-6 times the interval width."""
    # --- act / assert -----------------
    assert _compute_score(lambda x: 7 * (x - x_root), dx=dx) <= 0.05


def test_function_analyser_high_dynamic_range_rises_gradually():
    """The score rises gradually as f with a root gets larger at one side of that root."""
    # --- act --------------------------
    scores = [_compute_score(lambda x, k=k: math.exp(k * x) - 1) for k in [1, 10, 30, 100, 300]]

    # --- assert -----------------------
    assert scores == pytest.approx([0.03, 0.08, 0.20, 0.45, 0.71], abs=0.02)


# ==================================================================================================
#  Invariances
# ==================================================================================================
# the factors are powers of 2, because multiplying by them adds no rounding errors to f(x)
@pytest.mark.parametrize("scale", [-1.0, 2.0**-200, 2.0**200])
def test_function_analyser_high_dynamic_range_unchanged_by_scaling(scale: float):
    """The score is the same if f is negated, or multiplied by a power of 2."""

    # --- arrange ----------------------
    def fun(x: float) -> float:
        return math.exp(20 * x) - 0.5

    # --- act --------------------------
    score = _compute_score(fun)
    score_of_scaled_f = _compute_score(lambda x: scale * fun(x))

    # --- assert -----------------------
    assert score_of_scaled_f == pytest.approx(score, rel=1e-12)


def test_function_analyser_high_dynamic_range_unchanged_by_mirroring():
    """The score is the same if x is mirrored, up to the effect of the random places of the sub-intervals."""
    # --- act --------------------------
    score = _compute_score(lambda x: math.exp(100 * x) - 0.5)
    score_of_mirrored_f = _compute_score(lambda x: math.exp(-100 * x) - 0.5)

    # --- assert -----------------------
    assert score_of_mirrored_f == pytest.approx(score, abs=0.02)


def test_function_analyser_high_dynamic_range_hardly_changed_by_noise():
    """Noise of 1% of f hardly changes the score of a line."""
    # --- act --------------------------
    score = _compute_score(lambda x: x)
    score_with_noise = _compute_score(lambda x: x * (1 + 0.01 * noise_from_float(x)))

    # --- assert -----------------------
    assert score_with_noise == pytest.approx(score, abs=0.002)
