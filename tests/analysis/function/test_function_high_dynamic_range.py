import math
from collections.abc import Callable

import pytest

from snuffled._core.analysis import FunctionSampler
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
#  Functions with a known answer
# ==================================================================================================
@pytest.mark.parametrize("n_doublings", [32, 64, 256, 512])
def test_function_analyser_high_dynamic_range_exponential(n_doublings: int):
    """The score of an exponential rises by the same amount for each factor of 2 in its number of doublings, up to 1."""
    # --- act --------------------------
    score_of_half_n_doublings, score, score_of_double_n_doublings = [
        _compute_score(lambda x, n=n: 2.0 ** (n * x / 2)) for n in (n_doublings / 2, n_doublings, 2 * n_doublings)
    ]

    # --- assert -----------------------
    assert score_of_double_n_doublings - score == pytest.approx(score - score_of_half_n_doublings, rel=1e-9)
    # the steepest exponential that stays within the range of float64 doubles 1024 times, from 1 to the largest float,
    # and scores 1; so extrapolating to 1024 doublings, with the same rise per factor of 2, has to give a score of 1
    assert score + math.log2(1024 / n_doublings) * (score - score_of_half_n_doublings) == pytest.approx(1.0, rel=1e-9)


@pytest.mark.parametrize("dx", [1e-14, 1e-9, 1e-4, 1e-2])
@pytest.mark.parametrize(
    "fun, expected_score",
    [
        (lambda x: x**3, 0.18),
        (lambda x: abs(x) ** 16, 0.49),
        (lambda x: math.exp(10 * x) - 1, 0.20),
        (lambda x: math.exp(100 * x) - 1, 0.62),
        (lambda x: math.exp(300 * x) - 1, 0.83),
    ],
)
def test_function_analyser_high_dynamic_range_known_answers(
    fun: Callable[[float], float], expected_score: float, dx: float
):
    """The score matches its known value, whatever `dx` is."""
    # --- act / assert -----------------
    assert _compute_score(fun, dx=dx) == pytest.approx(expected_score, abs=0.04)


@pytest.mark.parametrize(
    "fun",
    [
        lambda x: 3.0,
        lambda x: -1.0 if x < 0 else 1.0,
        lambda x: 0.0,
        lambda x: 1.0 if x == 0.0 else 0.0,  # f is 0 nearly everywhere, so every sub-interval is left out
    ],
)
def test_function_analyser_high_dynamic_range_is_zero(fun: Callable[[float], float]):
    """The score is 0 for a function whose |f| is the same everywhere, or 0 nearly everywhere."""
    # --- act / assert -----------------
    assert _compute_score(fun) == 0.0


@pytest.mark.parametrize("dx", [1e-14, 1e-9, 1e-4, 1e-2])
@pytest.mark.parametrize("x_root", [-0.999, -0.3, 0.0, 0.5, 0.95, 1.0, 5.0])
def test_function_analyser_high_dynamic_range_line(x_root: float, dx: float):
    """The score of a line is about 0, wherever its root lies and whatever `dx` is."""
    # --- act / assert -----------------
    assert _compute_score(lambda x: 7 * (x - x_root), dx=dx) <= 0.03


def test_function_analyser_high_dynamic_range_is_at_most_one():
    """The score is limited to 1 for exp(700*x), which starts far below 1 and so has more than 1024 doublings."""
    # --- act / assert -----------------
    assert _compute_score(lambda x: math.exp(700 * x)) == 1.0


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
    """Noise of 1% of f hardly changes the score."""
    # --- act --------------------------
    score = _compute_score(lambda x: x**3)
    score_with_noise = _compute_score(lambda x: x**3 * (1 + 0.01 * noise_from_float(x)))

    # --- assert -----------------------
    assert score_with_noise == pytest.approx(score, abs=0.002)
