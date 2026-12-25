import math
from collections.abc import Callable

import pytest

from snuffled._core.analysis import FunctionSampler
from snuffled._core.models import FunctionProperty
from snuffled._core.utils.rng_seed import RngSeed
from tests.analysis.helpers import new_function_analyser
from tests.helpers import noise_from_float


def _compute_score(fun: Callable[[float], float], *, dx: float = 1e-9, n_fun_samples: int = 10_000) -> float:
    """Return the `NON_MONOTONIC` score of `fun` on [-1, 1]."""
    function_sampler = FunctionSampler(
        fun, x_min=-1.0, x_max=1.0, dx=dx, rng_seed=RngSeed(42), n_fun_samples=n_fun_samples, n_roots=100
    )
    return new_function_analyser(function_sampler).extract_property(FunctionProperty.NON_MONOTONIC)


def _f_swings(x: float, *, depth: float, frequency: float) -> float:
    """Return a function with 1 root, at x = 0, that keeps falling back by up to the share `depth` of its size."""
    return (1 - depth * math.sin(frequency * x) ** 2) * math.tanh(x)


# ==================================================================================================
#  Functions with a known answer
# ==================================================================================================
@pytest.mark.parametrize("dx", [1e-14, 1e-9, 1e-4])
@pytest.mark.parametrize(
    "fun",
    [
        # f only rises or only falls
        lambda x: 7 * (x - 0.3),
        lambda x: math.exp(-300 * x) - 1,
        lambda x: math.copysign(abs(x) ** 0.1, x),
        lambda x: math.floor(20 * x) + 0.5,
        lambda x: 1e6 + x if x > 0.995 else 0.0,
        # f only varies by rounding errors, on either side of a step for the second function
        lambda x: math.sin(1000 * x) ** 2 + math.cos(1000 * x) ** 2,
        lambda x: math.copysign(0.5, x) * (math.sin(1000 * x) ** 2 + math.cos(1000 * x) ** 2),
        # f falls on both sides of a pole
        lambda x: 1 / (x - 0.1) if x != 0.1 else math.inf,
        # f is 0 nearly everywhere
        lambda x: 1.0 if x == 0.0 else 0.0,
    ],
)
def test_function_analyser_non_monotonic_is_zero(fun: Callable[[float], float], dx: float):
    """The score is 0 for a function that never reverses direction, except by rounding errors or at a pole."""
    # --- act / assert -----------------
    assert _compute_score(fun, dx=dx) == 0.0


@pytest.mark.parametrize(
    "fun, expected_score",
    [
        (lambda x: x * (1 + 0.01 * noise_from_float(x)), 0.04),
        (lambda x: x * (1 + 0.1 * math.sin(60 * x)), 0.05),
        (lambda x: x * (1 + 0.9 * math.sin(60 * x)), 0.31),
        (lambda x: x * (1 + 0.9 * math.sin(1e5 * x)), 0.55),
        (lambda x: 2.0 ** (500 * noise_from_float(x)), 1.0),
    ],
)
def test_function_analyser_non_monotonic_known_answers(fun: Callable[[float], float], expected_score: float):
    """The score matches its known value."""
    # --- act / assert -----------------
    assert _compute_score(fun) == pytest.approx(expected_score, abs=0.03)


def test_function_analyser_non_monotonic_narrow_dip():
    """A single narrow dip gives a low score, even if f falls to nearly 0 in it."""
    # --- act / assert -----------------
    assert 0.0 < _compute_score(lambda x: 2 + x - 2.4 * math.exp(-(((x - 0.4) / 0.01) ** 2))) < 0.1


# ==================================================================================================
#  Trends
# ==================================================================================================
def test_function_analyser_non_monotonic_rises_with_depth():
    """The score rises if f falls back further."""
    # --- act --------------------------
    scores = [_compute_score(lambda x, d=d: _f_swings(x, depth=d, frequency=100)) for d in (0.03, 0.1, 0.3, 0.6, 0.9)]

    # --- assert -----------------------
    assert scores == sorted(scores)
    assert scores[0] < 0.03
    assert scores[-1] > 0.3


def test_function_analyser_non_monotonic_rises_with_number_of_swings():
    """The score rises if f reverses direction more often."""
    # --- act --------------------------
    scores = [_compute_score(lambda x, k=k: _f_swings(x, depth=0.9, frequency=k)) for k in (1, 10, 100, 1e3, 1e4)]

    # --- assert -----------------------
    assert scores == sorted(scores)
    assert scores[0] < 0.05
    assert scores[-1] > 0.45


# ==================================================================================================
#  Invariances
# ==================================================================================================
# the factors are powers of 2, because multiplying by them adds no rounding errors to f(x)
@pytest.mark.parametrize("scale", [-1.0, 2.0**-900, 2.0**900])
def test_function_analyser_non_monotonic_unchanged_by_scaling(scale: float):
    """The score is the same if f is negated, or multiplied by a power of 2."""
    # --- act --------------------------
    score = _compute_score(lambda x: _f_swings(x, depth=0.9, frequency=100))
    score_of_scaled_f = _compute_score(lambda x: scale * _f_swings(x, depth=0.9, frequency=100))

    # --- assert -----------------------
    assert score_of_scaled_f == pytest.approx(score, rel=1e-12)


@pytest.mark.parametrize("n_fun_samples", [3000, 30_000])
def test_function_analyser_non_monotonic_unchanged_by_number_of_samples(n_fun_samples: int):
    """The score of a function with noise is the same for any number of samples, up to the effect of the seed."""

    # --- arrange ----------------------
    def fun(x: float) -> float:
        return x * (1 + 0.1 * noise_from_float(x))

    # --- act / assert -----------------
    assert _compute_score(fun, n_fun_samples=n_fun_samples) == pytest.approx(_compute_score(fun), abs=0.02)
