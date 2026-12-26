import math
import sys
from collections.abc import Callable

import pytest

from snuffled._core.analysis import FunctionSampler
from snuffled._core.models import FunctionProperty
from snuffled._core.utils.rng_seed import RngSeed
from tests.analysis.helpers import new_function_analyser
from tests.helpers import noise_from_float


def _compute_score(fun: Callable[[float], float], *, dx: float = 1e-9) -> float:
    """Return the `NONLINEAR` score of `fun` on [-1, 1]."""
    function_sampler = FunctionSampler(
        fun, x_min=-1.0, x_max=1.0, dx=dx, rng_seed=RngSeed(42), n_fun_samples=10_000, n_roots=100
    )
    return new_function_analyser(function_sampler).extract_property(FunctionProperty.NONLINEAR)


# ==================================================================================================
#  Functions with a known answer
# ==================================================================================================
@pytest.mark.parametrize("dx", [1e-14, 1e-9, 1e-4])
@pytest.mark.parametrize(
    "fun",
    [
        # f is a line, with its root anywhere
        lambda x: 7 * (x + 0.999),
        lambda x: 7 * (x - 0.3),
        lambda x: -7 * (x - 5.0),
        # f is constant, or only varies by rounding errors
        lambda x: 0.0,
        lambda x: 3.0,
        lambda x: math.sin(1000 * x) ** 2 + math.cos(1000 * x) ** 2,
    ],
)
def test_function_analyser_nonlinear_is_zero(fun: Callable[[float], float], dx: float):
    """The score is 0 for a line and for a constant, except for the effect of rounding errors."""
    # --- act / assert -----------------
    assert _compute_score(fun, dx=dx) == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
    "fun, expected_score",
    [
        (lambda x: x + 0.2 * x * abs(x), 0.01),
        (lambda x: x + 30 if x > 0.3 else x, 0.15),
        (lambda x: math.floor(100 * x) + 0.5, 0.23),
        (lambda x: math.atan(100 * x), 0.24),
        (lambda x: math.exp(30 * x) - 1, 0.53),
    ],
)
def test_function_analyser_nonlinear_known_answers(fun: Callable[[float], float], expected_score: float):
    """The score matches its known value for a bend, a jump, a staircase, a smooth step and an exponential."""
    # --- act / assert -----------------
    assert _compute_score(fun) == pytest.approx(expected_score, abs=0.04)


@pytest.mark.parametrize("dx", [1e-14, 1e-9, 1e-4])
def test_function_analyser_nonlinear_steepest_exponential(dx: float):
    """The score is 1 for the steepest exponential, which grows from 1 to the largest float."""

    # --- arrange ----------------------
    def steepest_exp(x: float) -> float:
        """Return the exponential that grows from 1 at x = -1 to the largest float at x = 1."""
        # 2.0**1024 raises an OverflowError, and only x = 1 reaches it
        if x < 1.0:
            return 2.0 ** (512 * (x + 1))
        else:
            return sys.float_info.max

    # --- act / assert -----------------
    assert _compute_score(steepest_exp, dx=dx) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("dx", [1e-12, 1e-9, 1e-6])
@pytest.mark.parametrize("noise_size", [0.001, 0.01, 0.1])
def test_function_analyser_nonlinear_low_for_line_with_noise(noise_size: float, dx: float):
    """The score of a line with noise stays low, whatever the size of the noise is."""
    # --- act / assert -----------------
    assert _compute_score(lambda x: x * (1 + noise_size * noise_from_float(x)), dx=dx) < 0.15


# ==================================================================================================
#  Invariances
# ==================================================================================================
# the factors are powers of 2, because multiplying by them adds no rounding errors to f(x)
@pytest.mark.parametrize("scale", [-1.0, 2.0**-900, 2.0**900])
def test_function_analyser_nonlinear_unchanged_by_scaling(scale: float):
    """The score is the same if f is negated, or multiplied by a power of 2."""
    # --- act --------------------------
    score = _compute_score(lambda x: math.exp(20 * x) - 0.5)
    score_of_scaled_f = _compute_score(lambda x: scale * (math.exp(20 * x) - 0.5))

    # --- assert -----------------------
    assert score_of_scaled_f == pytest.approx(score, rel=1e-12)


def test_function_analyser_nonlinear_unchanged_by_shifting():
    """The score is the same if a constant is added to f, except for rounding errors."""
    # --- act --------------------------
    score = _compute_score(lambda x: math.atan(100 * x))
    score_of_shifted_f = _compute_score(lambda x: math.atan(100 * x) + 10)

    # --- assert -----------------------
    assert score_of_shifted_f == pytest.approx(score, abs=1e-6)
