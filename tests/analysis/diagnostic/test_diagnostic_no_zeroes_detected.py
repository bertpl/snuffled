import math
from collections.abc import Callable
from functools import partial

import pytest

from snuffled._core.analysis import FunctionSampler
from snuffled._core.analysis.diagnostic import DiagnosticAnalyser
from snuffled._core.models import Diagnostic
from snuffled._core.utils.rng_seed import RngSeed


# ==================================================================================================
#  Test functions
# ==================================================================================================
def f_linear(x: float) -> float:
    return x - 1 / math.pi


def f_quadratic(x: float, c0: float) -> float:
    # no zeroes for c0>0 or c0<-1
    return c0 + (x * x)


# ==================================================================================================
#  Tests
# ==================================================================================================
@pytest.mark.parametrize(
    "fun, expected_result",
    [
        (f_linear, 0.0),
        (partial(f_quadratic, c0=1), 1.0),
        (partial(f_quadratic, c0=0.01), 1.0),
        (partial(f_quadratic, c0=0), 1.0),
        (partial(f_quadratic, c0=-0.01), 0.0),
        (partial(f_quadratic, c0=-0.1), 0.0),
        (partial(f_quadratic, c0=-0.5), 0.0),
        (partial(f_quadratic, c0=-0.9), 0.0),
        (partial(f_quadratic, c0=-0.99), 0.0),
        (partial(f_quadratic, c0=-1.001), 1.0),
        (partial(f_quadratic, c0=-2), 1.0),
    ],
)
def test_diagnostic_analyser_no_zeros_detected(fun: Callable[[float], float], expected_result: float):
    # --- arrange ----------------------
    sampler = FunctionSampler(
        n_roots=100,
        fun=fun,
        x_min=-1.0,
        x_max=1.0,
        dx=1e-9,
        rng_seed=RngSeed(42),
        n_fun_samples=1000,
        rel_tol_scale=10.0,
    )
    analyser = DiagnosticAnalyser(sampler)

    # --- act --------------------------
    result = analyser.extract_property(Diagnostic.NO_ZEROS_DETECTED)

    # --- assert -----------------------
    assert result == expected_result
