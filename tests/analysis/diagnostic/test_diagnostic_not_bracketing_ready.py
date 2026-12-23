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
def f_linear(x: float, negated_fx_left: float, fx_right: float) -> float:
    """Return the line through (-1, -negated_fx_left) and (1, fx_right), evaluated at x."""
    return ((x - 1) / 2) * negated_fx_left + ((x + 1) / 2) * fx_right


# ==================================================================================================
#  Tests
# ==================================================================================================
@pytest.mark.parametrize(
    "fun, expected_result",
    [
        (partial(f_linear, negated_fx_left=-1, fx_right=1), 1.0),
        (partial(f_linear, negated_fx_left=-1e-9, fx_right=1), 1.0),
        (partial(f_linear, negated_fx_left=-1, fx_right=1e-9), 1.0),
        (partial(f_linear, negated_fx_left=1e-250, fx_right=-1e-250), 1.0),
        (partial(f_linear, negated_fx_left=0, fx_right=1), 0.5),
        (partial(f_linear, negated_fx_left=-1, fx_right=0), 0.5),
        (partial(f_linear, negated_fx_left=-1e-250, fx_right=0), 0.5),
        (partial(f_linear, negated_fx_left=1, fx_right=2), 0.0),
        (partial(f_linear, negated_fx_left=-1, fx_right=-2), 0.0),
        (partial(f_linear, negated_fx_left=1e-250, fx_right=1e-250), 0.0),
    ],
)
def test_function_analyser_not_bracketing_ready(fun: Callable[[float], float], expected_result: float):
    """INTERVAL_NOT_BRACKETING_READY is 1.0 for same-sign ends, 0.5 for a zero end, and 0.0 for opposite-sign ends."""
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
    result = analyser.extract_property(Diagnostic.INTERVAL_NOT_BRACKETING_READY)

    # --- assert -----------------------
    assert result == expected_result
