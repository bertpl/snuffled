import gc
import math
import random
import weakref
from collections.abc import Callable

import numpy as np
import pytest

from snuffled import Diagnostic, FunctionProperty, Snuffler
from snuffled._core.analysis.function import FunctionAnalyser
from tests.helpers import noise_from_float, only_with_numba_jit


# ==================================================================================================
#  Rootless functions complete extract_all() with all-finite scores
# ==================================================================================================
@pytest.mark.parametrize(
    "fun",
    [
        lambda x: 1.0 + x * x,  # parabola, no root
        lambda x: x + 5.0,  # monotone, no root in [-1, 1]
        lambda x: 1.0,  # flat constant (needs the discontinuity flat-guard)
        lambda x: 0.0,  # all zeros (also needs the high-dynamic-range zero-quantile guard)
    ],
)
def test_snuffler_extract_all_rootless(fun: Callable[[float], float]):
    # --- arrange ----------------------
    snuffler = Snuffler(fun=fun, x_min=-1.0, x_max=1.0, dx=1e-10, seed=42, n_fun_samples=1000, n_roots=100)

    # --- act --------------------------
    props = snuffler.extract_all()

    # --- assert -----------------------
    assert np.all(np.isfinite(props.as_array()))


# ==================================================================================================
#  Global random generators are left untouched
# ==================================================================================================
def test_snuffler_extract_all_keeps_global_random_states():
    """extract_all() leaves the states of Python's `random` module and NumPy's global generator unchanged."""
    # --- arrange ----------------------
    snuffler = Snuffler(
        fun=lambda x: math.sin(
            200 * x
        ),  # the function has more sign changes than n_roots, so a subset of roots is drawn
        x_min=-1.0,
        x_max=1.0,
        dx=1e-10,
        seed=42,
        n_fun_samples=1000,
        n_roots=10,
    )
    random_state_before = random.getstate()
    numpy_state_before = np.random.get_state()  # noqa: NPY002 -- the test checks the legacy global generator itself

    # --- act --------------------------
    _ = snuffler.extract_all()

    # --- assert -----------------------
    numpy_state_after = np.random.get_state()  # noqa: NPY002 -- the test checks the legacy global generator itself
    assert random.getstate() == random_state_before
    assert np.array_equal(numpy_state_after[1], numpy_state_before[1])
    assert numpy_state_after[2:] == numpy_state_before[2:]


# ==================================================================================================
#  Memory release
# ==================================================================================================
def test_snuffler_is_freed_once_deleted_after_extract_all():
    """A Snuffler and its function sampler are freed once the last reference to the Snuffler is deleted."""
    # --- arrange ----------------------
    snuffler = Snuffler(
        fun=lambda x: x - 0.3,
        x_min=-1.0,
        x_max=1.0,
        dx=1e-9,
        seed=42,
        n_fun_samples=100,
        n_roots=10,
    )
    _ = snuffler.extract_all()  # extract_all() fills every cached value of the function sampler
    snuffler_ref = weakref.ref(snuffler)
    function_sampler_ref = weakref.ref(snuffler.function_sampler)

    # --- act --------------------------
    del snuffler
    gc.collect()

    # --- assert -----------------------
    assert snuffler_ref() is None
    assert function_sampler_ref() is None


# ==================================================================================================
#  Seeds and extraction
# ==================================================================================================
def test_snuffler_accepts_numpy_integer_seed():
    """A NumPy integer seed gives the same results as the Python int with the same value."""
    # --- act --------------------------
    props_int, props_numpy = [
        Snuffler(
            fun=lambda x: x - 0.3,
            x_min=-1.0,
            x_max=1.0,
            dx=1e-9,
            seed=seed,
            n_fun_samples=100,
            n_roots=10,
        ).extract_all()
        for seed in [3, np.int64(3)]
    ]

    # --- assert -----------------------
    assert np.array_equal(props_int.as_array(), props_numpy.as_array())


@only_with_numba_jit
def test_snuffler_extract_all():
    # --- arrange ----------------------
    snuffler = Snuffler(
        fun=lambda x: x,
        x_min=-1.0,
        x_max=1.0,
        dx=1e-10,
        seed=42,
    )

    # --- act --------------------------
    _ = snuffler.extract_all()

    # --- assert -----------------------
    # if it doesn't fail at production-default sample counts, that's good enough for this test


# ==================================================================================================
#  Order of the analyses
# ==================================================================================================
def _f_small_jump_at_root(x: float) -> float:
    """Return a line that jumps through 0 at x = 0.1. The jump of 2e-3 is 1/1001 of the total rise over [-1, 1]."""
    if x >= 0.1:
        return (x - 0.1) + 1e-3
    else:
        return (x - 0.1) - 1e-3


def _f_nan_beside_jump(x: float) -> float:
    """Return a line with a jump away from its root, and NaN within 1e-7 to the right of the jump."""
    if 0.6180339 <= x < 0.6180340:
        return math.nan
    elif x >= 0.6180340:
        return x + 0.9
    else:
        return x - 0.1


def _f_nan_at_root(x: float) -> float:
    """Return x, except within 1e-7 of its root, where the function returns NaN."""
    if abs(x) < 1e-7:
        return math.nan
    else:
        return x


def _new_snuffler(fun: Callable[[float], float], n_fun_samples: int, seed: int = 42) -> Snuffler:
    """Return a `Snuffler` of `fun` on [-1, 1] that analyzes only a few roots."""
    return Snuffler(fun=fun, x_min=-1.0, x_max=1.0, dx=1e-9, seed=seed, n_fun_samples=n_fun_samples, n_roots=10)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_snuffler_extract_all_finds_roots_before_discontinuity_score(seed: int):
    """Root finding runs first, because only its samples reveal a small jump that the discontinuity score counts."""
    # --- arrange ----------------------
    snuffler = _new_snuffler(_f_small_jump_at_root, n_fun_samples=100, seed=seed)

    # --- act --------------------------
    props = snuffler.extract_all()

    # --- assert -----------------------
    assert props[FunctionProperty.DISCONTINUOUS] == pytest.approx(1 / 1001, rel=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_snuffler_extract_all_keeps_root_samples_out_of_discontinuity_score(seed: int):
    """The function analysis runs first, because the samples around the roots would change the score of noise."""
    # --- arrange ----------------------
    function_sampler = _new_snuffler(noise_from_float, n_fun_samples=100, seed=seed).function_sampler
    function_sampler.sample_grid_and_find_roots()

    # --- act --------------------------
    props = _new_snuffler(noise_from_float, n_fun_samples=100, seed=seed).extract_all()

    # --- assert -----------------------
    # this function sampler holds no samples of a root analysis
    expected_score = FunctionAnalyser(function_sampler).extract_property(FunctionProperty.DISCONTINUOUS)
    assert props[FunctionProperty.DISCONTINUOUS] == expected_score


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_snuffler_extract_all_runs_diagnostics_last(seed: int):
    """extract_all() flags a NaN that only the discontinuity score samples, so the diagnostics run after that score.

    extract_diagnostics() doesn't flag the NaN, which shows that the sample grid and root finding miss it.
    """
    # --- arrange ----------------------
    n_fun_samples = 1000

    # --- act --------------------------
    props = _new_snuffler(_f_nan_beside_jump, n_fun_samples, seed).extract_all()
    diagnostics = _new_snuffler(_f_nan_beside_jump, n_fun_samples, seed).extract_diagnostics()

    # --- assert -----------------------
    assert props[Diagnostic.NAN_VALUES_DETECTED] == 1.0
    assert diagnostics[Diagnostic.NAN_VALUES_DETECTED] == 0.0


# ==================================================================================================
#  Repeated and combined calls
# ==================================================================================================
@pytest.mark.parametrize(
    "fun",
    [
        _f_small_jump_at_root,
        _f_nan_beside_jump,
        _f_nan_at_root,
        lambda x: math.sin(200 * x),  # there are more roots than n_roots, so the analysis draws a subset of them
    ],
)
def test_snuffler_extract_all_does_not_depend_on_earlier_calls(fun: Callable[[float], float]):
    """extract_all() returns the same values when called first, a second time, and after extract_diagnostics()."""
    # --- arrange ----------------------
    snuffler = _new_snuffler(fun, n_fun_samples=100)
    diagnostics_first_snuffler = _new_snuffler(fun, n_fun_samples=100)

    # --- act --------------------------
    props_first = snuffler.extract_all()
    props_second = snuffler.extract_all()
    _ = diagnostics_first_snuffler.extract_diagnostics()
    props_after_diagnostics = diagnostics_first_snuffler.extract_all()

    # --- assert -----------------------
    assert props_second == props_first
    assert props_after_diagnostics == props_first


@pytest.mark.parametrize(
    "fun",
    [
        _f_small_jump_at_root,
        _f_nan_at_root,
        lambda x: math.sin(200 * x),  # there are more roots than n_roots, so the analysis draws a subset of them
        lambda x: 1.0 + x * x,
    ],
)
def test_snuffler_extract_diagnostics_equals_diagnostics_of_extract_all(fun: Callable[[float], float]):
    """extract_diagnostics() returns the diagnostics of extract_all(), also when it is called after extract_all().

    `_f_nan_beside_jump` is left out, because only the discontinuity score of extract_all() samples its NaN.
    """
    # --- arrange ----------------------
    snuffler = _new_snuffler(fun, n_fun_samples=100)

    # --- act --------------------------
    diagnostics = _new_snuffler(fun, n_fun_samples=100).extract_diagnostics()
    diagnostics_of_extract_all = snuffler.extract_all().diagnostics
    diagnostics_after_extract_all = snuffler.extract_diagnostics()

    # --- assert -----------------------
    assert diagnostics == diagnostics_of_extract_all
    assert diagnostics_after_extract_all == diagnostics_of_extract_all
