import math

import numpy as np
import pytest

from snuffled._core.analysis import FunctionSampler
from snuffled._core.analysis.roots import RootsAnalyser
from snuffled._core.models import RootProperty
from snuffled._core.utils.rng_seed import RngSeed
from tests.helpers import noise_from_float


def test_roots_analyser_extract_all():
    # --- arrange ----------------------
    sampler = FunctionSampler(
        n_roots=100,
        fun=lambda x: x,
        x_min=-1.0,
        x_max=1.0,
        dx=1e-10,
        rng_seed=RngSeed(42),
        n_fun_samples=1000,
        rel_tol_scale=10.0,
    )
    analyser = RootsAnalyser(sampler, rng_seed=RngSeed(43))

    # --- act --------------------------
    _ = analyser.extract_all()

    # --- assert -----------------------
    # if it doesn't fail, that's good enough for this test


@pytest.mark.parametrize(
    "n_fun_samples, n_function_roots, expected_n_passes_per_root",
    [
        (100, 1, 1),  # every root gets at least 1 pass
        (1000, 1, 2),
        (10_000, 1, 20),
        (10_000, 3, 7),  # 20 passes in total, rounded up to the same number for each root
        (1000, 3, 1),
    ],
)
def test_roots_analyser_n_passes(n_fun_samples: int, n_function_roots: int, expected_n_passes_per_root: int):
    """The number of sampling passes follows from the number of function samples and of roots."""
    # --- arrange ----------------------
    sampler = FunctionSampler(
        n_roots=100,
        fun=lambda x: math.sin(n_function_roots * math.pi * (x - 0.01) / 2),
        x_min=-0.9,
        x_max=0.9,
        dx=1e-10,
        rng_seed=RngSeed(42),
        n_fun_samples=n_fun_samples,
    )

    # --- act --------------------------
    analyser = RootsAnalyser(sampler, rng_seed=RngSeed(43))

    # --- assert -----------------------
    assert len(analyser._props_per_pass) == expected_n_passes_per_root * len(sampler.roots)


def test_roots_analyser_passes_lower_seed_noise():
    """With 16 passes, the IRREGULAR score varies less over the seeds than with 1 pass, around the same mean."""

    # --- arrange ----------------------
    def fun(x: float) -> float:
        """Return a line multiplied by noise, which is irregular at every scale."""
        return (x - 0.1) * (1 + 0.5 * noise_from_float(x))

    # --- act --------------------------
    scores = {}
    for n_fun_samples in [500, 8000]:
        analysers = [
            RootsAnalyser(
                FunctionSampler(
                    n_roots=100,
                    fun=fun,
                    x_min=-1.0,
                    x_max=1.0,
                    dx=1e-10,
                    rng_seed=RngSeed(seed),
                    n_fun_samples=n_fun_samples,
                ),
                rng_seed=RngSeed(seed),
            )
            for seed in range(20)
        ]
        scores[n_fun_samples] = [analyser.extract_property(RootProperty.IRREGULAR) for analyser in analysers]

    # --- assert -----------------------
    # the noise falls with the square root of the number of passes, so to about a quarter
    assert np.std(scores[8000]) <= 0.5 * np.std(scores[500])
    assert np.mean(scores[8000]) == pytest.approx(np.mean(scores[500]), abs=0.03)
