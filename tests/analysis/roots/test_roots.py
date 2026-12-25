import numpy as np
import pytest

from snuffled._core.analysis import FunctionSampler
from snuffled._core.models import RootProperty
from snuffled._core.utils.rng_seed import RngSeed
from tests.analysis.helpers import new_roots_analyser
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
    analyser = new_roots_analyser(sampler, seed=43)

    # --- act --------------------------
    _ = analyser.extract_all()

    # --- assert -----------------------
    # if it doesn't fail, that's good enough for this test


def test_roots_analyser_score_varies_less_with_more_passes():
    """With 16 passes, the IRREGULAR score varies less over the seeds than with 1 pass, around the same mean."""
    # --- arrange / act ----------------
    scores = {}
    for n_fun_samples in [500, 8000]:  # with 1 root, these give 1 pass and 16 passes
        analysers = [
            new_roots_analyser(
                FunctionSampler(
                    n_roots=100,
                    # a line multiplied by noise is irregular at every scale
                    fun=lambda x: (x - 0.1) * (1 + 0.5 * noise_from_float(x)),
                    x_min=-1.0,
                    x_max=1.0,
                    dx=1e-10,
                    rng_seed=RngSeed(seed),
                    n_fun_samples=n_fun_samples,
                ),
                seed=seed,
            )
            for seed in range(20)
        ]
        scores[n_fun_samples] = [analyser.extract_property(RootProperty.IRREGULAR) for analyser in analysers]

    # --- assert -----------------------
    # with 16 passes, the standard deviation over the seeds falls to about a quarter, because it falls with the square
    # root of the number of passes; the limit is half, because a standard deviation over so few seeds is itself noisy
    assert np.std(scores[8000]) <= 0.5 * np.std(scores[500])
    assert np.mean(scores[8000]) == pytest.approx(np.mean(scores[500]), abs=0.03)
