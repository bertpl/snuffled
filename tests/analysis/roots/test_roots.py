from snuffled._core.analysis import FunctionSampler
from snuffled._core.analysis.roots import RootsAnalyser
from snuffled._core.utils.rng_seed import RngSeed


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
    analyser = RootsAnalyser(sampler, n_root_samples=10, rng_seed=RngSeed(43))

    # --- act --------------------------
    _ = analyser.extract_all()

    # --- assert -----------------------
    # if it doesn't fail, that's good enough for this test
