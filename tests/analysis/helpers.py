from collections.abc import Callable

from snuffled._core.analysis.function import FunctionAnalyser
from snuffled._core.analysis.roots import RootsAnalyser
from snuffled._core.analysis.sampling import FunctionSampler, RandomSubIntervalSampler, RootSurroundingsSampler
from snuffled._core.models import AnalysisScales, FunctionProperty
from snuffled._core.utils.rng_seed import RngSeed


def new_function_analyser(function_sampler: FunctionSampler, *, seed: int = 42) -> FunctionAnalyser:
    """Return a `FunctionAnalyser` whose random sub-intervals, and samples around the roots, follow from `seed`."""
    rng_seed = RngSeed(seed)
    return FunctionAnalyser(
        RootSurroundingsSampler(function_sampler, rng_seed),
        RandomSubIntervalSampler(function_sampler, rng_seed, min_width=_new_analysis_scales(function_sampler).boundary),
    )


def compute_function_score(
    fun: Callable[[float], float], *, prop: FunctionProperty, dx: float = 1e-9, n_fun_samples: int = 10_000
) -> float:
    """Return the score of `fun` on [-1, 1] for the property `prop`."""
    function_sampler = FunctionSampler(
        fun, x_min=-1.0, x_max=1.0, dx=dx, rng_seed=RngSeed(42), n_fun_samples=n_fun_samples, n_roots=100
    )
    return new_function_analyser(function_sampler).extract_property(prop)


def new_roots_analyser(function_sampler: FunctionSampler, *, seed: int = 42) -> RootsAnalyser:
    """Return a `RootsAnalyser` that samples around the roots at places that follow from `seed`."""
    return RootsAnalyser(
        RootSurroundingsSampler(function_sampler, RngSeed(seed)), _new_analysis_scales(function_sampler)
    )


def _new_analysis_scales(function_sampler: FunctionSampler) -> AnalysisScales:
    """Return the `AnalysisScales` of the interval and the `dx` of `function_sampler`."""
    return AnalysisScales(dx=function_sampler.dx, whole_interval_width=function_sampler.x_max - function_sampler.x_min)
