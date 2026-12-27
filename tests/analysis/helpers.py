from collections.abc import Callable

from snuffled._core.analysis.function import FunctionAnalyser
from snuffled._core.analysis.roots import RootsAnalyser
from snuffled._core.analysis.sampling import FunctionSampler, RandomSubIntervalSampler, RootSurroundingsSampler
from snuffled._core.models import AnalysisScales, FunctionProperty
from snuffled._core.utils.rng_seed import RngSeed


def new_function_analyser(function_sampler: FunctionSampler, *, seed: int = 42) -> FunctionAnalyser:
    """Return a `FunctionAnalyser` whose random sub-intervals follow from `seed`."""
    min_width = _new_analysis_scales(function_sampler).boundary
    return FunctionAnalyser(RandomSubIntervalSampler(function_sampler, RngSeed(seed), min_width=min_width))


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
    analysis_scales = _new_analysis_scales(function_sampler)
    boundary = analysis_scales.boundary
    return RootsAnalyser(
        RootSurroundingsSampler(function_sampler, RngSeed(seed), far_distance=boundary),
        RandomSubIntervalSampler(function_sampler, RngSeed(seed), min_width=boundary),
        analysis_scales,
    )


def _new_analysis_scales(function_sampler: FunctionSampler) -> AnalysisScales:
    """Return the `AnalysisScales` of the interval and the `dx` of `function_sampler`."""
    return AnalysisScales(dx=function_sampler.dx, whole_interval_width=function_sampler.x_max - function_sampler.x_min)
