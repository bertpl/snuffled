from snuffled._core.analysis.function import FunctionAnalyser
from snuffled._core.analysis.roots import RootsAnalyser
from snuffled._core.analysis.sampling import FunctionSampler, RootSurroundingsSampler
from snuffled._core.utils.rng_seed import RngSeed


def new_function_analyser(function_sampler: FunctionSampler, seed: int = 42) -> FunctionAnalyser:
    """Return a function analyser that samples around the roots at places that follow from `seed`."""
    return FunctionAnalyser(function_sampler, RootSurroundingsSampler(function_sampler, RngSeed(seed)))


def new_roots_analyser(function_sampler: FunctionSampler, seed: int = 42) -> RootsAnalyser:
    """Return a roots analyser that samples around the roots at places that follow from `seed`."""
    return RootsAnalyser(function_sampler, RootSurroundingsSampler(function_sampler, RngSeed(seed)))
