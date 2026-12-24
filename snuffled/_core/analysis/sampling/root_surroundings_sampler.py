import math
from functools import cached_property

from snuffled._core.utils.rng_seed import RngSeed

from .function_sampler import FunctionSampler
from .samples_around_root import SamplesAroundRoot

# A sampling pass takes 1 set of samples around 1 root. The sampler makes 1 pass per _N_FUN_SAMPLES_PER_ADDED_PASS
# samples of the sample grid, and divides those passes over the roots, rounded up to a whole number per root.
#
# The passes then take a roughly constant share of all function evaluations, unless there are more roots than passes to
# divide: each root still gets 1 pass.
_N_FUN_SAMPLES_PER_ADDED_PASS = 500


class RootSurroundingsSampler:
    """`RootSurroundingsSampler` samples the function around each root of a function sampler, and keeps the samples.

    All analyses that need samples around the roots share 1 object of this class, so that the function is sampled there
    only once.

    The function is sampled around each root in 1 or more passes, which differ only in the random places of the samples.
    A function with few roots gets more passes per root, because averaging over many roots already reduces the effect of
    the random places.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(self, function_sampler: FunctionSampler, rng_seed: RngSeed) -> None:
        """Set up the sampling; `rng_seed` determines where the function is sampled around each root."""
        self._function_sampler = function_sampler
        # another label would move every sample, and so change every score that uses the samples
        self._rng_seed = rng_seed.get_derived_seed("roots_analyser")

    # --------------------------------------------------------------------------
    #  Main API
    # --------------------------------------------------------------------------
    @cached_property
    def samples_per_root_and_pass(self) -> list[list[SamplesAroundRoot]]:
        """Return a list per root of the function sampler, with the samples of each pass around that root.

        The function is sampled on first use. Every root has the same number of passes.
        """
        roots = self._function_sampler.roots
        if len(roots) == 0:
            return []

        n_passes_per_root = math.ceil(
            self._function_sampler.n_fun_samples / (_N_FUN_SAMPLES_PER_ADDED_PASS * len(roots))
        )
        return [
            [
                SamplesAroundRoot.from_root(root, self._function_sampler, self._rng_seed, i_pass=i_pass)
                for i_pass in range(n_passes_per_root)
            ]
            for root in roots
        ]
