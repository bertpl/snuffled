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

    The function is sampled around each root in 1 or more passes, which differ only in the random places of the samples.
    A function with few roots gets more passes per root, because averaging over many roots already reduces the effect of
    the random places.

    The samples continue a little beyond the far distance that the caller chooses, or end earlier if another root or the
    interval edge is near.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(self, function_sampler: FunctionSampler, rng_seed: RngSeed, *, far_distance: float) -> None:
        """Set up the sampling around each root of `function_sampler`.

        Args:
            function_sampler: Evaluates the function, and finds its roots.
            rng_seed: Determines the random places of the samples.
            far_distance: The distance from each root at which each side gets 1 sample, unless the side ends earlier.
                The far distance must be larger than `dx`. Halving k is the range of distances from 2**k * dx to
                2**(k+1) * dx. The samples at random places continue 1 halving beyond the halving that holds the far
                distance.
        """
        self.function_sampler = function_sampler
        self._far_distance = far_distance
        self._rng_seed = rng_seed.get_derived_seed("root_surroundings_sampler")

    # --------------------------------------------------------------------------
    #  Main API
    # --------------------------------------------------------------------------
    @cached_property
    def samples_per_root(self) -> list[SamplesAroundRoot]:
        """Return the samples around each root of the function sampler, in the order of `FunctionSampler.roots`.

        The function is sampled on first use. Every root has the same number of passes.
        """
        roots = self.function_sampler.roots
        if len(roots) == 0:
            return []

        n_passes_per_root = math.ceil(
            self.function_sampler.n_fun_samples / (_N_FUN_SAMPLES_PER_ADDED_PASS * len(roots))
        )
        return [
            SamplesAroundRoot.from_root(
                root, self.function_sampler, self._rng_seed, n_passes=n_passes_per_root, far_distance=self._far_distance
            )
            for root in roots
        ]
