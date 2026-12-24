import math
from functools import cached_property

import numpy as np

from snuffled._core.analysis._function_sampler import FunctionSampler
from snuffled._core.analysis._property_extractor import PropertyExtractor
from snuffled._core.models import RootProperty, SnuffledRootProperties
from snuffled._core.utils.rng_seed import RngSeed

from .samples_around_root import SamplesAroundRoot
from .single_root_analyser import SingleRootAnalyser

# A sampling pass takes 1 set of samples around 1 root. The analysis makes 1 pass per _N_FUN_SAMPLES_PER_ADDED_PASS
# samples of the sample grid, and divides those passes over the roots, rounded up to a whole number per root.
#
# The passes then take a roughly constant share of all function evaluations, unless there are more roots than passes to
# divide: each root still gets 1 pass.
_N_FUN_SAMPLES_PER_ADDED_PASS = 500


class RootsAnalyser(PropertyExtractor[SnuffledRootProperties]):
    """`RootsAnalyser` averages each root property over the roots of the function sampler.

    The function is sampled around each root in 1 or more passes, which differ only in the random places of the samples.
    A function with few roots gets more passes per root, because averaging over many roots already reduces the effect of
    the random places.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(self, function_sampler: FunctionSampler, rng_seed: RngSeed) -> None:
        """Set up the analysis; `rng_seed` determines where the function is sampled around each root."""
        super().__init__(function_sampler)
        self._rng_seed = rng_seed.get_derived_seed("roots_analyser")

    # --------------------------------------------------------------------------
    #  Main Implementation
    # --------------------------------------------------------------------------
    def _new_named_array(self) -> SnuffledRootProperties:
        return SnuffledRootProperties()

    def extract_property(self, prop: str) -> float:
        """Return the average of 1 root property over all analyzed roots, or 0.0 if there are none."""
        if prop not in RootProperty:
            raise ValueError(f"Property {prop} not supported")

        if len(self._props_per_root_and_pass) == 0:
            # Without roots every root property is 0.0; Diagnostic.NO_ZEROS_DETECTED flags this case.
            return 0.0
        else:
            return float(np.mean([root_props[prop] for root_props in self._props_per_root_and_pass]))

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    @cached_property
    def _props_per_root_and_pass(self) -> list[SnuffledRootProperties]:
        """Return the properties of each root in each sampling pass; every root has the same number of passes."""
        roots = self.function_sampler.roots
        if len(roots) == 0:
            return []

        n_passes_per_root = math.ceil(
            self.function_sampler.n_fun_samples / (_N_FUN_SAMPLES_PER_ADDED_PASS * len(roots))
        )
        return [
            SingleRootAnalyser(
                SamplesAroundRoot.from_root(root, self.function_sampler, self._rng_seed, i_pass=i_pass)
            ).extract_all()
            for root in roots
            for i_pass in range(n_passes_per_root)
        ]
