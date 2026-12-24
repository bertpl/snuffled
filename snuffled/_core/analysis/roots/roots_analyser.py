from functools import cached_property

import numpy as np

from snuffled._core.analysis._function_sampler import FunctionSampler
from snuffled._core.analysis._property_extractor import PropertyExtractor
from snuffled._core.models import RootProperty, SnuffledRootProperties
from snuffled._core.utils.rng_seed import RngSeed

from .samples_around_root import SamplesAroundRoot
from .single_root_analyser import SingleRootAnalyser


class RootsAnalyser(PropertyExtractor[SnuffledRootProperties]):
    """`RootsAnalyser` averages each root property over the roots that the function sampler found."""

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(self, function_sampler: FunctionSampler, rng_seed: RngSeed) -> None:
        super().__init__(function_sampler)
        self._rng_seed = rng_seed.get_derived_seed("roots_analyser")

    # --------------------------------------------------------------------------
    #  Main Implementation
    # --------------------------------------------------------------------------
    def _new_named_array(self) -> SnuffledRootProperties:
        return SnuffledRootProperties()

    def extract_property(self, prop: str) -> float:
        if prop not in RootProperty:
            raise ValueError(f"Property {prop} not supported")

        if len(self._props_per_root) == 0:
            # Without roots every root property is 0.0; Diagnostic.NO_ZEROS_DETECTED flags this case.
            return 0.0
        else:
            return float(np.mean([root_props[prop] for root_props in self._props_per_root]))

    # --------------------------------------------------------------------------
    #  Internal methods
    # --------------------------------------------------------------------------
    @cached_property
    def _props_per_root(self) -> list[SnuffledRootProperties]:
        """Return the properties of each root."""
        return [
            SingleRootAnalyser(
                SamplesAroundRoot.from_root(
                    root,
                    self.function_sampler,
                    # a root's seed depends on the root's own x, so the seed does not change when other roots
                    # are added to or dropped from the analysis
                    self._rng_seed.get_derived_seed("root", root.x),
                )
            ).extract_all()
            for root in self.function_sampler.roots
        ]
