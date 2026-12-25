from functools import cached_property

import numpy as np

from snuffled._core.analysis.extraction import PropertyExtractor
from snuffled._core.analysis.sampling import RootSurroundingsSampler
from snuffled._core.models import AnalysisScales, RootProperty, SnuffledRootProperties

from .single_root_analyser import SingleRootAnalyser


class RootsAnalyser(PropertyExtractor[SnuffledRootProperties]):
    """`RootsAnalyser` averages each root property over the roots, and over the passes of `RootSurroundingsSampler`."""

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(self, root_surroundings_sampler: RootSurroundingsSampler) -> None:
        """Set up the analysis of the function that `root_surroundings_sampler` samples."""
        super().__init__(root_surroundings_sampler.function_sampler)
        self._root_surroundings_sampler = root_surroundings_sampler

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
        analysis_scales = AnalysisScales(
            dx=self.function_sampler.dx,
            whole_interval_width=self.function_sampler.x_max - self.function_sampler.x_min,
        )
        return [
            SingleRootAnalyser(samples, analysis_scales).extract_all()
            for samples_per_pass in self._root_surroundings_sampler.samples_per_root_and_pass
            for samples in samples_per_pass
        ]
