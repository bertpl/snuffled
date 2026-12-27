from functools import cached_property

import numpy as np

from snuffled._core.analysis.extraction import PropertyExtractor
from snuffled._core.analysis.sampling import RandomSubIntervalSampler, RootSurroundingsSampler
from snuffled._core.models import AnalysisScales, RootProperty, SnuffledRootProperties
from snuffled._core.utils.rng_seed import RngSeed

from .single_root_analyser import SingleRootAnalyser


class RootsAnalyser(PropertyExtractor[SnuffledRootProperties]):
    """`RootsAnalyser` turns the values that `SingleRootAnalyser` computes for each root into the root scores.

    Each score is the average of these values over the roots. The score for DISCONTINUOUS is then multiplied by 1 minus
    the score for IRREGULAR.

    Without that factor, a function whose |f| goes up and down by large factors at every
    distance from its roots would score high on both, because |f| at the distance `dx` is then about as large as at the
    distance `AnalysisScales.boundary`, as for a step.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(
        self,
        random_sub_interval_sampler: RandomSubIntervalSampler,
        rng_seed: RngSeed,
        analysis_scales: AnalysisScales,
    ) -> None:
        """Set up the analysis of the function that `random_sub_interval_sampler` samples.

        Args:
            random_sub_interval_sampler: Samples the rest of the interval, with which each root is compared.
            rng_seed: Determines the random places of the samples around each root.
            analysis_scales: Sets the size of the neighborhood of each root. It must hold the `dx` and the interval
                width of the function sampler.
        """
        function_sampler = random_sub_interval_sampler.function_sampler
        super().__init__(function_sampler)
        self._root_surroundings_sampler = RootSurroundingsSampler(
            function_sampler, rng_seed, far_distance=analysis_scales.boundary
        )
        self._random_sub_interval_sampler = random_sub_interval_sampler
        self._analysis_scales = analysis_scales

    # --------------------------------------------------------------------------
    #  Main Implementation
    # --------------------------------------------------------------------------
    def _new_named_array(self) -> SnuffledRootProperties:
        return SnuffledRootProperties()

    def extract_property(self, prop: str) -> float:
        """Return the score for 1 root property, or 0.0 if there are no roots."""
        if prop not in RootProperty:
            raise ValueError(f"Property {prop} not supported")

        if prop == RootProperty.DISCONTINUOUS:
            return self._average_over_roots(prop) * (1.0 - self._average_over_roots(RootProperty.IRREGULAR))
        else:
            return self._average_over_roots(prop)

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    def _average_over_roots(self, prop: str) -> float:
        """Return the average of 1 root property over all analyzed roots, or 0.0 if there are none."""
        if len(self._props_per_root) == 0:
            # Diagnostic.NO_ZEROS_DETECTED flags this case
            return 0.0
        else:
            return float(np.mean([root_props[prop] for root_props in self._props_per_root]))

    @cached_property
    def _props_per_root(self) -> list[SnuffledRootProperties]:
        """Return the values that `SingleRootAnalyser` computes for each root."""
        return [
            SingleRootAnalyser(
                samples, self._random_sub_interval_sampler.random_sub_intervals, self._analysis_scales
            ).extract_all()
            for samples in self._root_surroundings_sampler.samples_per_root
        ]
