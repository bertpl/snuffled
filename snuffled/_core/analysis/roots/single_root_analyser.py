from functools import cached_property

import numpy as np

from snuffled._core.models import RootProperty, SnuffledRootProperties

from .samples_around_root import SamplesAroundRoot

# Near a root, |f| grows as distance**p. An exponent p up to _MAX_STEP_EXPONENT counts fully as a step or pole, and one
# from _MIN_STEEP_EXPONENT up does not count as one at all. In between, a very steep root and a step can hardly be told
# apart, so the exponent counts partly as each.
_MAX_STEP_EXPONENT = 0.005
_MIN_STEEP_EXPONENT = 0.03

# At this difference in log2(|f|) between the 2 sides of a root, the asymmetry counts for half of its maximum.
_LOG2_DIFFERENCE_AT_HALF_STRENGTH = 8.0


class SingleRootAnalyser:
    """`SingleRootAnalyser` computes each `RootProperty` of 1 root from the samples around it.

    The strength of a property, from 0 to 1, says how strongly f shows that property within 1 halving, which is a range
    of distances to the root whose far end is twice its near end. A score is the average strength over all halvings, so
    it grows with the number of solver iterations that the property affects.

    Every strength except that of the asymmetry is computed separately for each side of the root.

    The strengths of DERIVATIVE_ZERO, DERIVATIVE_INFINITE and DISCONTINUOUS follow from the exponent p of a halving,
    which is the local slope of log2(|f|) against log2(distance), so that |f| grows as distance**p there:

    - p > 1 for a flat root;
    - p = 1 for a line;
    - 0 < p < 1 for a steep root;
    - p = 0 for a step;
    - p < 0 for a pole.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(self, samples_around_root: SamplesAroundRoot) -> None:
        """Set up the analysis of the root that `samples_around_root` surround."""
        self._samples_around_root = samples_around_root

    # --------------------------------------------------------------------------
    #  Main API
    # --------------------------------------------------------------------------
    def extract_all(self) -> SnuffledRootProperties:
        """Return the score of the root for each `RootProperty`.

        Each property first gets a strength per halving. Where a halving is irregular, the strengths that follow from
        its exponent are lowered. The score is the average strength over all halvings.
        """
        # the more irregular a halving is, the less reliable its exponent is, and the less it counts for the properties
        # that follow from that exponent
        irregular_strength = self._irregular_strength_per_halving()
        regular_weight = 1.0 - irregular_strength

        strengths = {
            RootProperty.IRREGULAR: irregular_strength,
            RootProperty.DERIVATIVE_ZERO: regular_weight * self._derivative_zero_strength_per_halving(),
            RootProperty.DERIVATIVE_INFINITE: regular_weight * self._derivative_infinite_strength_per_halving(),
            RootProperty.DISCONTINUOUS: regular_weight * self._discontinuous_strength_per_halving(),
            RootProperty.ASYMMETRIC: self._asymmetric_strength_per_halving(),
        }
        return SnuffledRootProperties([self._average_over_halvings(strengths[prop]) for prop in RootProperty])

    # --------------------------------------------------------------------------
    #  Strengths
    # --------------------------------------------------------------------------
    def _derivative_zero_strength_per_halving(self) -> np.ndarray:
        """Return 1 - 1/p per side, which is 0 for a line and rises to 1 for ever flatter roots."""
        return 1.0 - 1.0 / np.maximum(self._exponents, 1.0)

    def _derivative_infinite_strength_per_halving(self) -> np.ndarray:
        """Return 1 - p per side for a steep root, multiplied by the degree to which p doesn't count as a step."""
        return (1.0 - self._step_weights) * np.clip(1.0 - self._exponents, 0.0, 1.0)

    def _discontinuous_strength_per_halving(self) -> np.ndarray:
        """Return 1 - 1/(2-p) per side, multiplied by the degree to which p counts as a step or pole.

        The result is 0.5 for a step and approaches 1 for ever stronger poles. The formula is that of
        `_derivative_zero_strength_per_halving` with p replaced by 2 - p.
        """
        return self._step_weights * (1.0 - 1.0 / (2.0 - np.minimum(self._exponents, 1.0)))

    def _irregular_strength_per_halving(self) -> np.ndarray:
        """Return how far each log2(|f|) lies from the line through its 2 neighbors, per side and limited to 1.

        The strength is 0 at the first and last sample of a side, and where f is exactly 0 at 1 of the 3 samples.
        """
        x, y = self._samples_around_root.log2_distances, self._samples_around_root.log2_abs_fx
        is_sampled = self._samples_around_root.is_sampled
        strength = np.zeros_like(y)
        if y.shape[1] >= 3:
            right_weight = (x[1:-1] - x[:-2]) / (x[2:] - x[:-2])
            y_on_line = (1.0 - right_weight) * y[:, :-2] + right_weight * y[:, 2:]
            y_lowest = np.minimum(np.minimum(y[:, :-2], y[:, 1:-1]), y[:, 2:])
            # a side is sampled up to its end without gaps, so a sampled right neighbor implies the other 2 samples
            is_usable = is_sampled[:, 2:] & (y_lowest > SamplesAroundRoot.LOG2_OF_ZERO)
            strength[:, 1:-1] = np.where(is_usable, np.minimum(np.abs(y[:, 1:-1] - y_on_line), 1.0), 0.0)
        return strength

    def _asymmetric_strength_per_halving(self) -> np.ndarray:
        """Return d/(d+h), where d is the difference in log2(|f|) between the sides.

        h is `_LOG2_DIFFERENCE_AT_HALF_STRENGTH`. The strength is 0 unless both sides have a sample.
        """
        left, right = self._samples_around_root.log2_abs_fx
        has_both_samples = np.all(self._samples_around_root.is_sampled, axis=0)
        difference = np.where(has_both_samples, np.abs(left - right), 0.0)
        return difference / (difference + _LOG2_DIFFERENCE_AT_HALF_STRENGTH)

    # --------------------------------------------------------------------------
    #  Helpers
    # --------------------------------------------------------------------------
    @cached_property
    def _exponents(self) -> np.ndarray:
        """Return the exponent p of each halving, per side; it is 1, like for a line, where there is no sample.

        The exponent is the slope between the samples of the 2 neighboring halvings. The first and last sample of a side
        have only 1 neighbor, so the sample itself takes the place of the missing one.

        The exponent is inf where f is exactly 0 at the sample nearer to the root, so that a stretch of zeros counts as
        infinitely flat.
        """
        x, y = self._samples_around_root.log2_distances, self._samples_around_root.log2_abs_fx
        exponents = np.ones_like(y)
        for row, n_samples in enumerate(np.sum(self._samples_around_root.is_sampled, axis=1)):
            if n_samples > 0:
                nearer = np.maximum(np.arange(n_samples) - 1, 0)
                farther = np.minimum(np.arange(n_samples) + 1, n_samples - 1)
                slopes = (y[row, farther] - y[row, nearer]) / (x[farther] - x[nearer])
                is_zero = y[row, nearer] == SamplesAroundRoot.LOG2_OF_ZERO
                exponents[row, :n_samples] = np.where(is_zero, np.inf, slopes)
        return exponents

    @cached_property
    def _step_weights(self) -> np.ndarray:
        """Return the degree, from 0 to 1, to which each exponent counts as a step or pole, per side."""
        return np.clip((_MIN_STEEP_EXPONENT - self._exponents) / (_MIN_STEEP_EXPONENT - _MAX_STEP_EXPONENT), 0.0, 1.0)

    def _average_over_halvings(self, strength: np.ndarray) -> float:
        """Return the average strength over all halvings up to the farther interval edge.

        At each halving, the strength is averaged over the sides that lie inside the interval there. A halving without
        a sample, such as one beyond a neighboring root, counts as 0.
        """
        is_in_interval = self._samples_around_root.is_in_interval
        strength_per_halving = np.sum(strength * is_in_interval, axis=0) / np.sum(is_in_interval, axis=0)
        # the last halving lies only partly inside the interval, but counts in full, so the average can exceed 1
        average = float(np.sum(strength_per_halving)) / self._samples_around_root.log2_farther_edge_distance
        return min(average, 1.0)
