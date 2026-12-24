from enum import StrEnum

from snuffled._core.models.base import NamedArray


class RootProperty(StrEnum):
    """Each member names a score from 0 to 1 that describes 1 property of a function around its roots.

    A score is 0 if the property never affects a solver that narrows down a root to a width of `dx`, and 1 for the
    strongest form of the property at every scale.

    A score averages over all scales between `dx` and the distance to the farther interval edge: every doubling of the
    distance to the root counts equally, so most of the score's weight lies close to the root.

    If f has several roots, a score is the average over the analyzed roots. Without roots, every score is 0, and
    `Diagnostic.NO_ZEROS_DETECTED` flags this case. Only roots at which f changes sign are analyzed.

    - IRREGULAR: how irregularly |f| grows with the distance to the root, as for noise or for a pattern that repeats
      at every scale.
    - DERIVATIVE_ZERO: how flat f is around the root. If |f| grows as distance**p, the score is 1 - 1/p for p > 1. A
      stretch of zeros scores as infinitely flat.
    - DERIVATIVE_INFINITE: how steep f is around the root. If |f| grows as distance**p, the score is 1 - p for p < 1. If
      p is so close to 0 that f can hardly be told apart from a step, f scores partly or entirely on DISCONTINUOUS.
    - DISCONTINUOUS: how much f looks like a step or a pole. A pure step scores 0.5, whereas it scores 1 on
      FunctionProperty.DISCONTINUOUS. The score of a pole approaches 1 as the pole gets stronger. A continuous
      function can score too: a very steep part looks like a step at every scale larger than its own width.
    - ASYMMETRIC: how much |f| differs between the 2 sides of the root.
    """

    IRREGULAR = "root_irregular"
    DERIVATIVE_ZERO = "root_derivative_zero"
    DERIVATIVE_INFINITE = "root_derivative_infinite"
    DISCONTINUOUS = "root_discontinuous"
    ASYMMETRIC = "root_asymmetric"


class SnuffledRootProperties(NamedArray):
    """Object providing detected (snuffled) values for all RootProperty members."""

    def __init__(self, values: list[float] | None = None) -> None:
        super().__init__(names=list(RootProperty), values=values)
