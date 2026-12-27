from enum import StrEnum

from snuffled._core.models.base import NamedArray


class RootProperty(StrEnum):
    """Each member names a score from 0 to 1 that describes 1 property of a function in the neighborhood of its roots.

    The neighborhood of a root runs from a distance of `dx` up to a distance of sqrt(dx * (x_max - x_min)). Here, `dx`,
    `x_min` and `x_max` are arguments of `Snuffler`: a solver narrows down a root from the interval [x_min, x_max] to a
    width of `dx`.

    FLAT and STEEP also compare the neighborhood with the rest of the function, and that comparison counts for half of
    the score. The other scores describe only the neighborhood. An irregular root can score above 0 on FLAT and STEEP,
    although it is neither flat nor steep on average.

    A score is 0 if the function doesn't show the property, and 1 for the strongest form of the property.

    Except for DISCONTINUOUS, every doubling of the distance to the root within the neighborhood counts equally, so most
    of the weight lies close to the root. Only IRREGULAR leaves out the doubling closest to the root, because measuring
    the irregularity also takes a sample closer to the root.

    If f has several roots, a score is the average over the analyzed roots. Without roots, every score is 0, and
    `Diagnostic.NO_ZEROS_DETECTED` flags this case. Only roots at which f changes sign are analyzed.

    - IRREGULAR: how irregularly |f| grows with the distance to the root, as for noise or for a pattern that repeats
      at every scale.
        - The score is about 0.5 if |f| typically differs by a factor of 2 from the value interpolated between slightly
          smaller and larger distances.
        - The score approaches 1 as that factor gets larger.
    - FLAT: how flat f is at the root, in the neighborhood and compared with the rest of the function.
        - If |f| grows as distance**p, the score is 1 - 1/p for p > 1. A stretch of zeros scores as infinitely flat.
        - A function that looks like a line in the neighborhood scores above 0 if it is much steeper farther out.
    - STEEP: how steep f is at the root, in the neighborhood and compared with the rest of the function.
        - If |f| grows as distance**p with 0 < p < 1, the score is at most about 1 - p, and close to it unless p is
          near 0.
        - The score is lower if much of the movement of f between the root and the end of the neighborhood happens
          within `dx` of the root, because f then looks like a step and scores on DISCONTINUOUS. A pure step scores 0.
    - DISCONTINUOUS: how much of the movement of f between the root and the end of the neighborhood happens within `dx`
      of the root.
        - The score follows from r, which is |f| at the distance `dx` divided by |f| at the end of the neighborhood, on
          each side of the root. The score is the average of r / (1 + r), multiplied by 1 minus the score for
          IRREGULAR.
        - A pure step scores 0.5. The score of a pole approaches 1 as the pole gets stronger.
        - A continuous function can score too, if a very steep part at the root is hardly wider than `dx`.
        - A line scores above 0 too, and more so for a larger `dx`: its r is sqrt(dx / (x_max - x_min)).
    - ASYMMETRIC: how much |f| differs between the 2 sides of the root.
    """

    IRREGULAR = "root_irregular"
    FLAT = "root_flat"
    STEEP = "root_steep"
    DISCONTINUOUS = "root_discontinuous"
    ASYMMETRIC = "root_asymmetric"


class SnuffledRootProperties(NamedArray):
    """Object providing detected (snuffled) values for all RootProperty members."""

    def __init__(self, values: list[float] | None = None) -> None:
        super().__init__(names=list(RootProperty), values=values)
