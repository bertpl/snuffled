import operator
from collections.abc import Callable

from snuffled._core.models import AnalysisScales, SnuffledDiagnostics, SnuffledProperties
from snuffled._core.utils.constants import DEFAULT_N_FUN_SAMPLES, DEFAULT_N_ROOTS
from snuffled._core.utils.rng_seed import RngSeed

from .diagnostic import DiagnosticAnalyser
from .function import FunctionAnalyser
from .roots import RootsAnalyser
from .sampling import FunctionSampler, RandomSubIntervalSampler, RootSurroundingsSampler


class Snuffler:
    """Analyze a function on an interval, and score the properties that make its roots hard to find.

    Non-finite function values are handled at the sampling boundary so analysis never crashes:
      - ``+-inf`` is replaced by plus or minus the largest float and still characterized (a pole is scored as
        discontinuous);
        ``INF_VALUES_DETECTED`` flags that it occurred.
      - ``NaN`` sets ``NAN_VALUES_DETECTED`` and, per contract, leaves every *other* metric unspecified
        (finite, but its value may be anything) — a NaN-returning function is not a well-defined target.
    """

    # --------------------------------------------------------------------------
    #  Constructor
    # --------------------------------------------------------------------------
    def __init__(
        self,
        fun: Callable[[float], float],
        x_min: float,
        x_max: float,
        dx: float,
        seed: int,
        n_fun_samples: int = DEFAULT_N_FUN_SAMPLES,
        n_roots: int = DEFAULT_N_ROOTS,
    ) -> None:
        """Set up the analysis of `fun` on [x_min, x_max].

        `seed` seeds every random draw in the analysis: the same seed gives the same results, and the
        analysis leaves the global states of `random` and NumPy unchanged.

        `n_fun_samples` is the number of samples across the whole interval. It also determines how often the function is
        sampled around each root, and the number of random parts of the interval. The function is sampled at 3 points of
        each of those parts. The samples around the roots and in those parts are extra evaluations on top of
        `n_fun_samples`.

        If the function has few roots, a higher `n_fun_samples` makes its root scores vary less with `seed`.

        Raises:
            TypeError: If `seed` is not an integer, such as a Python `int` or a NumPy integer.
            ValueError: If `seed` does not fit in an int64, if `n_fun_samples` or `n_roots` is below
                `MIN_USEFUL_N_SAMPLES`, or if `dx` is below
                `np.spacing(max(abs(x_min), abs(x_max), x_max - x_min))`, the spacing between adjacent
                floats at the largest of |x_min|, |x_max| and the interval width.
        """
        rng_seed = RngSeed(operator.index(seed))
        function_sampler = FunctionSampler(fun, x_min, x_max, dx, rng_seed, n_fun_samples, n_roots)
        self.function_sampler = function_sampler
        # the function analysis and the root analysis share 1 sampler, so that the function is sampled around the roots
        # only once
        root_surroundings_sampler = RootSurroundingsSampler(function_sampler, rng_seed)
        analysis_scales = AnalysisScales(dx=dx, whole_interval_width=x_max - x_min)
        # the random sub-intervals are at least `AnalysisScales.boundary` wide, because the root scores describe the
        # function at smaller distances
        random_sub_interval_sampler = RandomSubIntervalSampler(
            function_sampler, rng_seed, min_width=analysis_scales.boundary
        )
        self._function_analyser = FunctionAnalyser(root_surroundings_sampler, random_sub_interval_sampler)
        self._roots_analyser = RootsAnalyser(root_surroundings_sampler, analysis_scales)
        self._diagnostics_analyser = DiagnosticAnalyser(function_sampler)

    # --------------------------------------------------------------------------
    #  Main API
    # --------------------------------------------------------------------------
    def extract_all(self) -> SnuffledProperties:
        """Extract every root property, function property and diagnostic."""
        # The function analysis comes first: its discontinuity score uses every sample taken so far, so another order
        # would change that score.
        function_props = self._function_analyser.extract_all()
        root_props = self._roots_analyser.extract_all()

        # The diagnostics come last: the NaN and inf flags cover every sample taken so far, so every analysis that
        # takes samples has to run before the diagnostics.
        diagnostics = self._diagnostics_analyser.extract_all()

        return SnuffledProperties(function_props=function_props, root_props=root_props, diagnostics=diagnostics)

    def extract_diagnostics(self) -> SnuffledDiagnostics:
        """Extract only the diagnostics, which is faster than `extract_all()` because it skips the other analyses.

        `NAN_VALUES_DETECTED` and `INF_VALUES_DETECTED` cover every point at which this `Snuffler` has evaluated the
        function. Without an earlier call of `extract_all()`, those are the points of the sample grid and of root
        finding, so the 2 flags miss a NaN or +-inf at a point that only the other analyses of `extract_all()`
        would sample.
        """
        # the NaN and inf flags cover every sample taken so far, so the function is sampled first: finding the roots
        # also evaluates the sample grid
        _ = self.function_sampler.roots
        return self._diagnostics_analyser.extract_all()
