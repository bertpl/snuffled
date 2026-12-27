import sys

# ==================================================================================================
#  Accuracy
# ==================================================================================================
EPS = sys.float_info.epsilon  # 2**-52 for float64

# SMALLEST_NORMAL_FLOAT is the smallest positive normal float (2**-1022 for float64). Below SMALLEST_NORMAL_FLOAT,
# the float spacing no longer shrinks with the magnitude: every subnormal float is a multiple of 2**-1074, the
# smallest positive float.
SMALLEST_NORMAL_FLOAT = sys.float_info.min

LARGEST_FLOAT = sys.float_info.max  # just below 2**1024 for float64

# LOG2_OF_ZERO stands for log2(0). It lies below the log2 of the smallest positive float, -1074, and is finite, so that
# differences between 2 logarithms are finite too.
LOG2_OF_ZERO = -1100.0

# ==================================================================================================
#  Sample counts
# ==================================================================================================
# Public default sample counts (used by Snuffler's signature; tests import these to build
# at-default samplers without hard-coding the values).
DEFAULT_N_FUN_SAMPLES = 10_000
DEFAULT_N_ROOTS = 100

# Hard floor for every sample-count parameter: below this the analysis is not statistically useful
# (and the sampling utilities have no headroom); constructors reject smaller values.
MIN_USEFUL_N_SAMPLES = 10
