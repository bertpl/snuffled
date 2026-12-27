import numpy as np

from .constants import LOG2_OF_ZERO


def compute_log2_abs(values: np.ndarray) -> np.ndarray:
    """Return log2(|value|) for each value, with LOG2_OF_ZERO for a value that is exactly 0."""
    is_nonzero = values != 0.0
    return np.where(is_nonzero, np.log2(np.abs(np.where(is_nonzero, values, 1.0))), LOG2_OF_ZERO)
