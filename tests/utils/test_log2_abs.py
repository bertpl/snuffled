import numpy as np
import pytest

from snuffled._core.utils.constants import LARGEST_FLOAT, LOG2_OF_ZERO
from snuffled._core.utils.log2_abs import compute_log2_abs


def test_compute_log2_abs():
    """The result is log2(|value|), and LOG2_OF_ZERO for 0, which lies below the log2 of every other float."""
    # --- arrange ----------------------
    values = np.array([8.0, -0.25, 0.0, -0.0, 5e-324, -LARGEST_FLOAT])

    # --- act --------------------------
    log2_abs = compute_log2_abs(values)

    # --- assert -----------------------
    assert log2_abs == pytest.approx([3.0, -2.0, LOG2_OF_ZERO, LOG2_OF_ZERO, -1074.0, 1024.0])
    assert np.min(log2_abs[values != 0.0]) > LOG2_OF_ZERO
