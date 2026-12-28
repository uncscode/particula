"""Exposure-normalized event rates from detached NumPy observations."""

import numpy as np
from numpy.testing import assert_array_equal

from particula.execution.crossings import CrossingObservation


def test_interval_rates_from_cumulative_counts():
    """Use both volume-time exposures after subtracting the earlier reading.

    Particula (2026), Count products reaching a diameter
    https://github.com/uncscode/particula/blob/a3be922da0c8582585ad243d647c4b39197aa6ce/docs/guide/gpu/prepared.md#L497-L519
    Over 4 synthetic seconds, 0.25 and 1.75 m³ give exposures of 1 and
    7 m³ s. Growth and merger totals of 15 and 23 give pooled rates
    of 15/8 and 23/8 m⁻³ s⁻¹, independent of events before t=9 s.
    """
    args = (("small", "large"), np.array([0.25, 1.75]))
    start = CrossingObservation(9.0, *args, np.array([[9, 6], [5, 7]]), b"run")
    end = CrossingObservation(
        13.0, *args, np.array([[10, 8], [19, 28]]), b"run"
    )
    interval = end.interval_since(start)
    assert_array_equal(interval.counts, [[1, 2], [14, 21]])
    assert_array_equal(interval.rates, [[1, 2], [2, 3]])
    assert_array_equal(interval.pooled_rates, [15 / 8, 23 / 8])
