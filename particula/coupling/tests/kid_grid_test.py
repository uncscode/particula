"""KiD-A dry-air mass forcing, reversal handling and slice thickness."""

import numpy as np
import pytest
from particula.coupling.grid import FlowGrid
from particula.coupling.kid import KidBuilder
from scipy.optimize import brentq


def test_exact_reversal_between_source_knots():
    """Find the first reversal with an independent per-face root search."""
    flow = KidBuilder("cumulus").build()
    grid = FlowGrid(
        (36, 1, 24),
        ((0, 9000), (0, 4), (0, 3000)),
        ("open", "open", *["closed"] * 4),
    )
    frame = flow.interval(grid, 300, 470)
    x, _, z = grid.edges

    def rates(time):
        values = flow.field.streamfunction(x[:, None], z[None, :], time)
        return np.concatenate(
            [np.diff(values, axis=ax).ravel() for ax in [0, 1]]
        )

    first, last = rates(300), rates(400)
    roots = [
        brentq(lambda t, idx=i: rates(t)[idx], 300, 400)
        for i in np.flatnonzero(first * last < 0)
    ]
    assert frame.end == pytest.approx(min(roots))
    assert 300 < frame.end < 400
    np.testing.assert_allclose(frame.transfer.sum(axis=1), 0, atol=2e-12)
    np.testing.assert_allclose(
        frame.transfer,
        (frame.end - 300) * flow._transfers(grid, (frame.end + 300) / 2),
        atol=2e-11,
    )
    assert flow.interval(grid, frame.end, 400).end > frame.end
    assert flow.interval(grid, 50, 130).end == 100
    np.testing.assert_allclose(
        frame.dry_air_mass.sum(),
        flow.field.profile.column_mass(0, 3000) * 9000 * 4,
    )
