"""Preserve Lund's volume streamfunction, signed transfers and open lid."""

import runpy
from pathlib import Path

import numpy as np
import pytest


@pytest.mark.parametrize("entrainment", [0.0, 0.09])
def test_lund_matches_original_face_stencil(entrainment, monkeypatch):
    """Compare every face to the original study stencil, including signed zero."""
    folder = (
        Path(__file__).resolve().parents[1] / "studies/lund-freezing/cloud-eddy"
    )
    monkeypatch.syspath_prepend(str(folder))
    model = runpy.run_path(str(folder / "cloud.py"))
    case = model["Case"](entrain=entrainment)
    grid, replay, *_ = model["geometry"](case)
    frame = replay.frames[0]
    x, _, z = grid.edges
    phase = 2 * np.pi / model["L"]
    eta = z / model["H"]
    psi = (
        -np.sin(phase * x[:, None])
        / phase
        * (case.eddy * np.sin(np.pi * eta) + entrainment * eta**3)
    )
    psi[-1] = psi[0]
    psi[:, 0] = 0.0
    if entrainment == 0:
        psi[:, -1] = 0.0
    u = np.diff(psi, axis=1)
    w = -np.diff(psi, axis=0)
    expected = np.zeros((case.n, case.n, 6))
    expected[:, :, 0], expected[:, :, 1] = -u[:-1], u[1:]
    expected[:, :, 4], expected[:, :, 5] = -w[:, :-1], w[:, 1:]
    expected *= case.dt
    assert frame.transfer.tobytes() == expected.tobytes()
    assert frame.dry_air_mass is None
    lid = expected[:, -1, 5]
    assert bool(lid.max() > 0 > lid.min()) == bool(entrainment)
