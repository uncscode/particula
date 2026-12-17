"""Check the model attached to the published ion collision curve."""

import runpy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import particula as par

EXAMPLE = (
    Path(__file__).resolve().parents[1]
    / "docs/studies/examples/particle-processes/coagulation/charged-particles"
    / "ionparticle-coagulation.py"
)


def test_chahl_curve_matches_system_state(monkeypatch):
    """Check every plotted Chahl coefficient against the direct pair API."""
    plots = []
    monkeypatch.setattr(plt, "show", lambda: plots.append(plt.gca()))
    try:
        with plt.rc_context():
            runpy.run_path(str(EXAMPLE))
        _, dimensional = plots
        (curve,) = [
            line for line in dimensional.lines if "Chahl" in line.get_label()
        ]
        radius = np.array([0.45e-9, 3e-9])
        mass = 4 * np.pi / 3 * radius**3 * np.array([1860, 1700])
        charges = np.arange(12)
        expected = [
            par.dynamics.get_coulomb_kernel_chahl2019_via_system_state(
                radius, mass, np.array([-1, q]), 278.0, 101325.0
            )[0, 1]
            for q in charges
        ]
        np.testing.assert_array_equal(curve.get_xdata(), charges)
        np.testing.assert_allclose(
            curve.get_ydata(), expected, rtol=1e-12, atol=0
        )
    finally:
        for axes in plots:
            plt.close(axes.figure)
