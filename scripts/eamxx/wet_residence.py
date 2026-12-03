"""Refine turbulent exposure on identical realized pressure paths."""

import json

import numpy as np
from particula.coupling.eamxx_dispersion import mix_pressure
from particula.coupling.eamxx_donors import residence
from scipy.integrate import quad
from scipy.special import ndtr


def experiment():
    """Constant D=2 Pa²/s, drift 0.1 Pa/s, 4096 particles, one shared clock."""
    n = 4096
    fine = 0.3125
    total = 40.0
    steps = int(total / fine)
    faces = np.array([[[0.0, 5000.0, 10000.0]]])
    mid = np.array([[2500.0, 7500.0]])
    ids = np.arange(n)
    columns = np.zeros(n, int)
    trajectory = np.empty((steps + 1, n))
    trajectory[0] = 4995.0
    for j in range(steps):
        trajectory[j + 1] = mix_pressure(
            trajectory[j] + 0.1 * fine,
            columns,
            ids,
            faces.reshape(1, 3),
            mid,
            np.full_like(mid, 2.0),
            fine,
            1729,
            j,
        )
    result = []
    for stride in (1, 4, 8, 16):
        seconds = np.zeros(n)
        for j in range(0, steps, stride):
            pos = np.zeros((n, 3))
            pos[:, 2] = trajectory[j]
            end = pos.copy()
            end[:, 2] = trajectory[j + stride]
            row, c, h = residence(pos, end, faces, faces, stride * fine)
            np.testing.assert_allclose(
                np.bincount(row, h, minlength=n), stride * fine, atol=1e-13
            )
            np.add.at(seconds, row[c == 1], h[c == 1])
        if stride == 1:
            reference = seconds.copy()
        result.append(
            dict(
                substep_s=stride * fine,
                mean_occupation_s=seconds.mean(),
                standard_error_s=seconds.std(ddof=1) / np.sqrt(n),
                paired_rms_error_s=np.sqrt(np.mean((seconds - reference) ** 2)),
            )
        )
    exact = quad(lambda t: ndtr((-5 + 0.1 * t) / np.sqrt(4 * t)), 0, total)[0]
    np.testing.assert_array_less(
        abs(result[0]["mean_occupation_s"] - exact),
        4 * result[0]["standard_error_s"],
    )
    np.testing.assert_array_less(
        0.0, np.diff([r["paired_rms_error_s"] for r in result])
    )
    return dict(analytic_mean_s=exact, paths=n, runs=result)


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
