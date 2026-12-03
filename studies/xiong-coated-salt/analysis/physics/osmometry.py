"""Re-fit the four-net-charge family used in the main surface comparison."""

import numpy as np
from scipy.optimize import minimize_scalar
from bulk_association import mu_excess, speciate, binary_osmoles
from common import INPUTS, read


def from_half(n, q, half, chain=8):
    """Mass-action constant on the mol/kg standard state at half association."""
    a = half / (2 * n)
    w = half / 2
    u = half - q * a
    t = half - (n + q - 1) * a / 2
    return dict(
        n=n,
        q=q,
        chain=chain,
        logK=np.log(a)
        - n * np.log(w)
        - q * np.log(u)
        - (n + q - 1) * mu_excess(t, chain),
    )


def fit():
    rows = read(INPUTS / "osmometry.csv")
    m, obs = np.array([[float(v) for v in row.values()] for row in rows]).T
    result = []
    for n in [6, 8, 12, 16, 20, 30, 40, 60, 100, 160, 250]:
        q = n - 4

        def loss(half):
            p = from_half(n, q, half)
            eff = speciate(m, 0.0, p)["effective_molality"]
            return np.sqrt(np.mean((binary_osmoles(eff) / (2 * m) - obs) ** 2))

        grid = np.geomspace(0.05, 1.75, 60)
        best = min(grid, key=loss)
        opt = minimize_scalar(
            loss, bounds=(best * 0.92, best * 1.085), method="bounded"
        )
        result.append((opt.fun, n, q, opt.x))
    _, n, q, half = min(result)
    return {8: from_half(n, q, half), 7: from_half(n, q, half * 0.300 / 0.143, 7)}
