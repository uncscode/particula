"""Tabulate the pinned native binary solution along its measured concentration range."""

import csv
import numpy as np
from scipy.integrate import cumulative_simpson


def main():
    from common import HERE
    from inputs import prepare, log_aw, T, equilibrium

    Mw = 0.01801528
    rows = []
    for chain in [7, 8]:
        model = prepare("AS", chain)
        x = np.linspace(0, 1.0, 1001)
        m = x * x
        mix = np.column_stack((np.ones_like(m), m * model.salt_mw[0], np.zeros_like(m)))
        o = -log_aw(model, mix, T) / Mw
        o[0] = 0.0
        # Integrate F_ex''=(O'-2)/m with x=sqrt(m), protecting the limiting law.
        # mu = F_ex'/2, with F_ex'(0)=0. Integrating (phi-1)/m by parts
        # gives mu = phi-1 + integral_0^m (phi(u)-1)/u du.
        v = np.zeros_like(m)
        v[1:] = o[1:] / (2 * m[1:]) - 1
        integrand = np.zeros_like(x)
        integrand[1:] = 2 * v[1:] / x[1:]
        integrand[0] = 2 * integrand[1] - integrand[2]
        mu = v + cumulative_simpson(integrand, x=x, initial=0)
        for i in range(len(m)):
            rows.append(dict(chain=chain, m=m[i], O=o[i], mu_ex=mu[i]))
        idx = [1, 50, 100, 250, 500, 750, 995, 1000]
        for i in idx:
            e = equilibrium(model, mix[i], T)
            assert e.beta is None
            assert abs(np.log(e.alpha.neutral_activities[0]) + Mw * o[i]) < 1e-9
        print(chain, "minimum dO/dm", np.diff(o).min(), np.diff(o)[-1] / np.diff(m)[-1])
    with open(HERE / "baseline.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
