"""Does an average core ratio replace matching every offset to its core?"""

import numpy as np
import polars as pl
from eccentric import cross_sections
from experiment import DRAWS, N, decision, design
from particula.experimental_design import calibrate_test
from scipy.special import roots_legendre


def label_rates(q, weights):
    """Rim fraction for each size, with 50% incidence by carrier number."""
    values = {
        "volume": np.zeros_like(q),
        "mixed": np.full_like(q, 0.5),
        "surface": np.ones_like(q),
    }
    for name, order in (("small", q), ("large", -q)):
        fraction = np.zeros_like(q)
        taken = 0.0
        for ratio in np.unique(order):
            mask = order == ratio
            total = weights[mask].sum()
            fraction[mask] = np.clip((0.5 - taken) / total, 0.0, 1.0)
            taken += total
        assert np.isclose(fraction @ weights, 0.5)
        values[name] = fraction
    return values


def compact(witness):
    """Hold the two sizes and masses fixed, varying radial position only."""
    host, c, w = witness.select("d_nm", "core_nm", "carrier_share").to_numpy().T
    assert abs(w.sum() - 1) < 1.0e-6
    w = w / w.sum()
    q = c / host
    mass = 1.8 * np.pi / 6 * c**3 * 1.0e-6
    x, g = roots_legendre(24)
    r = (1 + x) / 2
    radial = 1.5 * g * r * r
    rows = []
    for d, v in zip(host, q, strict=True):
        u = (0.975 - v) * np.r_[0.0, r, 1.0]
        area = cross_sections(d, 550, v, u, order=28, inner=14)[:, 2]
        rows.append([area[0], radial @ area[1:-1], area[-1]])
    center, volume, edge = np.array(rows).T * 0.001 / (w @ mass)
    laws = label_rates(q, w)
    states = []
    for name, pi in laws.items():
        states.append(
            dict(
                placement=name,
                mean_q=w @ q,
                d43_nm=(w * mass) @ c / (w @ mass),
                mean_mass_fg=w @ mass,
                number_share=w @ pi,
                bc_share=(w * mass) @ pi / (w @ mass),
                centered=w @ center,
                mac=w @ (volume + pi * (edge - volume)),
                mean_z=3 * np.pi / 16 + np.pi / 16 * (w @ pi),
                pooled_mean=3 * np.pi / 16
                + np.pi / 16 * ((w * (0.975 - q)) @ pi / (w @ (0.975 - q))),
            )
        )
    return w, 0.975 - q, laws, states


def sample(w, free, rates, seed):
    """One randomly drawn set of particles and orientations per experiment."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(DRAWS // 500):
        shape = (500, N)
        j = rng.choice(len(w), shape, p=w)
        radial = np.cbrt(rng.random(shape))
        radial[rng.random(shape) < rates[j]] = 1.0
        z = np.sqrt(1 - rng.random(shape) ** 2) * radial
        a = free[j]
        out.append(np.c_[z.mean(axis=1), (z * a).sum(axis=1) / a.sum(axis=1)])
    return np.vstack(out)


def compare(populations):
    """Calibrate mean tests separately for each known size composition."""
    seeds = np.random.SeedSequence(815061)
    states = []
    results = []
    for side in ("A", "B"):
        weights, free, laws, records = compact(
            populations.filter(
                (pl.col("test") == "mass") & (pl.col("side") == side)
            )
        )
        states.extend(dict(side=side, **item) for item in records)
        calibration, reference = [
            sample(weights, free, laws["volume"], s) for s in seeds.spawn(2)
        ]
        for name, pi in laws.items():
            if name == "volume":
                continue
            alternative = sample(weights, free, pi, seeds.spawn(1)[0])
            for error in (0.025, 0.05):
                t, p0, p1 = decision(1.0 if name == "surface" else 0.5, error)
                exact = design(p0, p1)
                for k, method in enumerate(("paired_mean", "unpaired_mean")):
                    test = calibrate_test(
                        calibration[:, k] + error,
                        reference[:, k] + error,
                        alternative[:, k] - error,
                    )
                    results.append(
                        dict(
                            side=side,
                            placement=name,
                            method=method,
                            error=error,
                            draws=DRAWS,
                            threshold=test.threshold,
                            fp=int(test.table[0, 1]),
                            tp=int(test.table[1, 1]),
                            alpha=test.false_positive_rate,
                            alpha_low=test.false_positive_interval[0],
                            alpha_high=test.false_positive_interval[1],
                            power=test.power,
                            power_low=test.power_interval[0],
                            power_high=test.power_interval[1],
                            paired_cutoff=t,
                            paired_tail_power=exact["power"],
                        )
                    )
    return dict(
        paired_optics=pl.DataFrame(states), paired_means=pl.DataFrame(results)
    )
