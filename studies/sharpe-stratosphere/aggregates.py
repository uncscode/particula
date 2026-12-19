"""Independent finite-support test on Beeler & Chakrabarty's ADDA table."""

import numpy as np
import polars as pl
from design import BANDS
from eccentric import cross_sections
from evidence import DATA, read_table
from scipy.optimize import linprog
from scipy.special import entr
from transfer import affine


def range_pair(keys, mac):
    """Match each feature over two probability distributions by BC mass."""
    n = mac.size
    eq = np.block([[keys, -keys], [np.ones((1, n)), np.zeros((1, n))]])
    result = linprog(
        np.r_[-mac, mac], A_eq=eq, b_eq=np.r_[np.zeros(len(keys)), 1.0]
    )
    if not result.success:
        raise ArithmeticError(result.message)
    a, b = np.split(result.x, 2)
    assert np.isclose(b.sum(), 1.0, atol=1.0e-8)
    assert np.max(abs(keys @ (a - b))) < 1.0e-6
    fit, radius = affine(keys, mac[:, None])
    gap = (a - b) @ mac
    assert abs(gap - 2 * radius) < 1.0e-5
    return gap, a, b, fit


def aggregate(source=DATA / "digitizations.zip"):
    """Run on fixed published rows. No borrowed DCOTSS frequencies or offsets."""
    table = read_table(source, "adda")
    m, r, area, y, df, shift = (
        table.select("mass", "Rbc", "Cabs", "MAC", "Df", "PSP").to_numpy().T
    )
    m *= 1.0e15
    assert len(m) == 345 and np.max(abs(1000 * area / m - y)) < 1.0e-6
    c = np.cbrt(6.0e6 * m / (1.8 * np.pi))
    d = c * np.cbrt(1 + 1.5 * r)
    matched = (
        (c >= 40)
        & (c <= 300)
        & (d >= 100)
        & (d < 866)
        & (c / d <= 0.875)
        & (r > 0)
    )
    center = (
        np.array(
            [
                cross_sections(v, 532, u / v, 0.0, 1.55, 1.95 + 0.79j, 38, 18)[
                    0, 2
                ]
                for u, v in zip(c, d, strict=True)
            ]
        )
        * 0.001
        / m
    )
    partitions = np.digitize(d, BANDS)
    bins = np.equal.outer(np.arange(5), partitions).astype(float)
    baseline = np.vstack([bins, bins / m, bins * r])
    entropy = (1 + r) * (entr(1 / (1 + r)) + entr(r / (1 + r)))
    keys = {
        "mass": baseline,
        "d43": np.vstack([baseline, c / 100]),
        "dimension": np.vstack([baseline, df]),
        "phase": np.vstack([baseline, shift]),
        "binary": np.vstack([baseline, entropy]),
        "d43_phase": np.vstack([baseline, c / 100, shift]),
        "d43_binary": np.vstack([baseline, c / 100, entropy]),
    }
    rows = []
    points = []
    for name, mask in [("range", matched), ("all", np.ones_like(matched))]:
        for tag, key in keys.items():
            for model, response in [("adda", y), ("center", center)]:
                gap, a, b, fit = range_pair(key[:, mask], response[mask])
                rows.append(
                    dict(
                        support=name,
                        model=model,
                        test=tag,
                        n=mask.sum(),
                        width=gap,
                        mac_a=a @ response[mask],
                        mac_b=b @ response[mask],
                        d43_a=a @ c[mask],
                        d43_b=b @ c[mask],
                        shift_a=a @ shift[mask],
                        shift_b=b @ shift[mask],
                        cross_gap=(a - b)
                        @ (y if model == "center" else center)[mask],
                        max_error=np.max(abs(fit - y[mask])),
                        mean_error=np.mean(abs(fit - y[mask])),
                    )
                )
                if tag in ("mass", "d43") and name == "range":
                    for k, idx in enumerate(np.where(mask)[0]):
                        points.append(
                            dict(
                                row=idx + 2,
                                model=model,
                                test=tag,
                                bc_mass_a=a[k],
                                bc_mass_b=b[k],
                                fitted=fit[k],
                                modeled=response[idx],
                                d_nm=d[idx],
                                c_nm=c[idx],
                                psp=shift[idx],
                                ratio=r[idx],
                            )
                        )
    check = []
    for j, left in enumerate((-0.1, 0.5, 3, 5, 8, 11, 13, 20, 40)):
        right = (0.5, 3, 5, 8, 11, 13, 20, 40, 55)[j]
        use = (r > left) & (r <= right) & (shift <= 1)
        check.append(
            dict(mean_rbc=r[use].mean(), mean_mac=y[use].mean(), n=use.sum())
        )
    return dict(
        aggregate=pl.DataFrame(rows),
        particles=pl.DataFrame(points),
        fig4a=pl.DataFrame(check),
    )
