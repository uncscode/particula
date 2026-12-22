"""Reference table, population normalization and size sensitivity."""

import numpy as np
import polars as pl
from budget import MODES, WAVES, cross_sections

from optics import (
    CHAR,
    LOW,
    RICH,
    SOOT,
    _shell,
    diameter,
    index,
    inventory,
    mix,
    shell,
    sphere,
)

# Cheng et al., Table S1. Extinction (Mm^-1), SSA, g, change in DRF (%).
CHENG = np.array(
    [
        [
            [0.06, 0.85, 0.57, 31.0],
            [0.16, 0.94, 0.70, 43.1],
            [0.36, 0.97, 0.77, 49.5],
            [0.67, 0.98, 0.80, 42.7],
        ],
        [
            [0.11, 0.88, 0.61, 103.9],
            [0.33, 0.93, 0.66, 240.0],
            [0.71, 0.95, 0.72, 483.8],
            [1.17, 0.95, 0.73, 815.9],
        ],
    ]
)


def benchmark():
    """Evaluate both diameter conventions at fixed lognormal width."""
    for order in (48, 80):
        z, q = np.polynomial.hermite.hermgauss(order)
        q /= np.sqrt(np.pi)
        d = 200 * np.exp(np.sqrt(2) * np.log(1.1) * z)
        for radius in (False, True):
            for k, coat in enumerate([1.33, 1.55 + 0.01j]):
                for j, h in enumerate([0, 100, 200, 300, 400]):
                    v = d * (1 + h * (1 + radius) / 200)
                    values = _shell(
                        np.pi * v / 550,
                        d / v,
                        np.full(order, index(550)),
                        np.full(order, coat),
                        6,
                        True,
                    )
                    # 1 particle per cm3. µm² per particle gives Mm^-1.
                    a, b, g = np.array(values) * np.pi * (v * 0.5e-3) ** 2 @ q
                    s = b - a
                    proxy = 4 * 0.8 * a - 0.2**2 * (s - g)
                    if h == 0:
                        base = proxy
                        # Distinct homogeneous implementation.
                        expected = (
                            np.array(sphere(d, 550, index(550))) @ q * 1e12
                        )
                        np.testing.assert_allclose([a, b], expected, rtol=1e-7)
                        continue
                    ref = CHENG[k, j - 1]
                    test = np.array([b, s / b, g / s, 100 * (proxy / base - 1)])
                    units = np.abs((test - ref) / [0.01, 0.01, 0.01, 0.1])
                    if not radius and units.max() > 0.5:
                        raise ArithmeticError("Cheng S1 mismatch")
                    yield dict(
                        nodes=order,
                        radial=radius,
                        coat=["clear", "absorbing"][k],
                        nm=h,
                        ext=b,
                        ssa=s / b,
                        g=g / s,
                        change=test[-1],
                        reciprocal=100 * base / proxy,
                        ref_ext=ref[0],
                        ref_ssa=ref[1],
                        ref_g=ref[2],
                        ref_change=ref[3],
                        matches=sum(units <= 0.5),
                    )


def populations(table):
    """Match diameter and count, then vary the constraints."""
    a, b, f, g = inventory(table)
    sa = a * f
    sb = b * g
    oa, ob = a - sa, b - sb
    if (
        np.any(a <= 0)
        or np.any(b <= 0)
        or np.min(f) < 0
        or np.max(f) > 1
        or np.min(g) < 0
        or np.max(g) > 1
    ):
        raise ValueError("Invalid partition")
    return [
        ("A", a, f),
        ("B", a, g),
        ("B_soot_A_host", a, sb / (sb + oa)),
        ("A_soot_B_host", a, sa / (sa + ob)),
        ("B_own", b, g),
        ("A_at_B", b, f),
        ("A_clip", a, sa / (a + table["clipped_nm3"].to_numpy())),
        ("A_mean", a, np.full_like(f, sa.sum() / a.sum())),
        ("B_mean", a, np.full_like(g, sb.sum() / b.sum())),
        ("B_clear_salt", a, g),
    ]


def allocation(data):
    """Conditional equal-object ensembles with 100 particles cm^-3."""
    table = pl.read_csv(data / "inventory.csv")
    for field in sorted(set(table["field"])) + [0]:
        z = table.filter(pl.col("field") == field) if field else table
        a, b, f, g = inventory(z)
        variants = populations(z)
        host_models = [("reference", RICH, SOOT)]
        if field == 93:
            host_models.extend([("char", CHAR, SOOT), ("low_soot", RICH, LOW)])
        for label, ri, guest in host_models:
            host = index(WAVES[:, None], ri)
            for mode in MODES:
                for name, v, p in variants:
                    if name not in ["A", "B", "B_own"] and (
                        field != 93 or label != "reference"
                    ):
                        continue
                    if name == "B_clear_salt":
                        salt = z["b_salt_nm3"].to_numpy() / (b * (1 - g))
                        water_free = mix(salt, host, 1.52 + 0j)
                    else:
                        water_free = host
                    values = cross_sections(
                        diameter(v), WAVES[:, None], p, mode, water_free, guest
                    )[0]
                    omit = [None]
                    if (
                        field == 93
                        and label == "reference"
                        and name in ("A", "B")
                    ):
                        omit.extend(range(len(v)))
                    for i in omit:
                        take = (
                            np.arange(len(v)) != i
                            if i is not None
                            else np.ones(len(v), bool)
                        )
                        coeff = 100 * values[:, take].mean(axis=1)
                        yield dict(
                            field=field,
                            n=len(v[take]),
                            omitted=i + 1 if i is not None else 0,
                            model=label,
                            mode=mode,
                            allocation=name,
                            mean_v_nm3=v[take].mean(),
                            soot_fraction=v[take] @ p[take] / v[take].sum(),
                            aae=np.log(coeff[0] / coeff[-1])
                            / np.log(870 / 450),
                            **{
                                f"abs_{int(w)}": q
                                for w, q in zip(WAVES, coeff, strict=True)
                            },
                        )


def sizes(data, fraction):
    """Test a measured distribution shape, independent of composition."""
    t = pl.read_csv(data / "mobility.csv")
    d = t["d_nm"].to_numpy()
    counts = t.select(t.columns[1:]).to_numpy()
    norm = counts / counts.sum(0)
    weight = np.column_stack([norm.mean(1), counts.sum(1) / counts.sum(), norm])
    np.testing.assert_allclose(weight.sum(0), 1)
    for label, ri in [("reference", RICH), ("char", CHAR)]:
        for w in (450, 870):
            for mode in MODES:
                x = cross_sections(
                    d,
                    w,
                    np.array([[0.0], [fraction]]),
                    mode,
                    index(w, ri),
                    SOOT,
                )[0]
                a, b = x @ weight
                for i, (c, e) in enumerate(zip(a, b, strict=True)):
                    yield dict(
                        scan=i - 1,
                        host=label,
                        wave=w,
                        mode=mode,
                        base=c,
                        alternative=e,
                        ratio=e / c,
                        max_error=abs(e - c) / (e + c),
                    )


def verify_limits():
    """Independent checks of equal material, edge fractions and series tail."""
    d = np.geomspace(15, 1000, 30)[:, None]
    w = WAVES[None, :]
    for m in [index(w), SOOT]:
        reference = sphere(d, w, m)
        for f in (0, 0.001, 0.2, 0.8, 0.999, 1.0):
            np.testing.assert_allclose(
                shell(d, w, f, m, m), reference, rtol=1e-7, atol=1e-30
            )
    for f in [0.0, 0.04, 0.95, 1.0]:
        v = shell(d, w, f, SOOT, index(w))
        np.testing.assert_allclose(
            v, shell(d, w, f, SOOT, index(w), extra=12), rtol=1e-8
        )
        if f in [0.0, 1.0]:
            expected = sphere(d, w, SOOT if f else index(w))
            np.testing.assert_allclose(v, expected, rtol=1e-10)
    # Equal index should make a changed allocation unobservable.
    for mode in MODES:
        v = cross_sections(d, w, 0.04, mode, index(w), index(w))
        np.testing.assert_allclose(
            v,
            cross_sections(d, w, 0.0, mode, index(w), index(w)),
            rtol=1e-7,
            atol=1e-18,
        )


def run(data, out, fraction):
    """Run numerical controls before reporting contrasts."""
    verify_limits()
    for key, rows in [
        ("benchmark", benchmark()),
        ("allocation", allocation(data)),
        ("sizes", sizes(data, fraction)),
    ]:
        pl.DataFrame(list(rows)).write_csv(out / f"{key}.csv")
