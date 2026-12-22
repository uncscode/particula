"""Two different material assignments at a common elemental inventory.

A two-edge inversion constrains totals per group of rays. It assumes
independent atoms, no extra blur, C and O attenuation only, and zero
oxygen and hydrogen in the soot. This is not a chemical retrieval.
"""

import numpy as np
import polars as pl
from scipy.optimize import brentq

from optics import (
    CHAR,
    LOW,
    SOOT,
    diameter,
    index,
    inventory,
    mix,
    shell,
    sphere,
)

MODES = ("external", "dispersed", "core", "skin")
WAVES = np.array([450.0, 550.0, 660.0, 870.0])
ATOMIC_MASS = 1.6605390666e-27
MASS = np.array([12.011, 15.999, 1.008, 39.098, 32.06])


def budgets(data):
    """Closed conditional budgets. Volume nm³, masses fg, densities g cm⁻³."""
    ref = pl.read_csv(data / "cross_sections.csv")
    if ref["element"].to_list() != list("cohks"):
        raise ValueError("Element order")
    xs = ref.select("carbon_m2", "oxygen_m2").to_numpy().T
    table = pl.read_csv(data / "inventory.csv").filter(pl.col("field") == 93)
    obs = pl.read_csv(data / "spatial.csv").filter(
        (pl.col("field") == 93)
        & (pl.col("model") == "exclusive")
        & (pl.col("sigma") == 0)
    )
    for rec in table.filter(pl.col("tagged") > 0).iter_rows(named=True):
        obj = rec["particle"]
        o = obs.filter(pl.col("particle") == obj).row(0, named=True)
        raw = np.array([[o["c_tag"], o["c_rest"]], [o["o_tag"], o["o_rest"]]])
        area = rec["pitch_nm"] ** 2 * 1e-18
        v = rec["a_org_nm3"] + rec["a_soot_nm3"]
        for scale, rho, hc in [
            (1.0, 1.8, 1.0),
            (0.8, 1.8, 1.0),
            (1.2, 1.8, 1.0),
            (1.0, 2.0, 1.0),
            (1.0, 1.8, 0.5),
            (1.0, 1.8, 1.5),
        ]:
            cross = xs[:, :2].copy()
            cross[:, 0] *= scale
            atoms = np.linalg.solve(cross, raw * area)
            np.testing.assert_allclose(cross @ atoms / area, raw)
            total = atoms.sum(1)
            masses = total * MASS[:2] * ATOMIC_MASS * 1e18
            hydrogen = total[0] * hc * MASS[2] * ATOMIC_MASS * 1e18
            for x in [0.0, 0.1, 0.2, 0.27, 0.4]:
                pure = x * raw[0, 0] * area / cross[0, 0]
                host = atoms.copy()
                host[0, 0] -= pure
                if np.min(host) < 0:
                    raise ValueError("Negative inventory")
                ms = pure * MASS[0] * ATOMIC_MASS * 1e18
                f = ms * 1e6 / (rho * v)
                mh = (MASS[:2] @ host.sum(1)) * ATOMIC_MASS * 1e18 + hydrogen
                np.testing.assert_allclose(mh + ms, masses.sum() + hydrogen)
                yield dict(
                    obj=obj,
                    scale=scale,
                    rho=rho,
                    hc=hc,
                    x=x,
                    f=f,
                    d_nm=diameter(v),
                    oc_tag=host[1, 0] / host[0, 0],
                    oc_rest=host[1, 1] / host[0, 1],
                    rho_host=mh * 1e6 / ((1 - f) * v),
                    c_fg=masses[0],
                    o_fg=masses[1],
                    h_fg=hydrogen,
                    soot_fg=ms,
                    host_fg=mh,
                )


def cross_sections(d, w, f, mode, host, soot):
    """Return [absorption, scattering] in µm² for any broadcastable inputs."""
    d, w, f, host, soot = np.broadcast_arrays(d, w, f, host, soot)
    if mode == "external":
        v = f * np.array(sphere(d, w, soot)) + (1 - f) * np.array(
            sphere(d, w, host)
        )
    elif mode == "dispersed":
        v = np.array(sphere(d, w, mix(f, host, soot)))
    elif mode == "core":
        v = np.array(shell(d, w, f, soot, host))
    elif mode == "skin":
        v = np.array(shell(d, w, 1 - f, host, soot))
    else:
        raise ValueError(mode)
    return 1e12 * np.array([v[0], v[1] - v[0]])


def host_models(data):
    """One factor or one source at a time. No probability weights."""
    dig = pl.read_csv(data / "eels.csv")
    curve = np.interp(WAVES, dig["wave"], dig["n"]) + 1j * np.interp(
        WAVES, dig["wave"], dig["k"]
    )
    yield "central", index(WAVES), SOOT
    yield "trace", curve, SOOT
    yield "char", index(WAVES, CHAR), SOOT
    yield "low_soot", index(WAVES), LOW
    for name, ri in [
        ("flat", (1.49, 0.056, -0.01)),
        ("steep", (1.49, 0.056, 0.99)),
        ("low_k", (1.49, 0.053, 0.49)),
        ("high_k", (1.49, 0.059, 0.49)),
        ("high_n", (1.70, 0.056, 0.49)),
        ("low_n", (1.38, 0.056, 0.49)),
    ]:
        yield name, index(WAVES, ri), SOOT


def contrasts(data, d, frac):
    """Propagate an angularly unresolved mixture at fixed number and size."""
    for label, host, guest in host_models(data):
        for mode in MODES:
            curves = cross_sections(
                d, WAVES, np.array([0.0, frac])[:, None], mode, host, guest
            )
            for j, w in enumerate(WAVES):
                a, b = curves[0, :, j]
                s, t = curves[1, :, j]
                yield dict(
                    wave=w,
                    host=label,
                    mode=mode,
                    base=a,
                    alternative=b,
                    scattering_base=s,
                    scattering_alt=t,
                    ratio=b / a,
                    max_error=abs(b - a) / (a + b),
                )


def mimics(d, f):
    """Fit a no-soot host to two absorption values. Predict the other channels.

    Fix real n. Solve for each k on the low-loss branch, then interpolate
    with a two-parameter power law. Check transfer to a second diameter
    without refitting. This second comparison assumes unchanged material.
    """
    for mode in MODES:
        target = cross_sections(d, WAVES, f, mode, index(WAVES), SOOT)
        for n in [1.49, 1.46, 1.52]:

            def solve(i, n=n, target=target):
                def delta(k):
                    return float(
                        sphere(d, WAVES[i], n + 1j * k)[0] * 1e12 - target[0, i]
                    )

                return brentq(delta, 0.00001, 0.25)

            k1, k2 = solve(0), solve(-1)
            w = np.log(k1 / k2) / np.log(870 / 450)
            k550 = k1 * (450 / 550) ** w
            alt = index(WAVES, (n, k550, w))
            for size in [d, 150.0, 250.0, 550.0]:
                expected = cross_sections(
                    size, WAVES, f, mode, index(WAVES), SOOT
                )
                fitted = cross_sections(size, WAVES, 0.0, mode, alt, SOOT)
                if size == d:
                    np.testing.assert_allclose(
                        expected[0, [0, -1]], fitted[0, [0, -1]], rtol=1e-8
                    )
                for j, wave in enumerate(WAVES):
                    ab, sc = fitted[:, j] / expected[:, j]
                    yield dict(
                        mode=mode,
                        d_nm=size,
                        wave=wave,
                        n=n,
                        k550=k550,
                        w=w,
                        k=alt[j].imag,
                        abs_ratio=ab,
                        sca_ratio=sc,
                        err_abs=abs(ab - 1) / (ab + 1),
                        err_sca=abs(sc - 1) / (sc + 1),
                    )


def run(data, out):
    """Write input assumptions alongside all calculated comparisons."""
    tbl = pl.DataFrame(list(budgets(data)))
    tbl.write_csv(out / "budget.csv")
    base = tbl.filter(
        (pl.col("obj") == 7)
        & (pl.col("scale") == 1)
        & (pl.col("rho") == 1.8)
        & (pl.col("hc") == 1)
        & (pl.col("x") == 0.2)
    )
    d, f = base.select("d_nm", "f").row(0)
    for name, rows in [
        ("densities", densities(data)),
        ("contrast", contrasts(data, d, f)),
        ("mimics", mimics(d, f)),
    ]:
        pl.DataFrame(list(rows)).write_csv(out / f"{name}.csv")
    return d, f


def literal(data):
    """What would the literal material references predict at both edges?"""
    xs = (
        pl.read_csv(data / "cross_sections.csv")
        .select("carbon_m2", "oxygen_m2")
        .to_numpy()
        .T
    )

    def jump(formula, rho):
        return xs @ formula / (MASS @ formula * ATOMIC_MASS) * rho * 1e-6

    pure = jump([1, 0, 0, 0, 0], 2.0)
    oxalic = jump([2, 4, 2, 0, 0], 1.9)
    salt = jump([0, 4, 0, 2, 1], 2.66)
    for key in ("093", "097", "103", "107"):
        a = np.load(data / f"maps{key}.npz")
        tag = a["soot"] > 0
        row = (
            pl.read_csv(data / "oxygen.csv")
            .filter(
                (pl.col("field") == int(key))
                & (pl.col("test") == "common")
                & (pl.col("dx") == 0)
                & (pl.col("dy") == 0)
            )
            .row(0, named=True)
        )
        measured = np.array([row["tag_c"], row["tag_o"]])
        first = pure * a["soot"][tag].sum()
        b = a["b"][:, tag].sum(1)
        second = b[0] * oxalic + b[1] * salt + b[2] * 0.9 * pure
        for name, pred in [("A", first), ("B", second)]:
            yield dict(
                field=int(key),
                product=name,
                carbon=pred[0] / measured[0],
                oxygen=pred[1] / measured[1],
                salt_c=b[1] * salt[0] / measured[0],
                tagged=tag.sum(),
                covered=np.sum((a["b"][2] > 0) & tag),
            )


def densities(data):
    """Check the group densities implied by the common carbon-shaped volume."""
    xs = (
        pl.read_csv(data / "cross_sections.csv")
        .select("carbon_m2", "oxygen_m2")
        .to_numpy()
        .T
    )
    t = pl.read_csv(data / "inventory.csv").filter(
        (pl.col("field") == 93) & (pl.col("particle") == 7)
    )
    a, b, _, _ = inventory(t)
    obs = pl.read_csv(data / "rays.csv")
    raw = np.array(
        [
            obs.filter(pl.col("tag") == key).select("jump", "o0").sum().row(0)
            for key in (1, 0)
        ]
    ).T
    atoms = np.linalg.solve(xs[:, :2], raw * (35e-9) ** 2)
    fg = (
        atoms
        * (MASS[:2, None] + np.array([[MASS[2]], [0.0]]))
        * ATOMIC_MASS
        * 1.0e18
    )
    total = fg.sum(0)
    for scenario, vol in [("A", a.item()), ("B", b.item())]:
        groups = vol * raw[0] / raw[0].sum()
        for x in [0.0, 0.2]:
            ns = x * raw[0, 0] * (35e-9) ** 2 / xs[0, 0]
            ms = ns * ATOMIC_MASS * MASS[0] * 1.0e18
            vs = ms * 1e6 / 1.8
            host = (total - [ms, 0]) * 1.0e6 / (groups - [vs, 0])
            yield dict(
                scenario=scenario,
                x=x,
                volume_nm3=vol,
                rho_bulk=total.sum() * 1.0e6 / vol,
                rho_tag=host[0],
                rho_rest=host[1],
                fraction=vs / vol,
                x_equal=(atoms[0, 0] - atoms[1, 0] * atoms[0, 1] / atoms[1, 1])
                * xs[0, 0]
                / ((35e-9) ** 2 * raw[0, 0]),
            )
