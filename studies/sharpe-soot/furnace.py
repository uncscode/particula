"""Test a fixed interference screen against separate carbonization data.

The histogram abscissa is the archived scattering-equivalent to
incandescence-equivalent diameter ratio. Weights give a fraction of
plotted signal conditional on detection, not an atmospheric abundance.
"""

import csv
import io
import re
from zipfile import ZipFile

import numpy as np
import polars as pl


def high_power(source, out):
    """Size-conditioned cross-check on a separate high-current series."""
    rows = []
    with ZipFile(source / "Figure%20S11.zip") as z:
        for name in z.namelist():
            q = re.search(r"Fig_S11a_x(\d+)_4000mA_(\d+)C\.csv", name)
            if not q:
                continue
            data = csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig")))
            xyz = []
            skips = 0
            pairs = []
            for r in data:
                try:
                    diam, optical = (
                        float(r["BHBL_BCdiam"]),
                        float(r["SCLG_FitOptDiam"]),
                    )
                    if np.isfinite(diam + optical) and min(diam, optical) > 0:
                        pairs.append((diam, optical / diam))
                    values = [
                        float(r[k])
                        for k in [
                            "BHBL_BCdiam",
                            "SCLG_FitOptDiam",
                            "SAIonBCdiam",
                        ]
                    ]
                except (ValueError, TypeError):
                    skips += 1
                    continue
                if np.all(np.isfinite(values)) and min(values) > 0:
                    xyz.append(values)
                else:
                    skips += 1
            if not xyz:
                rows.append(
                    dict(
                        run=q[1],
                        temp_c=int(q[2]),
                        bin="all",
                        total=0,
                        flagged=0,
                        skips=skips,
                        median=None,
                        pairs=len(pairs),
                        raw_flags=None,
                    )
                )
                continue
            d, o, v = np.array(xyz).T
            np.testing.assert_allclose(o / d, v, rtol=1.0e-5)
            for label, use in [
                ("all", d > 0),
                ("120-150", (d >= 120) & (d <= 150)),
            ]:
                valid = [
                    ratio
                    for size, ratio in pairs
                    if label == "all" or 120 <= size <= 150
                ]
                rows.append(
                    dict(
                        run=q[1],
                        temp_c=int(q[2]),
                        bin=label,
                        total=use.sum(),
                        pairs=len(valid),
                        raw_flags=sum(ratio >= 1.4 for ratio in valid),
                        flagged=(v[use] >= 1.4).sum(),
                        skips=skips,
                        median=np.median(v[use]) if use.any() else None,
                    )
                )
    pl.DataFrame(rows).write_csv(out / "sp2_size.csv")


def checks(data):
    """Fixed rule, nearby bins and calibration, then all upper thresholds."""
    tbl = pl.read_csv(data / "mscs.csv")

    def series(t):
        x = t["mscs"].to_numpy()
        y = t["weight"].to_numpy()
        if np.any(np.diff(x) <= 0) or y.min() < 0:
            raise ValueError("Unexpected histogram")
        return x, y / y.sum()

    x0, w0 = series(tbl.filter(pl.col("sample") == "soot"))
    for (key, power, temp), t in tbl.group_by(
        "sample", "power_ma", "temp_c", maintain_order=True
    ):
        x, w = series(t)

        def rate(cut, x=x, w=w):
            return w[x >= cut].sum()

        thresholds = np.unique(np.r_[x0, x, max(x.max(), x0.max()) + 1])
        flags = (x[:, None] >= thresholds).T @ w
        wrong = (x0[:, None] >= thresholds).T @ w0
        allowed = wrong <= 0.05
        possible = flags[allowed].max()
        threshold = thresholds[allowed].min()
        guard = thresholds[wrong > 0.05].max() * 1.1
        robust = rate(np.nextafter(guard / 0.9, np.inf))
        i = np.searchsorted(x, 1.4)
        yield dict(
            sample=key,
            power_ma=power,
            temp_c=temp,
            bins=len(x),
            threshold=rate(1.4),
            low_bin=rate(x[i - 1]),
            high_bin=rate(x[i + 1]),
            scale_min=rate(1.4 / 0.9),
            scale_max=rate(1.4 / 1.1),
            best_at_95=possible,
            optimized_cut=threshold,
            robust=robust,
            max_balanced=0.5 * (1 + max(flags - wrong)),
        )


def paired(data):
    """Keep repeated optical observations separate, sharing the SP2 entry."""
    a = pl.read_csv(data / "sp2_fraction.csv")
    b = (
        pl.read_csv(data / "temperature.csv")
        .select(
            "furnace.d",
            "MAC450_xAvg.d",
            "MAC870_xAvg.d",
            "f_450eBC_xAvg.d",
            "f_870eBC_xAvg.d",
        )
        .drop_nulls()
    )
    return b.join(
        a,
        left_on="furnace.d",
        right_on="SP2_CS10.d",
        how="inner",
        validate="m:1",
    ).sort("furnace.d")


def closure(data):
    """Audit the two different eBC normalizations at fixed temperature."""
    t = paired(data)
    for (temp,), g in t.group_by("furnace.d", maintain_order=True):
        r = g["SP2_f_rBC.d"].unique().item()
        for w in (450, 870):
            obs = g[f"MAC{w}_xAvg.d"].mean()
            saved = g[f"f_{w}eBC_xAvg.d"].mean()
            calculated = obs / (8.0 * 550 / w)
            yield dict(
                temp_c=temp,
                n=g.height,
                wave=w,
                mac=obs,
                rbc=r,
                archived=saved,
                formula=calculated,
                ratio_saved=saved / r if r else None,
                ratio_formula=calculated / r if r else None,
            )


def density(data):
    """Test the numerical density factor without assuming its origin."""
    for i, r in enumerate(
        pl.read_csv(data / "temperature.csv").iter_rows(named=True)
    ):
        for w in [450, 870]:
            mac = r[f"MAC{w}_xAvg.d"]
            if mac is None:
                continue
            stated = mac / (8.0 * 550 / w)
            saved = r[f"f_{w}eBC_xAvg.d"]
            measured = r["density_forFit.d"]
            ratio = saved / stated
            yield dict(
                line=i + 2,
                temp=r["furnace.d"],
                wave=w,
                mac=mac,
                formula=stated,
                archived=saved,
                factor=ratio,
                rho=measured,
                delta=abs(ratio) - measured / 1000 if measured else None,
            )


def run(data, out):
    """Conditional flag rates and mass proxy consistency."""
    pl.DataFrame(list(joint(data))).write_csv(out / "joint.csv")
    pl.DataFrame(list(ideal_soot())).write_csv(out / "ideal_soot.csv")
    pl.DataFrame(list(density(data))).write_csv(out / "normalization.csv")
    pl.DataFrame(list(checks(data))).write_csv(out / "interference.csv")
    pl.DataFrame(list(closure(data))).write_csv(out / "closure.csv")


def joint(data):
    """Check both bands at once, retaining repeated temperatures as rows."""
    table = paired(data)
    for i, (temp, a, b, x, y, r) in enumerate(table.iter_rows()):
        for method, c, d in [
            ("saved", x, y),
            ("formula", a * 450 / 4400, b * 870 / 4400),
        ]:
            yield dict(
                row=i,
                temp_c=temp,
                method=method,
                rbc=r,
                e450=c,
                e870=d,
                aae=np.log(a / b) / np.log(870 / 450),
                e_ratio=c / d,
                ok450=bool(r > 0 and 0.75 * r <= c <= 1.25 * r),
                ok870=bool(r > 0 and 0.75 * r <= d <= 1.25 * r),
                possible=max(c, d) / min(c, d) <= 1.25 / 0.75,
            )


def ideal_soot():
    """Challenge the joint gate with known soot spheres and ideal detection.

    The actual refractory mass is given to the test without error. The
    optical conversion still assumes MAC=8 m²/g at 550 nm and AAE=1.
    """
    from optics import LOW, SOOT, index, shell

    wave = np.array([450.0, 870.0])
    for name, m in [("high", SOOT), ("low", LOW)]:
        for core in [70.0, 100.0, 135.0, 150.0, 200.0, 300.0]:
            mass = 1.8e-21 * np.pi * core**3 / 6
            for outer, material in [
                (core, "bare"),
                (1.5 * core, "clear"),
                (1.5 * core, "absorbing"),
                (2.0 * core, "clear"),
            ]:
                host = index(wave) if material == "absorbing" else 1.49 + 0j
                absorption = shell(outer, wave, (core / outer) ** 3, m, host)[0]
                mac = absorption / mass
                ratios = mac * wave / 4400
                yield dict(
                    index=name,
                    core=core,
                    outer=outer,
                    material=material,
                    mac450=mac[0],
                    mac870=mac[1],
                    ratio450=ratios[0],
                    ratio870=ratios[1],
                    aae=np.log(mac[0] / mac[1]) / np.log(870 / 450),
                    joint=bool(np.all((ratios >= 0.75) & (ratios <= 1.25))),
                )
