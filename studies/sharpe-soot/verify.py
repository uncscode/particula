"""Independently check the reported numbers from the two downloaded ZIPs.

No solver or other study script is imported. A feasible mixture verifies
attainability, whereas the upper bound also requires the analysis stage.
"""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import polars as pl

DATA = (
    Path(__file__).resolve().parents[2]
    / "website/public/study-data/sharpe-soot"
)


def read(folder):
    """Check the ZIPs and keep their simple CSV names distinct."""
    tables = {}
    for name, n in [("source-data", 36), ("figure-data", 145)]:
        with ZipFile(folder / f"{name}.zip") as z:
            if z.testzip() is not None or len(z.namelist()) != n:
                raise ValueError("Study archive is incomplete")
            for member in z.namelist():
                key = Path(member).stem
                if key in tables or member != key + ".csv":
                    raise ValueError("Unexpected member")
                tables[key] = pl.read_csv(
                    z.read(member), infer_schema_length=None
                )
    return tables


def spectra(t):
    """Rebuild aromatic scores from pixel coordinates and the graphite trace."""
    q = []
    for row in t["panels"].iter_rows(named=True):
        p = t["traces"].filter(panel=row["panel"]).sort("x")
        x = row["x278"] + (285.4 - 278) * (row["x320"] - row["x278"]) / 42
        q.append(np.interp(x, p["x"], p["fit"]) / p["fit"][-1])
    values = np.array(q) / q[2]
    np.testing.assert_allclose(values, t["scores"]["score"], atol=1e-12)
    o = t["omissions"].filter(wide=False)
    for group, checks in [("SC", [8, 8, 5]), ("BrC", [15, 1, 0])]:
        flagged = (
            values[t["panels"]["group"].to_numpy() == group] >= 0.35
        ).sum()
        full = o.filter(group=group, drop=0).sort("panel")
        omit = o.filter(group=group, drop=13).sort("panel")
        counts = [
            (omit[k] - full[k] >= 1).sum() for k in ("post_px", "blue_px")
        ]
        np.testing.assert_array_equal([flagged, *counts], checks)
        print(group, "aromatic, omitted peak, visible marks", flagged, *counts)
    np.testing.assert_array_equal(values[-8:] >= 0.35, [False, True] * 4)


def inventory(t):
    """Recompute number of atoms and mass without assuming pixel purity."""
    data = t["rays"]
    np.testing.assert_equal([data.height, data["tag"].sum()], [216, 73])
    jump = data.group_by("tag").agg(pl.col("jump", "o0").sum()).sort("tag")
    signals = jump.select("jump", "o0").to_numpy()
    factors = (
        t["cross_sections"]
        .filter(pl.col("element").is_in(["c", "o"]))
        .sort("element")
        .select("carbon_m2", "oxygen_m2")
        .to_numpy()
    )
    a = t["inventory"].filter(field=93, particle=7).row(0, named=True)
    area = (a["pitch_nm"] * 1e-9) ** 2
    atoms = area * signals @ np.linalg.inv(factors)
    oc = atoms[:, 1] / atoms[:, 0]
    assigned = atoms[1, 0] - atoms[1, 1] / oc[0]
    x = assigned * factors[0, 0] / (signals[1, 0] * area)
    volume = a["a_org_nm3"] + a["a_soot_nm3"]
    soot = 0.2 * signals[1, 0] * area / factors[0, 0] * 12.011 * 1.6605390666e-9
    fraction = soot * 1e6 / (1.8 * volume)
    np.testing.assert_allclose(
        [x, soot, fraction], [0.19850444, 2.27009152, 0.04043884], rtol=1e-6
    )
    print(
        f"Assigned share {x:.6f}, soot {soot:.5f} fg, {fraction:.5%} by volume"
    )


def mixtures(t):
    """Reconstruct three optical witnesses using their number weights."""
    for job, target in [(40, 0.61522806), (42, 0.28260725), (46, 0.89696148)]:
        rows = t["examples"].filter(job=job)
        cols = [f"{k}{w}" for k in "as" for w in (450, 550, 660, 870)]
        total = []
        hist = []
        for group in [True, False]:
            side = rows.filter((pl.col("side") == "assigned") == group)
            wt = side["weight"].to_numpy()
            np.testing.assert_allclose(wt.sum(), 1, atol=1e-8)
            total.append(wt @ side.select(cols).to_numpy())
            hist.append(
                np.bincount(
                    side["offset"].to_numpy() + 5, weights=wt, minlength=11
                )
            )
        if job != 46:
            np.testing.assert_allclose(*hist, atol=1e-8)
        a, b = total
        e = np.abs(a - b) / (a + b)
        if e[: 8 if job == 42 else 4].max() > 0.1000001:
            raise ValueError("Inconsistent witness")
        value = (
            rows.filter(side="local")["weight"].sum()
            if job == 42
            else b[5] / a[5]
        )
        np.testing.assert_allclose(value, target, atol=1e-7)
        print(f"Population {job} reproduces {value:.7f}")


def irregular(t):
    """Reconstruct the four-band and refinement decisions."""
    data = t["dda"].filter(
        shape="carbon", directions=14, layout="middle", pol="rrc"
    )

    def pair(name, step=4, allocation="none"):
        return (
            data.filter(host=name, refine=step, allocation=allocation)
            .sort("wave")
            .select("abs_um2", "sca_um2")
            .to_numpy()
        )

    a = pair("reference", allocation="matched")
    gain = a[:, 0] / pair("reference")[:, 0]
    b = pair("C3_16")
    c = pair("C5_19_b")
    np.testing.assert_allclose(gain[[0, 3]], [1.337, 1.673], atol=0.001)
    np.testing.assert_allclose(
        b[:, 1] / a[:, 1], [0.426, 0.388, 0.374, 0.366], atol=0.001
    )
    e = np.abs(a - c) / (a + c)
    np.testing.assert_allclose(e.max(), 0.08364, atol=1e-5)
    gap = [
        1 - pair("C3_16", h)[-1, 0] / pair("reference", h, "matched")[-1, 0]
        for h in (4, 5, 6)
    ]
    np.testing.assert_array_equal(np.array(gap) > 0.1, [False, True, True])
    print("Mid-layer gains", gain, "870 nm grid differences", gap)
    print("Adjusted alternative, maximum symmetric discrepancy", e.max())


def paths(t):
    """Run the retrieval in reverse and check the held spectral comparison."""
    z = t["path_series"]
    last = complex(z["n"][-1], z["k"][-1])
    scale = z["path_nm"][-1] / z["path_nm"].to_numpy()
    m = np.sqrt(1 / (1 + scale * (last**-2 - 1)))
    np.testing.assert_allclose(m.real, z["n"], rtol=0, atol=0.0025)
    np.testing.assert_allclose(m.imag, z["k"], rtol=0.029)
    s = t["hold_spectrum"].filter(pl.col("wave") < 1000, model="fit")
    e = []
    for k in ["a", "s"]:
        a = s[k].to_numpy()
        b = s["other_" + k].to_numpy()
        e.extend(abs(a - b) / (a + b))
    np.testing.assert_equal(len(e), 32)
    np.testing.assert_allclose(max(e), 0.09223301, atol=1e-7)
    q = t["hold_scan"].filter(
        pl.col("fire").is_between(0.75, 1),
        pl.col("host").is_between(0.75, 1),
        varied=False,
        trace=False,
    )
    counts = [
        q[k].sum() for k in ("pairs", "passing", "pass_all8", "pass_all9")
    ]
    np.testing.assert_array_equal(counts, [5808, 4, 3, 0])
    print("Candidate pairs, surviving four, eight and nine bands", counts)


def discrimination(t):
    """Check size, oxygen and angular contrasts from the tabulations."""
    r = t["size_ranges"]
    for n, kind, expected in [
        (8, "fixed", [760, 99, 435]),
        (8, "same", [836, 110, 465]),
        (8, "free", [8093, 998, 4111]),
        (9, "fixed", [342, 2, 127]),
        (9, "free", [4587, 203, 1816]),
    ]:
        rows = r.filter(varied=True, bands=n, diameters=kind)
        counts = rows.select("overlap", "narrow", "wide").sum().row(0)
        np.testing.assert_array_equal(counts, expected)
    target = t["thickness"].filter(width=0.05, offset=0)
    np.testing.assert_allclose(target["contrast"], 0.796985, atol=1e-6)
    rings = t["rings"].filter(refine=4, wave=450).sort("allocation")
    np.testing.assert_allclose(rings["p90"], [0.316848, 0.319005], atol=1e-6)
    print("Verified the diameter, oxygen and detector ring comparisons")


def classifications(t):
    """Count marker crossings and map sites, keeping denominators distinct."""
    f = t["fig3"]
    labels = f["ratio"].to_numpy() > 0.3
    passed = f["center_si"].to_numpy() > 0.1
    np.testing.assert_equal(
        [
            len(f),
            int(labels.sum()),
            int(passed.sum()),
            int((labels == passed).sum()),
        ],
        [37, 12, 13, 36],
    )
    r = t["flaming"]
    np.testing.assert_equal(
        [len(r), r["eligible"].sum(), r["soot"].sum()], [2299, 1517, 917]
    )
    use = {
        (x, y): v
        for x, y, g, v in r.select(
            "row", "column", "eligible", "soot"
        ).iter_rows()
        if g
    }
    borders = [
        v != use[i + di, j + dj]
        for (i, j), v in use.items()
        for di, dj in [(0, 1), (1, 0)]
        if (i + di, j + dj) in use
    ]
    np.testing.assert_equal([len(borders), sum(borders)], [2809, 1357])
    s = t["peak_curves"].filter(equal=True)
    indices = []
    for case in ["high", "low"]:
        h = s.filter(label=case)
        spec = dict(h.select("energy", "signal").iter_rows())
        a, c, g, j = [spec[x] for x in [285.4, 288.5, 307.0, 320.0]]
        indices.append(g * a * (g - c) / (j * (g + c) * max(spec.values())))
    np.testing.assert_allclose(sorted(indices), [0.086127, 0.113873], atol=1e-6)
    print("Verified Figure 3, Figure 4B, neighboring sites and normalization")


def absorption(t):
    """Verify the phase boundary and the independent bare material test."""
    p = t["projection"].filter(
        diameter=200,
        f=0.1,
        q=2.0,
        mode="core",
        soot=9,
        organic=31,
        width=35.0,
        tau=0.5,
        offset=0.0,
        scale="peak",
        minimum=0.05,
    )
    np.testing.assert_equal(p.select("eligible", "positive").rows(), [(29, 0)])
    np.testing.assert_allclose(p["max_si"], 0.081703, atol=1e-6)
    a = (
        t["phase_power"]
        .filter(diameter=200, f=0.1, optics="central", mode="core")
        .sort("wave")
    )
    np.testing.assert_allclose(a["soot_um2"] / a["abs_um2"], a["share"])
    r = a.filter(pl.col("wave").is_in([450, 870]))
    np.testing.assert_allclose(r["relative"], [2.116, 2.560], atol=0.001)
    w = t["witnesses"]
    one = w.filter(model="base").sort("wave")
    two = w.filter(model="third").sort("wave")
    np.testing.assert_array_equal(one["wave"], np.arange(450, 871))
    for key, limit in [("total_abs", 0.0136), ("total_sca", 0.0103)]:
        if abs(two[key] / one[key] - 1).max() > limit:
            raise ValueError(key)
    if min(one["share"]) < 0.60 or max(two["share"]) > 0.46:
        raise ValueError("Optical models do not reverse the decision")
    c = t["cluster_result"].filter(width=12, order=26, coated=True)
    for model, sign in [("base", 1), ("third", -1)]:
        mask = c.filter(model=model)
        if len(mask) != 6 or ((mask["share"] - 0.5) * sign).min() <= 0:
            raise ValueError("Irregular cores")
    m = two.filter(wave=532).row(0, named=True)
    z = complex(m["core_n"], m["core_k"]) ** 2 - 1
    upper = (2 / 9) * 0.63**3 * abs(z) ** 2 / z.imag
    np.testing.assert_allclose(upper, 0.09128, atol=1e-5)
    q = t["charge"].filter(model="third", x=0.63, q2=0.05, mass_gsd=1.3)
    np.testing.assert_allclose(
        q["bound"],
        upper * (0.95 + 0.8) / (0.95 + 0.2) * np.exp(np.log(1.3) ** 2),
    )
    print("Verified missed core, spectral overlap, aggregates and bare bound")


def materials_and_depth(t):
    """Separate prescribed and fitted materials and compare matched loads."""
    fixed = t["prior_indices"].filter(first=450, last=870)
    coating = fixed.filter(pl.col("max_share") < 0.5)
    np.testing.assert_equal((len(fixed), len(coating)), (36, 12))
    gap = coating.select("abs_error", "sca_error").to_numpy().max(axis=1)
    np.testing.assert_allclose(gap.min(), 0.27409, atol=1e-5)
    fits = t["fitted_indices"].filter(
        pl.col("dc").round(2) == 92.83, limit=0.5, tolerance=0.05
    )
    np.testing.assert_equal(
        fits.select("rooted", "intact").rows(), [(3016, 380)]
    )

    grid = t["relief_summary"].filter(wave=450, refine=2, order=14)
    for key, raw, load, gain in [
        ("standard", t["relief_initial"], 2, 0.0673),
        ("light", t["relief_controls"].filter(control="light"), 1, 0.0940),
    ]:
        pair = grid.filter(control=key)
        means = []
        for layout in ("middle", "split"):
            rays = raw.filter(pl.col("id") < 14, wave=450, layout=layout)
            np.testing.assert_equal(
                rays["soot_voxels"].to_numpy(), 917 * 8 * load
            )
            # The stored half-sphere folds reflected directions into +z.
            weights = np.where(rays["id"] < 6, 1 / 15, 3 / 40)
            weights *= np.where(rays["dz"] == 0, 1, 2)
            np.testing.assert_allclose(weights.sum(), 1)
            means.append(weights @ rays["abs_um2"].to_numpy())
            row = pair.filter(layout=layout)
            np.testing.assert_allclose(row["mean"].item(), means[-1])
            np.testing.assert_allclose(
                row["volume_share"].item(), 0.172 * load, atol=0.0005
            )
        np.testing.assert_allclose(means[1] / means[0] - 1, gain, atol=0.00005)
    print("Verified material choices and depth contrasts at both loadings")


def challenges(t):
    """Reconstruct cutoff ties, repeat agreement and optical ambiguities."""
    from scipy.stats import hypergeom

    s = (
        t["paper_scores"]
        .filter(method="fit", offset=0.0, loss=0.0)
        .filter(pl.col("panel") <= 37)
    )
    core = t["crossover"].filter(fraction=0.1).row(0, named=True)
    for key in ("peak", "four", "jump"):
        v = s[key].to_numpy()
        order = np.unique(v)
        split = (order[1:] + order[:-1]) / 2
        n = np.sum(
            (v[:, None] > split) != s["r_high"].to_numpy()[:, None], axis=0
        )
        a = [
            k.filter(target="area", scale=key)["mid"].to_list()
            for k in [t["recalibrate"], t["tied"]]
        ]
        np.testing.assert_allclose(np.sort(a[0] + a[1]), split[n == n.min()])
        if key == "peak" and not split[n.argmin()] < core["peak2"] < 0.1:
            raise ValueError("Cutoff leverage")
    a = t["pairs"].filter(scale="peak")
    np.testing.assert_equal([len(a), (a["positive"] == 0).sum()], [192, 106])
    p = hypergeom(1517, 917, 917)
    if not p.sf(570) < 0.05 < p.sf(569):
        raise ValueError("Repeat threshold")
    np.testing.assert_equal(
        t["registered"].filter(dx=0, dy=0, strata=True)["critical"][0], 839
    )
    r = t["shared"]
    vals = r.select(
        "coated_a", "coated_s", "bare_a", "bare_s", "control_a", "control_s"
    ).to_numpy()
    np.testing.assert_allclose(
        np.max(abs((vals - 1) / (vals + 1))), 0.04533186, atol=1e-7
    )
    if r["q1"].max() >= 0.5 or r["q0"].min() <= 0.6:
        raise ValueError("Dispersive rival")
    paired = t["paired_optics"].filter(valid=True, cap=0.5, gain=0.05)
    if not (
        paired.filter(mode="color")["score"].min()
        < 1
        < paired.filter(mode="paired")["score"].min()
    ):
        raise ValueError("Paired test")
    for wave, delta in [(450, 0.02804818), (870, 0.14252134)]:
        h = t["enhancement"].filter(valid=True, cap=0.4999, gain=0.1, wave=wave)
        ratio = (h["enhancement"] / h["share"] / h["reference"]).to_numpy()
        np.testing.assert_allclose(
            np.maximum(ratio, 1 / ratio).min(), 1 + delta, atol=1e-7
        )
        if h["share"].max() > 0.499901 or h["error"].max() > 0.050001:
            raise ValueError("Unusable fit")
    print("Verified tied cutoffs, repeat target, rival and paired challenge")


def main():
    """Run every check without network access or model re-execution."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DATA)
    tables = read(p.parse_args().data)
    for check in [
        spectra,
        inventory,
        irregular,
        mixtures,
        paths,
        discrimination,
        classifications,
        absorption,
        materials_and_depth,
        challenges,
    ]:
        check(tables)
    print("Verified", len(tables), "tables and headline comparisons")


if __name__ == "__main__":
    main()
