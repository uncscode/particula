# %%
"""Sulfate inventories and activation at fixed counter supersaturation.

Example: python study.py pilot --out results
Concentrations refer to standard air volume. Diameter and cube-volume units
in the threshold kernel are nm and nm³ (common pi/6 omitted).
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr
import warp as wp
import particula as par
from particula.particles.properties.activity_module import get_kappa_activity
from particula.particles.properties.kelvin_effect_module import (
    get_kelvin_radius,
    get_kelvin_term,
)

MODES = {
    "10July": np.array([[320.5, 61, 2.03], [24, 360, 1.32], [27.2, 563, 1.91]]),
    "next": np.array([[322.1, 61, 2.03], [28, 336, 1.52], [18.1, 590, 2.01]]),
    "11July": np.array([[200.4, 60, 1.55], [122.8, 119, 1.89], [42.6, 287, 2.57]]),
}
ERROR = np.array([[18.3, 4, 0.04], [5.3, 13, 0.06], [4.2, 56, 0.13]])
# Rounded boundaries on Figure 4.1.10a, renormalized to one.
CLASS = np.array([[0.08, 0.15, 0.26, 0.51], [0.14, 0.135, 0.485, 0.24]])
BOUNDS = np.array([10.0, 50.0, 150.0, 500.0, 1000.0, 3000.0])
OBS = {"10July": (160.1, 12.3), "next": (149.9, 11.3), "11July": (171.0, 11.5)}


def curvature(temp):
    """Diameter Kelvin coefficient in nm, IAPWS pure water surface tension."""
    tau = 1 - temp / 647.096
    sigma = 0.2358 * tau**1.256 * (1 - 0.625 * tau)
    return 2e9 * get_kelvin_radius(sigma, 1000.0, 0.01801528, temp)


def integral(edges, modes):
    cdf = ndtr(np.log(edges[:, None] / modes[:, 1]) / np.log(modes[:, 2]))
    return np.diff(cdf, axis=0) @ modes[:, 0]


def stage_grid(n, bounds=BOUNDS):
    # n bins per diameter decade, plus the exact microscopy edges
    return np.unique(
        np.concatenate(
            [
                np.geomspace(lo, hi, 1 + int(np.ceil(n * np.log10(hi / lo))))
                for lo, hi in zip(bounds[:-1], bounds[1:])
            ]
        )
    )


def population(n, modes, fractions, salt, sort_strength, coarse, size_scale=1.0):
    bounds = BOUNDS.copy()
    bounds[1:4] *= size_scale
    edges = stage_grid(n, bounds)
    d = np.sqrt(edges[1:] * edges[:-1])
    stage = np.searchsorted(bounds[1:-1], d)
    count = integral(edges, modes)
    # Independent size and class is sort=0. Positive sorting concentrates
    # sulfate-rich classes at smaller sizes within each microscopy stage.
    weights = np.zeros((d.size, 4))
    for j in range(5):
        sel = stage == j
        f = (
            fractions[0 if j < 2 else 1]
            if j < 3
            else np.array([1 - coarse, 0, 0, coarse])
            if j == 3
            else np.array([1, 0, 0, 0])
        )
        raw = count[sel]
        ends = np.cumsum(raw)
        pool = f * ends[-1]
        starts = ends - raw
        ranked = np.zeros((len(raw), 4))
        start = 0.0
        for k in [3, 2, 1, 0] if sort_strength >= 0 else [0, 1, 2, 3]:
            end = start + pool[k]
            ranked[:, k] = np.maximum(
                0.0, np.minimum(ends, end) - np.maximum(starts, start)
            )
            start = end
        weights[sel] = (1 - abs(sort_strength)) * raw[:, None] * f + abs(
            sort_strength
        ) * ranked
    frac = np.tile(salt, (len(d), 1))
    frac[stage >= 3] = [0, 0, 0, 1]
    return tuple(
        x.flatten()
        for x in (
            np.broadcast_to(d[:, None], weights.shape),
            weights,
            frac,
            np.broadcast_to(stage[:, None], weights.shape),
        )
    )


@wp.func
def required_at(
    w: wp.float64,
    c: wp.float64,
    kr: wp.float64,
    ks: wp.float64,
    a: wp.float64,
    ratio: wp.float64,
):
    h = wp.exp(a / w) / ratio - wp.float64(1.0)
    return ((w * w * w - c) * h - kr * c) / (ks + h)


@wp.kernel
def require(
    c: wp.array(dtype=wp.float64),
    kr: wp.float64,
    ks: wp.float64,
    a: wp.float64,
    ratio: wp.float64,
    out: wp.array(dtype=wp.float64),
):
    # For every possible wet diameter the inequality Seq<=S supplies a
    # lower bound on salt. Maximize that bound between core and Kelvin limits.
    i = wp.tid()
    hi = a / wp.log(ratio)
    lo = wp.max(wp.float64(0.1), wp.pow(c[i], wp.float64(1.0 / 3.0)))
    best = wp.float64(0.0)
    if lo < hi:
        for j in range(54):
            u = lo + (hi - lo) / wp.float64(3.0)
            v = hi - (hi - lo) / wp.float64(3.0)
            if required_at(u, c[i], kr, ks, a, ratio) < required_at(
                v, c[i], kr, ks, a, ratio
            ):
                lo = u
            else:
                hi = v
        best = wp.max(
            wp.float64(0.0),
            required_at((hi + lo) / wp.float64(2.0), c[i], kr, ks, a, ratio),
        )
    out[i] = best


def thresholds(core, kr, ks, a, ss, device):
    src = wp.array(np.ascontiguousarray(core), dtype=wp.float64, device=device)
    dst = wp.empty_like(src)
    wp.launch(
        require, dim=len(core), inputs=[src, kr, ks, a, 1 + ss, dst], device=device
    )
    return dst.numpy()


def native_peak(core, salt, kr, ks, a):
    dry = (core + salt) ** (1 / 3)

    def eq(w):
        volumes = np.array([max(0.0, w**3 - core - salt), salt, core])
        densities = np.array([1000.0, 1770.0, 2600.0])
        act = get_kappa_activity(
            volumes * densities,
            np.array([0.0, ks, kr]),
            densities,
            np.array([0.01801528, 0.13214, 0.1]),
            0,
        )[0]
        return act * float(get_kelvin_term(0.5 * w * 1e-9, 0.5 * a * 1e-9))

    fit = minimize_scalar(
        lambda w: -eq(w),
        bounds=(dry * 1.000000001, max(100000.0, dry * 500)),
        method="bounded",
    )
    return -fit.fun - 1.0


def reserve(n, salt, need, active, groups, f, margin):
    # Split a boundary bin by number if the available salt cannot protect
    # all active members. All components on both subpopulations remain <=
    # their original inventory. No transfer of material between grains.
    target = np.where(active, np.minimum(salt, need * margin), 0.0)
    chosen = np.zeros(len(n))
    unchosen = np.zeros(len(n))
    share = np.ones(len(n))
    for g in np.unique(groups):
        ix = np.where(groups == g)[0]
        budget = (1 - f) * np.dot(n[ix], salt[ix])
        cost = np.dot(n[ix], target[ix])
        if cost <= budget:
            extra = np.dot(n[ix], salt[ix] - target[ix])
            ratio = (budget - cost) / extra if extra > 0 else 0.0
            chosen[ix] = target[ix] + np.clip(ratio, 0, 1) * (salt[ix] - target[ix])
        else:
            order = ix[np.argsort(target[ix], kind="stable")]
            costs = n[order] * target[order]
            consumed = np.cumsum(costs) - costs
            share[order] = np.clip(
                np.divide(
                    budget - consumed, costs, out=np.ones_like(costs), where=costs > 0
                ),
                0,
                1,
            )
            chosen[order] = target[order]
    return share, chosen, unchosen


def simulate(cfg, nbin, device, specs, detailed=False):
    flight = cfg.get("flight", "10July")
    modes = cfg.get("modes", MODES[flight])
    classes = cfg.get("classes", CLASS)
    kr = cfg.get("kr", 0.02)
    ks = cfg.get("ks", 0.61)
    d, n, v, stage = population(
        nbin,
        modes,
        classes,
        cfg.get("salt", [0.05, 0.45, 0.85, 1.0]),
        cfg.get("sort", 0.6),
        cfg.get("coarse", 0.06),
        cfg.get("scale", 1.0),
    )
    core = (1 - v) * d**3
    salt = v * d**3
    a = curvature(cfg.get("temp", 312.0))
    ss = cfg.get("ss", 0.002)
    need = thresholds(core, kr, ks, a, ss, device)

    # Round-off only at the analytically allocated threshold.
    def response(s, threshold):
        return ((s >= threshold * (1 - 1e-11)) & (core + s > 0)).astype(float)

    active = response(salt, need)
    baseline = n @ active
    vol = np.pi / 6 * 1e-9
    rows = []
    prof = []
    extra = {}
    if detailed:
        for value in [0.001, 0.0015, 0.0019, 0.002, 0.0021, 0.0025, 0.003, 0.004]:
            extra[value] = thresholds(core, kr, ks, a, value, device)
    for name, f, margin in specs:
        if name == "uniform":
            mix = (np.ones_like(n), (1 - f) * salt, np.zeros_like(n))
        elif name == "whole_salt":
            mix = (np.full_like(n, 1 - f), salt, np.zeros_like(n))
        else:
            groups = {
                "global": np.zeros_like(stage),
                "stage": stage,
                "quarter_octave": np.floor(4 * np.log2(d / 50)),
                "size": np.repeat(np.arange(len(d) // 4), 4),
            }[name]
            mix = reserve(n, salt, need, active.astype(bool), groups, f, margin)
        share, s1, s2 = mix

        def count(threshold):
            return share * response(s1, threshold) + (1 - share) * response(
                s2, threshold
            )

        after = count(need)
        retained = n @ (share * s1 + (1 - share) * s2)
        assert abs(retained - (1 - f) * (n @ salt)) < 1e-7 * max(1, n @ salt)
        assert np.all(s1 >= 0) and np.all(s1 <= salt * (1 + 1e-10) + 1e-9)
        assert np.all(after <= active + 1e-12)
        rows.append(
            dict(
                flight=flight,
                case=cfg.get("id", "nominal"),
                policy=name,
                fossil=f,
                reserve_margin=margin,
                grid=nbin,
                initial=baseline,
                retained=n @ after,
                loss=n @ (active - after),
                salt_volume=n @ salt * vol,
                remaining_volume=retained * vol,
                initial_sub150=n @ ((d < 150) * active),
                initial_above500=n @ ((d >= 500) * active),
                checks_within=abs(baseline - OBS[flight][0]) <= OBS[flight][1],
                min_fulfil_salt=n
                @ np.where(active, np.minimum(salt, need * margin), 0)
                * vol,
                kernel_points=len(n) * (1 + len(extra)),
            )
        )
        if detailed:
            for s, th in extra.items():
                prof.append(
                    dict(
                        flight=flight,
                        policy=name,
                        fossil=f,
                        reserve_margin=margin,
                        ss_pct=s * 100,
                        before=n @ response(salt, th),
                        after=n @ count(th),
                    )
                )
            for low, high in [
                (10, 50),
                (50, 70),
                (70, 90),
                (90, 110),
                (110, 150),
                (150, 300),
                (300, 500),
                (500, 3000),
            ]:
                b = (d >= low) & (d < high)
                orig = n[b] @ salt[b]
                remain = n[b] @ (share * s1 + (1 - share) * s2)[b]
                prof.append(
                    dict(
                        flight=flight,
                        policy=name,
                        fossil=f,
                        reserve_margin=margin,
                        low_nm=low,
                        high_nm=high,
                        before=n[b] @ active[b],
                        after=n[b] @ after[b],
                        fossil_in_bin=1 - remain / orig if orig else np.nan,
                    )
                )
    return rows, prof


def ref(out):
    m = MODES["10July"]
    exact = lambda d: integral(np.array([d, 3000]), m)[0]
    vol = 0.0
    for num, cmd, gsd in m:
        sd = np.log(gsd)
        z = (np.log(np.array([150, 500]) / cmd) - 3 * sd**2) / sd
        vol += (
            num * np.pi / 6 * 1e-9 * cmd**3 * np.exp(4.5 * sd**2) * np.diff(ndtr(z))[0]
        )
    a = curvature(312.0)
    result = dict(
        above82=exact(82),
        effective_nm=brentq(lambda d: exact(d) - 160.1, 50, 100),
        total_stage_volume=vol,
        kappa_at82=brentq(
            lambda k: native_peak(0.0, 82**3, 0.02, k, a) - 0.002, 0.1, 1
        ),
        pure_sulfate_nm=brentq(
            lambda d: native_peak(0.0, d**3, 0.02, 0.61, a) - 0.002, 50, 100
        ),
        paper_product=160.1 * 0.60 * 0.62,
    )
    (out / "reference.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["pilot", "full"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    wp.init()
    device = wp.get_device(args.device)
    reference = ref(out)
    # Native CPU critical peak must pass through target for each positive GPU reserve.
    cores = np.array([0.0, 20.0**3, 50.0**3, 80.0**3, 150.0**3, 210.0**3, 350.0**3])
    need = thresholds(cores, 0.02, 0.61, curvature(312.0), 0.002, device)
    parity = [
        native_peak(c, s, 0.02, 0.61, curvature(312.0)) for c, s in zip(cores, need)
    ]
    assert all(
        abs(y - 0.002) < 1e-8 if s > 0 else y <= 0.002 for y, s in zip(parity, need)
    )
    allrows = []
    diag = []
    threshold_points = len(cores)
    boxes = 0

    def run(cfg, n, specs, detail=False):
        nonlocal threshold_points, boxes
        r, q = simulate(cfg, n, device, specs, detail)
        threshold_points += r[0]["kernel_points"]
        boxes += 1
        allrows.extend(r)
        diag.extend(q)

    policies = ["whole_salt", "uniform", "global", "stage", "quarter_octave", "size"]
    nominal = [(policy, 0.62, 1.1) for policy in policies]
    if args.mode == "pilot":
        run({}, 200, nominal, True)
    else:
        for flight in MODES:
            run({"flight": flight}, 1600, nominal, True)
        for n in [200, 400, 800, 3200]:
            run({}, n, nominal)
        for f in [0.35, 0.49, 0.55, 0.62, 0.69, 0.75, 0.85, 0.9, 0.95]:
            for margin in [1.0, 1.1, 1.3]:
                run({"id": "source_challenge"}, 800, [(t, f, margin) for t in policies])
        rng = np.random.default_rng(20261209)
        for i in range(384):
            # Designed ranges, sampled independently. These are sensitivity
            # cases, not a posterior sample from the flight retrieval.
            cfg = {
                "id": f"design{i:03}",
                "modes": MODES["10July"] + rng.uniform(-1, 1, (3, 3)) * ERROR,
                "classes": np.array(
                    [
                        rng.dirichlet(frac * cnt + 0.5)
                        for frac, cnt in zip(CLASS, [55, 172])
                    ]
                ),
                "salt": [
                    rng.uniform(0.0, 0.1),
                    rng.uniform(0.1, 0.7),
                    rng.uniform(0.7, 1.0),
                    1.0,
                ],
                "scale": rng.uniform(0.9, 1.1),
                "sort": rng.uniform(-0.5, 1),
                "coarse": rng.uniform(0.02, 0.10),
                "temp": rng.uniform(309, 315),
                "kr": rng.uniform(0.01, 0.05),
                "ks": rng.uniform(0.53, 0.67),
                "ss": rng.uniform(0.0019, 0.0021),
            }
            f = rng.uniform(0.49, 0.75)
            run(cfg, 400, [(t, f, 1.1) for t in policies])
    pd.DataFrame(allrows).to_csv(out / "cases.csv", index=False, float_format="%.10g")
    pd.DataFrame(diag).to_csv(
        out / "diagnostics.csv", index=False, float_format="%.10g"
    )
    meta = dict(
        mode=args.mode,
        device=device.name,
        backend=str(device),
        boxes=boxes,
        allocation_cases=len(allrows),
        threshold_evaluations=threshold_points,
        peak_cpu_ss_pct=(np.array(parity) * 100).tolist(),
        required_salt_d3_nm3=need.tolist(),
        elapsed_s=time.monotonic() - start,
        python=platform.python_version(),
        particula=par.__version__,
        particula_path=str(Path(par.__file__).resolve()),
        warp=wp.__version__,
        scipy=scipy.__version__,
        numpy=np.__version__,
    )
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(reference, meta)


if __name__ == "__main__":
    main()
