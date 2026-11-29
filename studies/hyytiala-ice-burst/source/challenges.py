# %% Tipping points and size/sampling challenges
import argparse
from pathlib import Path

import numpy as np
from study import HERE, camera, cases, cpu_one, events, quantiles, totals, write_rows

from particula.particles.properties.number_spectrum import get_rebinned_number_spectrum


def size_proxy(ev, src, dest):
    # Integrate particle number per bin at each arrival, weighted by whether
    # its trajectory reaches the selected source interval. Use Particula to
    # aggregate number densities at native bin edges before flux reporting.
    counts, speed, dia = camera()
    raw = np.load(HERE / "camera.npz")
    e = np.r_[raw["left"][1:], raw["right"][-1]].astype(float)
    cuts = np.array(
        [e[0], e[np.argmin(abs(e - 0.0005))], e[np.argmin(abs(e - 0.001))], e[-1]]
    )
    t, k, v, f, d = ev
    rows = []
    for frame, ages in [("arrival", t), ("source", src)]:
        for phase, lo in enumerate([0, 60]):
            for kind, name in enumerate(["hemisphere", "sip"]):
                keep = (k == kind) & (ages >= lo) & (ages < lo + 60)
                i = t[keep].astype(int)
                j = np.searchsorted(dia, d[keep])
                n = np.zeros_like(counts[name])
                n[i, j] = counts[name][i, j]
                integrated = get_rebinned_number_spectrum(
                    n[:, 1:], e, cuts
                ).bin_number_density
                # Exact aggregation: m^-3, then bin's number-weighted speed
                # (the single factor 1/2 applies only to hemisphere pairs).
                for g, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
                    group = keep & (d >= a) & (d < b)
                    number = integrated[:, g].sum()
                    np.testing.assert_allclose(
                        number, np.sum(f[group] / v[group]), rtol=1e-12
                    )
                    flux = f[group].sum() / 60
                    rows.append(
                        dict(
                            frame=frame,
                            phase=phase + 2,
                            population=name,
                            low_mm=a * 1000,
                            high_mm=b * 1000,
                            mean_number=number / 60,
                            weighted_speed=f[group].sum() / number,
                            flux=flux,
                            flux_fraction=f[group].sum() / f[keep].sum(),
                        )
                    )
    write_rows(dest / "size-proxy.csv", rows)


def class_stress(ev, src, dest):
    t, k, v, f, d = ev

    # Coherent 10-min arrival-block multiplicative errors. For extrema on
    # late/early totals within each class use exact fractional programming.
    def perblock(j, lo):
        ok = (k == j) & (src >= lo) & (src < lo + 60)
        return np.bincount((t[ok] // 10).astype(int), weights=f[ok], minlength=21)

    def extreme(late, early, delta, sign):
        r = late.sum() / early.sum()
        for _ in range(60):
            weight = 1 + delta * sign * np.sign(late - r * early)
            updated = (weight @ late) / (weight @ early)
            if abs(r - updated) < 1e-13:
                break
            r = updated
        return updated

    rows = []
    for hdelta in [0.0, 0.1, 0.2, 0.3]:
        for sdelta in [0.0, 0.05, 0.1]:
            s0, s1 = perblock(1, 0), perblock(1, 60)
            h0, h1 = perblock(0, 0), perblock(0, 60)
            lo = extreme(s1, s0, sdelta, -1) / extreme(h1, h0, hdelta, 1)
            hi = extreme(s1, s0, sdelta, 1) / extreme(h1, h0, hdelta, -1)
            rows.append(
                dict(
                    hemisphere_fraction=hdelta,
                    crystal_fraction=sdelta,
                    min_late_over_early=lo,
                    max_late_over_early=hi,
                )
            )
    write_rows(dest / "classification-stress.csv", rows)


def finish(dest):
    ev = events()
    c = cases(True)[-1]
    src, hits = cpu_one(c, ev)
    size_proxy(ev, src, dest)
    class_stress(ev, src, dest)
    t, k, v, f, d = ev
    rows = []
    for track in ["low_m", "central_m", "high_m"]:
        for depth in [0.5, 1.0]:
            lo, hi = 0.0, 30.0
            for _ in range(14):
                lag = (lo + hi) / 2
                cfg = c | dict(track=track, depth=depth, delay=lag)
                s, h = cpu_one(cfg, ev)
                ratio = totals(cfg, ev, s, h)["late_over_early"]
                if ratio > 1:
                    lo = lag
                else:
                    hi = lag
            rows.append(
                dict(
                    track=track,
                    depth=depth,
                    delay_bracket_lo_min=lo,
                    delay_bracket_hi_min=hi,
                    ratio_last_eval=ratio,
                )
            )
    write_rows(dest / "tipping.csv", rows)
    # Supplement reports the leading edge near 700 m at ~15:10 and near
    # ground at ~15:25. Compare both arrival-minute and radar-lowest-gate conventions.
    rows = []
    for name, j in [("sip", 1), ("hemisphere", 0)]:
        mask = (k == j) & (t >= 50) & (t < 60)
        for distance in [700.0, 700.0 - 102.2]:
            lag = distance / (60 * v[mask])
            q = quantiles(lag, f[mask], [0.1, 0.5, 0.9])
            rows.append(
                dict(
                    population=name,
                    fall_distance_m=distance,
                    q10_min=q[0],
                    median_min=q[1],
                    q90_min=q[2],
                    flux_fraction_within_15min=f[mask][lag <= 15].sum() / f[mask].sum(),
                )
            )
    write_rows(dest / "onset-transit.csv", rows)
    rows = []
    for j, name in enumerate(["hemisphere", "sip"]):
        m = k == j
        for a, b in [(0, 60), (60, 120), (120, 150)]:
            select = m & (src >= a) & (src < b)
            tr = t[select] - src[select]
            qs = quantiles(tr, f[select], [0.1, 0.5, 0.9])
            rows.append(
                dict(
                    population=name,
                    source_start=a,
                    source_end=b,
                    q10_min=qs[0],
                    median_min=qs[1],
                    q90_min=qs[2],
                    mean_flux=f[select].sum() / (b - a),
                    fraction_multiroot=f[select & (hits > 1)].sum() / f[select].sum(),
                )
            )
        np.testing.assert_allclose(
            f[m].sum(),
            f[m & np.isfinite(src)].sum() + f[m & ~np.isfinite(src)].sum(),
            rtol=1e-12,
        )
    write_rows(dest / "travel-times.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dest", type=Path, default=HERE)
    finish(p.parse_args().dest)
