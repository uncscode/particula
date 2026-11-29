"""Compare polarimetric slow and fast echo components at fixed height, Hyytiälä."""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

WINDOWS = {
    "pre": (900, 910),
    "onset": (915, 930),
    "peak": (950, 960),
    "decline": (1000, 1010),
    "end": (1010, 1020),
}
SLOW_SETTINGS = {
    "reference": (-22, 2, 3, (-0.5, 1.5)),
    "loose": (-24, 2, 2, (-0.5, 1.5)),
    "strict": (-20, 2, 4, (-0.5, 1.5)),
    "wider": (-22, 2, 3, (-1.0, 2.0)),
    "noise1": (-22, 1, 3, (-0.5, 1.5)),
    "noise4": (-22, 4, 3, (-0.5, 1.5)),
}
FAST_SETTINGS = {"6to9": (6, 9), "5to9": (5, 9), "4to8": (4, 8), "2to6": (2, 6)}
HEIGHTS = (256, 358, 383, 409, 434, 460, 511, 613)


def write(path, rows):
    with path.open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_detector(path):
    spec = importlib.util.spec_from_file_location("pfeifer_slow_echo", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.compute


def ratio(numerator, denominator):
    return float(np.nansum(numerator) / np.nansum(denominator))


def db(numerator, denominator):
    x = ratio(numerator, denominator)
    return float(10 * np.log10(x)) if x > 0 else -np.inf


def build(specdir, out):
    d = dict(np.load(specdir / "minute-spectra.npz"))
    detector = load_detector(specdir / "slow_echo.py")
    minutes = d["minute"]
    z = d["height_m"]
    w = d["downspeed_m_s"]
    gates = [int(np.argmin(abs(z - h))) for h in HEIGHTS]
    summaries = []
    profiles = []
    matches = []
    for sname, args in SLOW_SETTINGS.items():
        fields = detector(d, *args, fields=True)
        if sname == "reference":
            baseline = np.load(specdir / "slow-echo-fields.npz")
            np.testing.assert_array_equal(fields["detected"], baseline["detected"])
            np.testing.assert_allclose(fields["excess_h"], baseline["excess_h"])
        sv = (w >= args[-1][0]) & (w <= args[-1][1])
        slowv = d["vv"][:, :, sv].sum(axis=-1, dtype=float)
        slowh = d["hh"][:, :, sv].sum(axis=-1, dtype=float)
        for fname, (bottom, top) in FAST_SETTINGS.items():
            inband = (w >= bottom) & (w <= top)
            fastv = d["vv"][:, :, inband].sum(axis=2, dtype=float)
            fasth = d["hh"][:, :, inband].sum(axis=2, dtype=float)
            noise = d["noise_v"] * sum(inband)
            for j in gates:
                for label, (m0, m1) in WINDOWS.items():
                    ids = (minutes >= m0) & (minutes < m1)
                    common = ids & fields["available"][:, j]
                    slow = fields["excess_h"][common, j]
                    co = fastv[common, j]
                    cross = fasth[common, j]
                    summaries.append(
                        dict(
                            slow_detector=sname,
                            fast_window_m_s=fname,
                            gate_m=z[j],
                            window=label,
                            start_min_utc=m0,
                            end_min_utc=m1,
                            minute_count=int(common.sum()),
                            detected=int(fields["detected"][common, j].sum()),
                            fast_co_rel_noise_db=db(co, noise[common, j]),
                            fast_mean_co=co.mean(),
                            slow_mean_excess_h=slow.mean(),
                            slow_excess_per_fast_co_db=db(slow, co),
                            slow_excess_per_fast_cross_db=db(slow, cross),
                            raw_slow_excess_per_fast_co_db=db(
                                fields["raw_excess_h"][common, j], co
                            ),
                            slow_co_per_fast_co_db=db(slowv[common, j], co),
                            slow_ldr_db=db(slowh[common, j], slowv[common, j]),
                            fast_ldr_db=db(cross, co),
                        )
                    )
                if sname == "reference" and fname == "6to9":
                    for idx, m in enumerate(minutes):
                        profiles.append(
                            dict(
                                minute_utc=m,
                                gate_m=z[j],
                                slow_present=int(fields["detected"][idx, j]),
                                slow_excess_h=fields["excess_h"][idx, j],
                                slow_unmasked_excess_h=fields["raw_excess_h"][idx, j],
                                slow_co=slowv[idx, j],
                                fast_co=fastv[idx, j],
                                fast_cross=fasth[idx, j],
                                fast_co_noise=noise[idx, j],
                            )
                        )
                if (
                    sname in ("reference", "loose", "strict")
                    and fname in ("6to9", "4to8")
                    and round(z[j]) in (383, 409, 434)
                ):
                    with np.errstate(divide="ignore", invalid="ignore"):
                        intensity = 10 * np.log10(fastv[:, j])
                        ldr = 10 * np.log10(fasth[:, j] / fastv[:, j])
                    # Match ten peak minutes with as many unique minutes outside the
                    # burst as possible, requiring similar fast echo power and LDR.
                    for target in ("pre", "onset", "decline", "end"):
                        peak = np.flatnonzero((minutes >= 950) & (minutes < 960))
                        m0, m1 = WINDOWS[target]
                        ref = np.flatnonzero((minutes >= m0) & (minutes < m1))
                        for tol in (1, 2, 3):
                            delta = np.abs(intensity[peak, None] - intensity[ref])
                            shape = np.abs(ldr[peak, None] - ldr[ref])
                            valid = (delta <= tol) & (shape <= 2)
                            cost = np.where(valid, delta + 0.5 * shape, 1e4)
                            ii, kk = linear_sum_assignment(cost)
                            ok = valid[ii, kk]
                            pi, ri = peak[ii[ok]], ref[kk[ok]]
                            row = dict(
                                detector=sname,
                                fast_window=fname,
                                gate_m=z[j],
                                peak_vs=target,
                                fast_power_caliper_db=tol,
                                fast_ldr_caliper_db=2,
                                pair_count=len(pi),
                            )
                            for tag, ix in [("peak", pi), ("comparison", ri)]:
                                row[tag + "_minutes"] = " ".join(map(str, minutes[ix]))
                                row[tag + "_slow_detected"] = int(
                                    fields["detected"][ix, j].sum()
                                )
                                row[tag + "_slow_per_fast_db"] = (
                                    db(fields["excess_h"][ix, j], fastv[ix, j])
                                    if ix.size
                                    else np.nan
                                )
                                row[tag + "_raw_slow_per_fast_db"] = (
                                    db(fields["raw_excess_h"][ix, j], fastv[ix, j])
                                    if ix.size
                                    else np.nan
                                )
                            matches.append(row)
    write(out / "column-phases.csv", summaries)
    write(out / "column-minutes.csv", profiles)
    write(out / "column-matched-fast.csv", matches)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("spectra", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    build(a.spectra, a.output)
