"""Recompute the Xiong figure inputs from workbook extracts and the stated physical models."""

import argparse
import os
from pathlib import Path
import sys

SOURCE = Path(__file__).resolve().parent
sys.path[:0] = [str(SOURCE / "physics"), str(SOURCE / "parcel")]


def initialize():
    import lookup
    import make_baseline
    from common import HERE

    if not (HERE / "native_activity.npz").exists():
        lookup.make()
    if not (HERE / "baseline.csv").exists():
        make_baseline.main()


def activation():
    from common import INPUTS, ROWS, fitted, read, save
    from phase import task

    parent = next(row for row in fitted() if row["physics"] == "native_none")
    from common import HERE

    fit_path = HERE / "phase_fit.csv"
    coefficient = float(
        read(fit_path if fit_path.exists() else INPUTS / "phase_fit.csv")[0]["lambda8"]
    )
    preds = [
        task((row, i, coefficient, 12.0, "sulfate70", "C2C7_fitted", parent))
        for i, row in enumerate(ROWS)
    ]
    save("phase_activation.csv", preds)
    print(
        [
            (r["chain"], round(r["pred"], 5))
            for r in preds
            if r["host"] == "AS" and r["v"] == 0.7
        ]
    )


def interface():
    import pandas as pd
    import cooperative
    import cooperative_transfer
    from activation import Physics, peaks
    from chemistry import interface as adsorption
    from common import INPUTS, ROWS, fitted, read, save

    rows = []
    surface_fits = []
    parent = next(f for f in fitted() if f["physics"] == "charge4_Gibbs")
    for ch in (7, 8):
        opts = cooperative.run((ch, "charge4", -8.0, (0.995, 100.0, 1.0, 1.0)))
        chosen = next(r for r in opts if r["calibration"] == "buffer_and_pure")
        surface_fits.append(chosen)
        k, b, area, cap, rms = adsorption(ch, True, "Gibbs", "charge4")
        import numpy as np

        row = next(
            r for r in ROWS if r["chain"] == ch and r["host"] == "AS" and r["v"] == 0.7
        )
        pred = peaks(
            row,
            float(parent["q" + str(ch)]),
            float(parent["p"]),
            "salt",
            Physics("association", "Gibbs", "charge4"),
            n=145,
        )["k"].mean()
        wet = next(r for r in read(INPUTS / "wet-surface.csv") if int(r["chain"]) == ch)
        rows.append(
            dict(
                chain=ch,
                floor_mN_m=72.8 - b * np.log1p(k * cap),
                gibbs_kappa=pred,
                wet_mN_m=wet["mean_mN_m"],
                sd_mN_m=wet["sd_mN_m"],
            )
        )
    group = pd.DataFrame(surface_fits)
    key = ("buffer_and_pure", "charge4", -8.0, 0.995, 100.0, 1.0, 1.0)
    save("interface.csv", rows)
    save("cooperative_mixtures.csv", cooperative_transfer.run((key, group)))


def native(refit):
    import numpy as np
    import native_tail
    from common import HERE, INPUTS, read

    if refit:
        import native_tail_cuda

        jobs = [
            (i, float(mult), "tail", 111, 1.08, 25.0)
            for mult in np.arange(2.3, 2.951, 0.05)
            for i, row in enumerate(native_tail.OBS)
            if row["chain"] == "C7"
        ]
        native_tail.run(jobs, "tail_refine")
        native_tail_cuda.main()
    fits = read(HERE / "tail_fit.csv" if refit else INPUTS / "native_tail.csv")
    for label, mult in [("original", 1.0)] + [
        (r["fit"], float(r["multiplier"]))
        for r in fits
        if r["fit"] in ("primary", "joint")
    ]:
        native_tail.run(
            [(i, mult, "tail", 193, 1.08, 35.0) for i in range(len(native_tail.OBS))],
            label,
        )


def separation():
    from phase import charge_grid, gap, gated, calibrate
    from common import save

    results = []
    fine = charge_grid(8, 0.7, 62.2, "fine")
    # The activation experiment used the preceding angular and water grid.
    lo, hi = 0.0, 2.0
    for _ in range(26):
        mid = (lo + hi) / 2
        if gap(fine, mid, 12.0)[0][0] >= 0.0002:
            hi = mid
        else:
            lo = mid
    save("phase_fit.csv", [dict(v=0.7, rh=62.2, lambda8=0.5 * (lo + hi))])
    del fine
    central = charge_grid(8, 0.7, 62.2, "refined")
    coeffs = [
        (scale, exp, calibrate(central, scale, exp))
        for scale, exp in [(0.0, 0), (12.0, 2)]
    ]
    del central
    for rh in (59.6, 62.2, 64.8):
        data = charge_grid(8, 0.7, rh, "refined")
        for scale, exp, lam in coeffs:
            full, restricted = gap(gated(data, scale, exp), lam, 12.0)
            results.append(
                dict(
                    rh=rh,
                    star=scale,
                    power=exp,
                    lambda8=lam,
                    gap=full[0],
                    diagonal=restricted[0],
                )
            )
    save("phase_direction.csv", results)


def parcel(all_cases):
    from common import INPUTS, read, save
    from optics import calculate

    obs = [row for row in read(INPUTS / "mixtures.csv") if row["salt"] == "AS"]
    jobs = []
    for row in obs:
        ch = int(row["chain"][1:])
        v = float(row["ovf"])
        if all_cases:
            jobs.append(
                (
                    ch,
                    v,
                    "measured",
                    float(row["observed"]),
                    0.5,
                    288 if v == 0.7 else 72,
                )
            )
        elif v == 0.7 and ch in (2, 7):
            jobs.append((ch, v, "measured", float(row["observed"]), 0.5, 72))
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(2) as pool:
        pairs = list(pool.map(calculate, jobs))
    save("cloud.csv", [r for r, _ in pairs])
    save("profiles.csv", [r for _, traj in pairs for r in traj])
    print(
        [
            (r["chain"], round(r["activated_cm3"], 3), round(r["tau_550"], 5))
            for r, _ in pairs
        ]
    )
    if all_cases:
        from mixing import mixed

        cases = []
        for row in obs:
            if row["ovf"] != "0.7" or row["chain"] == "C2":
                continue
            for label, field in [("measured", "observed"), ("additive", "published")]:
                for share, bins in [
                    (0.2, 144),
                    (0.2, 288),
                    (0.2, 576),
                    (0.5, 288),
                    (1.0, 288),
                ]:
                    cases.append(
                        (int(row["chain"][1:]), share, label, float(row[field]), bins)
                    )
        with ProcessPoolExecutor(2) as pool:
            save("abundance.csv", pool.map(mixed, cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "task",
        choices=(
            "activation",
            "surface",
            "phase",
            "native",
            "native-refit",
            "aerosol-refit",
            "osmometry",
            "size-trends",
            "parcel-pilot",
            "parcel",
        ),
    )
    parser.add_argument(
        "--output", type=Path, default=Path(".artifacts/xiong-coated-salt")
    )
    args = parser.parse_args()
    os.environ["XIONG_OUTPUT"] = str(args.output.resolve())
    if args.task.startswith("parcel"):
        parcel(args.task == "parcel")
    elif args.task.startswith("native"):
        native(args.task == "native-refit")
    elif args.task == "size-trends":
        from size_trends import main as size_trends

        size_trends()
    elif args.task == "phase":
        separation()
    else:
        initialize()
        if args.task == "activation":
            activation()
        elif args.task == "surface":
            interface()
        elif args.task == "osmometry":
            from osmometry import fit

            print(fit())
        elif args.task == "aerosol-refit":
            from common import HERE
            import subprocess

            for action in ["build", "fit"]:
                subprocess.run(
                    [
                        sys.executable,
                        str(SOURCE / "physics/fit_rows.py"),
                        action,
                        "--prefix",
                        "static",
                        "--degree",
                        "9",
                        "--families",
                        "salt",
                        "--workers",
                        "4",
                    ],
                    cwd=HERE,
                    check=True,
                )


if __name__ == "__main__":
    main()
