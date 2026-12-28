"""Reconstruct the public tables from the cloud and training seeds."""

import argparse
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
import polars as pl
from cloud import DELAYS, gradual, jump_solver, panel
from forecast import predict

RULES = [
    "exact",
    "exact_rate",
    "physical",
    "physical_rate",
    "kernel",
    "kernel_rate",
    "neural",
    "neural_rate",
    "direct_persistent",
    "direct_average",
    "direct_informed",
]
FITS = 100


def simulate(root, ramp_only=False):
    """Integrate each group before training, with paired stochastic paths."""
    with TemporaryDirectory() as tmp:
        library = Path(tmp) / "jumps.so"
        subprocess.run(  # noqa: S603 - fixed compiler arguments
            [  # noqa: S607 - use the system toolchain
                "g++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_name("jumps.cpp")),
                "-o",
                str(library),
            ],
            check=True,
        )
        jump = jump_solver(library)
        for k in range(1, 5):
            path = root / f"panel{k}.npz"
            if ramp_only:
                with np.load(path) as data:
                    x, s, y = data["x"], data["s"], data["y"]
            else:
                x, s, y = panel(jump, k)
                np.savez(path, x=x, s=s, y=y)
            np.save(root / f"ramp{k}.npy", gradual(jump, k, x, s, y))
            print("Simulated panel", k, flush=True)


def crossing(gains):
    """Return first sustained gain of 0.01, with 65 for no crossing."""
    success = np.minimum.accumulate(gains[:, ::-1], axis=1)[:, ::-1] >= 0.01
    return np.where(success.any(1), 5 * success.argmax(1), 65)


def bootstrap(loss):
    """Resample paired arms jointly across all delays, conditional on fits."""
    pairs = loss.reshape(-1, 2, len(DELAYS), len(RULES)).mean(1)
    n = len(pairs)
    rng = np.random.default_rng(312)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=3000)
    draws = (weights @ pairs.reshape(n, -1) / n).reshape(-1, *pairs.shape[1:])
    results = {}
    for j in [2, 4, 6]:
        for suffix, curve in [
            ("gain", draws[:, :, j] - draws[:, :, j + 1]),
            ("vs_average", draws[:, :, 9] - draws[:, :, j + 1]),
        ]:
            limits = np.percentile(curve, [2.5, 97.5], axis=0)
            for side, values in zip(["low", "high"], limits, strict=True):
                results[f"{RULES[j]}_{suffix}_{side}"] = values
    return results, crossing(draws[:, :, 2] - draws[:, :, 3])


def export(root, events):
    """Retain only the plotted probabilities' scores and diagnostic tables."""
    loss = np.zeros((*events.shape, len(RULES)))
    ramp = (
        np.concatenate([np.load(root / f"ramp{k}.npy") for k in range(1, 5)])
        >= 1
    )
    ramp_losses = []
    errors = []
    by_fit = []
    for i in range(FITS):
        with np.load(root / f"fit{i}.npz") as fit:
            fixed = np.broadcast_to(
                fit["fixed"][:, None, :], (*events.shape, len(RULES) - 1)
            )
            forecasts = np.concatenate(
                [fixed, fit["informed"][:, :, None]], axis=2
            )
            ramp_losses.append((fit["fixed"] - ramp[:, None]) ** 2)
            errors.append(fit["errors"])
        if not (np.all((forecasts >= 0) & (forecasts <= 1))):
            raise ValueError("Event probability outside [0, 1]")
        b = (forecasts - events[:, :, None]) ** 2
        loss += b
        by_fit.append(b.mean(0))
    loss /= FITS
    intervals, pair_times = bootstrap(loss)
    scores = pl.DataFrame(
        {
            "minutes": DELAYS,
            "events": events.sum(0),
            **dict(zip(RULES, loss.mean(0).T, strict=True)),
            **intervals,
        }
    )
    # Distinguish spread over retraining from the paired sampling intervals.
    gains = np.array(by_fit)[:, :, 2] - np.array(by_fit)[:, :, 3]
    crossings = pl.DataFrame(
        {
            "minutes": np.arange(0, 70, 5),
            "paired": np.bincount(pair_times // 5, minlength=14),
            "refits": np.bincount(crossing(gains) // 5, minlength=14),
        }
    )
    zones = loss.reshape(4, 2, 1024, len(DELAYS), len(RULES)).mean((0, 2))
    diagnostics = pl.DataFrame(
        {
            "minutes": DELAYS,
            "ordinary_gain": zones[0, :, 2] - zones[0, :, 3],
            "high_gain": zones[1, :, 2] - zones[1, :, 3],
            "fits_meeting_margin": (gains >= 0.01).sum(0),
        }
    )
    retrieval = pl.DataFrame(
        {
            "method": ["physical", "kernel", "neural"],
            **dict(
                zip(
                    ["water_dex", "number_dex", "growth_dex"],
                    np.mean(errors, 0).T,
                    strict=True,
                )
            ),
        }
    )
    ramp_scores = pl.DataFrame(
        {
            "method": RULES[:-1],
            "events": int(ramp.sum()),
            "brier": np.mean(ramp_losses, axis=(0, 1)),
        }
    )
    with ZipFile(root / "figure-data.zip", "w") as z:
        for name, table in [
            ("scores", scores),
            ("crossings", crossings),
            ("ramp", ramp_scores),
            ("diagnostics", diagnostics),
            ("retrieval", retrieval),
        ]:
            z.writestr(
                ZipInfo(name + ".csv"),
                table.write_csv(),
                compress_type=ZIP_DEFLATED,
            )


def main():
    """Run all steps or a selected stage in an output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--stage", choices=["all", "simulate", "fit", "export"], default="all"
    )
    parser.add_argument("--first", type=int, default=0)
    parser.add_argument("--stop", type=int, default=FITS)
    args = parser.parse_args()
    if not 0 <= args.first < args.stop <= FITS or (
        args.stage != "fit" and (args.first, args.stop) != (0, FITS)
    ):
        parser.error("Use a valid half-open fit range only with --stage fit")
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    if args.stage in ("simulate", "all"):
        simulate(root)
        if args.stage == "simulate":
            return
    panels = []
    for k in range(1, 5):
        with np.load(root / f"panel{k}.npz") as data:
            panels.append((data["x"], data["s"], data["y"]))
    x, state, water = map(np.vstack, zip(*panels, strict=True))
    if not (x.shape == (8192, 9) and water.shape == (8192, 13)):
        raise ValueError("Unexpected panel dimensions")
    if not (np.isfinite(water).all() and water.min() >= 0):
        raise ValueError("Invalid water export")
    if args.stage in ("fit", "all"):
        for i in range(args.first, args.stop):
            fixed, informed, errors = predict(960001 + i, x, state[:, 0])
            np.savez(
                root / f"fit{i}", fixed=fixed, informed=informed, errors=errors
            )
            print("Finished fit", i, flush=True)
    if args.stage in ("all", "export"):
        export(root, water >= 1)


if __name__ == "__main__":
    main()
