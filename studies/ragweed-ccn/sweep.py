"""Run controlled ensembles with the study CUDA solver on device zero."""

import argparse
import ctypes
import subprocess
import tempfile
from itertools import product
from pathlib import Path
from typing import NamedTuple

import numpy as np
import polars as pl
from model import HISTORY, RH, P, T, seed


class Case(NamedTuple):
    """One background, motion history and supplied population."""

    air: str
    w: float
    path: str
    label: str | float
    y: int = 170000
    amount: float = 100.0


def cases(job):
    """Include the 50 steady central-yield controls in transport."""
    if job == "pilot":
        return [
            Case("clean_base", 0.4, p, label)
            for p, label in product(HISTORY, "AB")
        ] + [
            Case("C1_base", 0.4, "pause", sd) for sd in [1.0, 1.005, 1.01, 1.25]
        ]
    if job == "edge":
        return [
            Case("C1_" + v, i / 1000, "pause", 1.0)
            for i, v in product(
                range(380, 436, 5), ["base", "direct", "low", "high"]
            )
        ]
    if job == "delivery":
        return [
            Case("clean_base", 0.4, "steady", label, amount=n)
            for n, label in product(
                [
                    20,
                    50,
                    70,
                    80,
                    90,
                    100,
                    120,
                    150,
                    190.5,
                    250,
                    300,
                    381,
                    600,
                    1000,
                ],
                "AB",
            )
        ]
    if job == "transport":
        return [
            Case(a + "_base", w, p, label, y)
            for a, w, p, y, label in product(
                ["clean", "C1", "C2", "C3", "SON"],
                [0.2, 0.4, 0.6, 1.0, 2.0],
                HISTORY,
                [46000, 170000, 480000],
                "AB",
            )
        ]
    return [
        Case("C1_" + v, i / 1000, p, sd)
        for i, v, p, sd in product(
            range(300, 471, 5),
            ["base", "direct", "low", "high"],
            ["pause", "steady"],
            [1.0, 1.005, 1.01, 1.03, 1.08, 1.25],
        )
    ]


def compile_kernel(folder):
    """Compile for the local GPU and declare the shape of the host interface."""
    path = Path(folder) / "parcel.so"
    subprocess.run(  # noqa: S603 - fixed compiler arguments
        [  # noqa: S607 - use the selected CUDA toolkit
            "nvcc",
            "-O3",
            "-arch=native",
            "--shared",
            "-Xcompiler",
            "-fPIC",
            str(Path(__file__).with_name("parcel.cu")),
            "-o",
            str(path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(path))
    lib.device_name.restype = ctypes.c_char_p
    lib.paired.argtypes = [
        np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    ] * 4 + [ctypes.c_int] * 3
    print("cuda:0", lib.device_name().decode(), flush=True)
    return lib


def background(radius, n, index):
    """Count a partial background bin at the dry-size crossing."""
    below = radius < 2e-6
    if below[below.sum() :].any():
        raise ValueError("Nonmonotone background response")
    if index == -1 and not below.any():
        return n.sum()
    if index == 1e8 and below.all():
        return 0.0
    if not (0 <= index < len(n) - 1 and int(index) + 1 == below.sum()):
        raise ValueError("Invalid crossing index")
    i = int(index + 0.5)
    return n[i + 1 :].sum() + n[i] * (i + 0.5 - index)


def check_output(out, wet):
    """Reject invalid states and check water, growth and height."""
    if not (np.isfinite(wet).all() and np.isfinite(out).all()):
        raise ValueError("Nonfinite CUDA result")
    if not (
        abs(out[[0, 2], :, 3]).max() < 1e-11 and out[[0, 2], :, 4].max() < 2e-07
    ):
        raise ValueError("Water or implicit solver residual exceeded tolerance")
    if not (abs(out[:, :, 9] - 100).max() < 1e-07):
        raise ValueError("Ascent height mismatch")


def batch(lib, configs, steps):
    """Run control, passive fragments, then fully coupled fragments."""
    initial = [seed(c.air, c.label, c.y, c.amount) for c in configs]
    n = max(len(a) for a, _, _ in initial)
    b = len(configs)
    if not (n <= 1024 and steps > 0 and (steps % 3 == 0)):
        raise ValueError("Invalid class count or time step count")
    params = np.array(
        [
            [T, P, c.w, 100 / c.w / steps, RH, RH, nb, 0, *HISTORY[c.path], 2.0]
            for c, (_, _, nb) in zip(configs, initial, strict=True)
        ]
    )
    seeds = np.empty((2, b, n, 4))
    for i, (a, pair, _) in enumerate(initial):
        seeds[:, i, : len(a)] = [a, pair]
        seeds[:, i, len(a) :] = a[0] * [1, 0, 1, 1]
    out = np.zeros((3, b, 12))
    wet = np.zeros((3, b, n))
    if lib.paired(params, seeds, out, wet, b, n, steps):
        raise RuntimeError("CUDA parcel integration failed")
    check_output(out, wet)
    for i, c in enumerate(configs):
        result = dict(c._asdict(), label=str(c.label))
        nb = initial[i][2]
        for arm, key in enumerate(["b", "f", "c"]):
            state = seeds[int(arm != 0), i]
            r = wet[arm, i]
            if not ((r >= state[:, 0]).all()):
                raise ValueError("Wet radius below dry radius")
            peak, _, volume, _, _, _, idx = out[arm, i, :7]
            count = state[:, 1] * 1e-6 / volume
            result[key + "_peak"] = peak
            result[key + "_bg"] = background(r[:nb], count[:nb], idx)
            result[key + "_frag"] = count[nb:] @ (r[nb:] >= 2e-6)
        if not (abs(result["f_bg"] - result["b_bg"]) < 1e-05):
            raise ValueError("Passive forcing did not reproduce background")
        gain = result["c_bg"] + result["c_frag"] - result["b_bg"]
        yield dict(result, gain=gain, pct=100 * gain / result["b_bg"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "job", choices=["pilot", "delivery", "transport", "narrow", "edge"]
    )
    parser.add_argument("--steps", type=int, default=7200)
    args = parser.parse_args()
    planned = cases(args.job)
    rows = []
    with tempfile.TemporaryDirectory() as folder:
        kernel = compile_kernel(folder)
        for begin in range(0, len(planned), 48):
            rows.extend(batch(kernel, planned[begin : begin + 48], args.steps))
            print(len(rows), "/", len(planned), flush=True)
    pl.DataFrame(rows).write_csv(args.job + ".csv")
