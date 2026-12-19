"""Run the development paths in design.md, writing one JSON record per line."""

import json
import sys
from dataclasses import asdict
from math import fsum, pi
from time import perf_counter

import numpy as np
from coupled import simulate
from growth import DENSITY

VOLUME = 4e-16
TAGS = ((1, 0), (1, 0), (0, 1), (0, 1))
UNIT = DENSITY[:2] * (4 * pi / 3 * 1e-24)
FILM = (1e-21,) * 4
GAS = (1e-6, 4e-7)
END = 0.24
IDS = range(51_000_000, 51_000_032)
# Growth rtol, hazard rtol and observation times in seconds.
LEVELS = {
    "base": (1e-8, 1e-8, (END,)),
    "growth": (1e-9, 1e-8, (END,)),
    "hazard": (1e-8, 1e-9, (END,)),
    "grid": (1e-8, 1e-8, (END / 2, END)),
}


def tickets(path_id):
    """Supply at most three independent races, one per possible merger."""
    rng = np.random.Generator(np.random.PCG64([0x47354450, path_id]))
    return [(rng.exponential(), rng.random()) for _ in range(len(TAGS) - 1)]


def run(path_id, level):
    """Use the same reference with zero collision rates for the control."""
    growth, clock, times = LEVELS[level]
    if path_id is None:
        options = dict(draws=[(1, 0)], kernel=lambda *args: 0)
    else:
        options = dict(draws=tickets(path_id))
    return simulate(
        TAGS,
        UNIT,
        FILM,
        GAS,
        volume_m3=VOLUME,
        vapor_lane=1,
        times=times,
        growth_rtol=growth,
        clock_rtol=clock,
        **options,
    )


def observe(frame):
    """Return path statistics in SI, including both sides of C transfer."""
    cores = UNIT * frame.tags
    masses = np.column_stack((cores, frame.film_kg))
    volumes = (masses / DENSITY).sum(axis=1)
    radii = np.cbrt(3 * volumes / (4 * pi))
    mixed = (cores > 0).all(axis=1)
    values = {
        "number": len(radii),
        "area": 4 * pi * sum(radii**2) / VOLUME,
        "moment": sum(volumes**2) / VOLUME,
        "mixed": mixed.mean(),
        "sink": VOLUME * (GAS[1] - frame.gas_kg_m3[1]),
        "gain": fsum([*frame.film_kg, *(-x for x in FILM)]),
        "uptake": frame.uptake_kg,
        "release": frame.release_kg,
    }
    lower = 0
    for upper in (12, 15, 16, np.inf):
        through = radii <= upper * 1e-9
        if np.isfinite(upper):
            values[f"count_{upper}"] = through.mean()
            for name, mass in zip("ABC", masses.T, strict=True):
                values[f"{name}_{upper}"] = mass[through].sum() / mass.sum()
        inside = through & (radii > lower * 1e-9)
        for name, mask in (
            ("A", cores[:, 1] == 0),
            ("B", cores[:, 0] == 0),
            ("mixed", mixed),
        ):
            values[f"joint_{name}_{upper}"] = (inside & mask).mean()
        lower = upper
    return values


def _write(stream, **record):
    line = json.dumps(record, default=np.ndarray.tolist, allow_nan=False)
    print(line, file=stream, flush=True)


def main(stream):
    """Leave an open attempt on external termination. Never replace a path."""
    start = perf_counter()
    for path_id in (None, *IDS):
        path_start = perf_counter()
        for level in LEVELS:
            elapsed = perf_counter() - start
            if elapsed >= 1500:
                raise TimeoutError("Pilot exceeded internal time limit")
            key = dict(path_id=path_id, level=level)
            _write(stream, **key, attempt_s=elapsed)
            before = perf_counter()
            try:
                frames = run(path_id, level)
                metrics = observe(frames[-1])
                _write(
                    stream,
                    **key,
                    seconds=perf_counter() - before,
                    frames=[asdict(frame) for frame in frames],
                    metrics=metrics,
                )
            except Exception as error:
                _write(
                    stream,
                    **key,
                    failure=repr(error),
                    seconds=perf_counter() - before,
                )
                raise
        if path_id == IDS[0] and perf_counter() - path_start > 40:
            raise TimeoutError("First path exceeded 40 seconds")
    _write(stream, completed_s=perf_counter() - start)


if __name__ == "__main__":
    with open(sys.argv[1], "x", encoding="utf-8") as output:
        main(output)
