"""Run one-factor optical refinements and save each SUN-04 input offline."""

import json
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from studies.sunlight.day import Settings, run_day

LEVELS = {
    "cadence_s": (300, 150, 75, 37.5),
    "streams": (2, 4, 8, 16),
    "layers": (2, 4, 8, 16),
    "subdivisions": (1, 2, 4, 8),
}


def compare(coarse, fine):
    """Compare linear histories on the union of knots, including low Sun."""

    def samples(day):
        history = day["history"]
        return history["times_s"], history["series"]["values"]

    t1, j1 = samples(coarse)
    t2, j2 = samples(fine)
    union = np.union1d(t1, t2)
    residual = np.interp(union, t1, j1) - np.interp(union, t2, j2)
    events = fine["events_s"]
    low = (abs(union - events["rise"]) <= 300) | (
        abs(union - events["setting"]) <= 300
    )
    return dict(
        dose_relative=coarse["dose"] / fine["dose"] - 1,
        peak_relative=coarse["peak_per_s"] / fine["peak_per_s"] - 1,
        peak_shift_s=coarse["peak_s"] - fine["peak_s"],
        max_abs_per_s=float(max(abs(residual))),
        low_sun_abs_per_s=float(max(abs(residual[low]))),
        band_dose_difference=(
            np.trapezoid(coarse["bands_per_s"], t1, axis=0)
            - np.trapezoid(fine["bands_per_s"], t2, axis=0)
        ).tolist(),
    )


def _check(residual):
    """Require optical agreement before using any replay for chemistry."""
    if not (
        abs(residual["dose_relative"]) <= 0.01
        and abs(residual["peak_relative"]) <= 0.01
        and abs(residual["peak_shift_s"]) <= 60
    ):
        raise ValueError("unresolved optical refinement")


def replay(directory: Path):
    """Save full days and print signed coarse minus fine diagnostics."""
    directory.mkdir(parents=True, exist_ok=False)

    manifest = {}

    def evaluate(name, settings):
        start = perf_counter()
        day = run_day(settings)
        path = directory / f"{name}.json"
        raw = json.dumps(day, allow_nan=False).encode()
        manifest[name] = sha256(raw).hexdigest()
        path.write_bytes(raw)
        print(
            name,
            perf_counter() - start,
            path.stat().st_size,
            {
                k: day[k]
                for k in (
                    "dose",
                    "peak_per_s",
                    "peak_s",
                    "max_closure_W_m2_m",
                    "min_layer_absorption_W_m2_m",
                    "history_sha256",
                )
            },
            flush=True,
        )
        return day

    base = evaluate("baseline", Settings())
    for field, levels in LEVELS.items():
        previous = None
        for level in levels:
            current = (
                base
                if level == getattr(Settings(), field)
                else evaluate(f"{field}-{level}", Settings(**{field: level}))
            )
            if previous is not None:
                residual = compare(previous, current)
                print(field, "to", level, residual)
                if level in levels[-2:]:
                    _check(residual)
            previous = current
    for name, setting in (
        ("aerosol", Settings(aerosol=True)),
        ("cutoff", Settings(cutoff_deg=1)),
        ("terrain", Settings(cutoff_deg=5)),
    ):
        control = evaluate(name, setting)
        print(name, "minus baseline", compare(control, base))
    return manifest


if __name__ == "__main__":
    import sys

    replay(Path(sys.argv[1]))
