"""Offline SUN-04 validation. Use a new directory for each investigation."""

import json
import sys
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np
from particula.dynamics.chemistry.catalog.photolysis import _read_photolysis
from studies.sunlight.cycle import CASE, trajectory
from studies.sunlight.day import DEFAULT, OPTICS_SHA256, Settings
from studies.sunlight.refine import LEVELS, replay
from studies.sunlight.spectral import _CASE, _digest


def admit(raw, expected, settings):
    """Verify the entire day against a trusted run before reading the series."""
    if sha256(raw).hexdigest() != expected:
        raise ValueError("changed day")
    day = json.loads(raw)
    history = day["history"]
    _read_photolysis(history, "light", 86400)
    series = history["series"]
    if not (
        day["optics_sha256"] == OPTICS_SHA256
        and Settings(**day["settings"]) == settings
        and day["history_sha256"] == _digest(history)
        and history.get("origin_utc") == CASE["utc"][0]
        and history["times_s"][0] == 0
        and history["times_s"][-1] == 86400
        and series["source"] == "model"
        and series["interpolation"] == "linear"
        and series["max_gap_s"] == 300
        and series["provenance"]
        == (
            f"original-synthetic v1 case={_CASE} spectrum="
            + _digest(day["spectrum"])
        )
        and not any(series["qc"])
    ):
        raise ValueError("invalid synthetic day")
    return history


def difference(first, second, limit=None):
    """Signed extrema on the common output clock, including both midnights."""
    times, a, b = np.intersect1d(
        first["times_s"], second["times_s"], return_indices=True
    )
    if not np.array_equal(times, np.arange(0, 86401, 300)):
        raise ValueError("incomplete common schedule")
    delta = np.array(first["trace_ppb"])[a] - np.array(second["trace_ppb"])[b]
    if limit is not None and not np.all(abs(delta) <= limit):
        raise ValueError("unresolved trace comparison")
    return dict(
        min_ppb=delta.min(axis=0).tolist(),
        max_ppb=delta.max(axis=0).tolist(),
        max_abs_s=times[np.argmax(abs(delta), axis=0)].tolist(),
    )


def run(directory):
    """Regenerate the optical matrix before evaluating the closed cycle."""
    directory.mkdir(parents=True, exist_ok=False)
    inputs = directory / "inputs"
    manifest = replay(inputs)

    def save(name, data):
        (directory / f"{name}.json").write_text(
            json.dumps(data, allow_nan=False), encoding="utf-8"
        )

    save("manifest", manifest)
    results = {}
    comparisons = {}

    def evaluate(name, settings=DEFAULT, source=None, label="clean", **options):
        start = perf_counter()
        key = source or name
        history = admit(
            (inputs / f"{key}.json").read_bytes(), manifest[key], settings
        )
        if label == "dark":
            history = deepcopy(history)
            history["series"].update(
                values=[0.0] * len(history["times_s"]),
                provenance=f"synthetic darkness on clock of {manifest[key]}",
            )
        record = trajectory(history, label, **options)
        trace = np.array(record["trace_ppb"])
        times = np.array(record["times_s"])
        record.update(
            label=label,
            input_sha256=manifest[key],
            history_sha256=_digest(history),
            minimum=trace.min(axis=0).tolist(),
            maximum=trace.max(axis=0).tolist(),
            min_s=times[trace.argmin(axis=0)].tolist(),
            max_s=times[trace.argmax(axis=0)].tolist(),
        )
        save(name, record)
        print(name, perf_counter() - start, record["errors"], flush=True)
        results[name] = record

    evaluate("baseline")
    base = results["baseline"]
    for label in ("background", "dark"):
        evaluate(label, source="baseline", label=label)
    for name, opts in (
        ("tight", dict(tighten=10)),
        ("half", dict(step=150)),
        ("restart", dict(checkpoints=directory)),
    ):
        evaluate(name, source="baseline", **opts)
        comparisons[name] = difference(results[name], base, 2e-5)
    _refinements(results, comparisons, evaluate)
    save("comparisons", comparisons)


def _refinements(results, comparisons, evaluate):
    """Keep aerosol and horizon controls separate from numerical gates."""
    base = results["baseline"]
    for field, levels in LEVELS.items():
        previous = None
        for level in levels:
            name = (
                "baseline"
                if level == getattr(Settings(), field)
                else f"{field}-{level}"
            )
            if name != "baseline":
                evaluate(name, Settings(**{field: level}))
            if previous:
                comparisons[f"{previous} minus {name}"] = difference(
                    results[previous],
                    results[name],
                    0.1 if level in levels[-2:] else None,
                )
            previous = name
    for name, settings in (
        ("aerosol", Settings(aerosol=True)),
        ("cutoff", Settings(cutoff_deg=1)),
        ("terrain", Settings(cutoff_deg=5)),
    ):
        evaluate(name, settings)
        comparisons[name] = difference(results[name], base)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
