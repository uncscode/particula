"""Check the external aerosol provider switch against native model histories."""

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scripts.eamxx.measure import model
from scripts.eamxx.run_case import FIXTURES


def tracer_names(case):
    """Read transported tracer names from the EAMxx dependency graph."""
    lines = (case / "scream_atm_initProc_dag.np2.dot").read_text().splitlines()
    index = next(
        i for i, line in enumerate(lines) if "  tracers [physics_pg2]" in line
    )
    return sorted(
        re.findall(r'<font color="black">([a-z0-9_]+)</font>', lines[index + 1])
    )


def fixed_provider(root):
    """Check each cell and band against prescribed post-callback values."""
    expected = {
        "nccn": 8e7,
        "aero_tau_sw": 1e-3,
        "aero_ssa_sw": 0.95,
        "aero_g_sw": 0.65,
        "aero_tau_lw": 2e-4,
    }
    names = tracer_names(root / "fixed")
    np.testing.assert_equal(len(names), 10)
    np.testing.assert_array_equal(names, tracer_names(root / "spa"))
    with model(root, "fixed") as fixed:
        np.testing.assert_equal(len(fixed["time"]), 7)
        for field, value in expected.items():
            values = fixed[field][1:]
            np.testing.assert_array_equal(
                values, np.asarray(value, dtype=values.dtype)
            )
    return {"callbacks": 6, "tracers": names, "prescribed_values": expected}


def wet_regression(root, baseline):
    """Compare all saved wet arrays and all native history variables."""
    old = sorted((baseline / "state-wet").glob("split-*.npz"))
    new = sorted((root / "state-wet").glob("split-*.npz"))
    np.testing.assert_equal(len(new), 61)
    np.testing.assert_array_equal([f.name for f in new], [f.name for f in old])
    arrays = 0
    for previous, current in zip(old, new, strict=True):
        with np.load(previous) as a, np.load(current) as b:
            np.testing.assert_array_equal(sorted(a.files), sorted(b.files))
            for key in a.files:
                np.testing.assert_array_equal(
                    a[key], b[key], err_msg=f"{current.name}: {key}"
                )
            arrays += len(a.files)
    with model(root, "wet") as wet, model(baseline, "wet") as reference:
        np.testing.assert_equal(len(wet["time"]), 62)
        np.testing.assert_array_equal(
            sorted(wet.variables), sorted(reference.variables)
        )
        for name, var in wet.variables.items():
            np.testing.assert_array_equal(
                var[:], reference[name][:], err_msg=name
            )
        variables = len(wet.variables)
    return {
        "callbacks": len(new),
        "checkpoint_arrays": arrays,
        "history_variables": variables,
        "tracers": tracer_names(root / "wet"),
    }


def comparison_series(root, band):
    """Measure mean visible column optical depth on six common output times."""
    with model(root, "fixed") as fixed, model(root, "wet") as wet:
        history = []
        for t in range(1, 7):
            np.testing.assert_equal(fixed["time"][t], wet["time"][t])
            row = [(float(fixed["time"][t]) - float(fixed["time"][1])) * 86400]
            for case in (fixed, wet):
                value = np.asarray(
                    case["aero_tau_sw"][t, :, band, :], dtype=float
                )
                row.append(float(value.sum(axis=-1).mean()))
            history.append(row)
        return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("--build", type=Path, default=Path("/work/build-cpu"))
    args = parser.parse_args()
    executable = (
        args.build
        / "tests/multi-process"
        / FIXTURES["dp"]
        / Path(FIXTURES["dp"]).name
    )
    with executable.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    wet_results = json.loads((args.baseline / "wet-results.json").read_text())
    band = wet_results["radiation"]["band_one_based"]
    print(
        json.dumps(
            dict(
                executable_sha256=digest,
                prescribed=fixed_provider(args.root),
                wet=wet_regression(args.root, args.baseline),
                visible_band_one_based=band,
                visible_band_nm=wet_results["radiation"]["band_nm"],
                series_columns=[
                    "seconds_since_first_callback",
                    "prescribed_column_AOD",
                    "particula_column_AOD",
                ],
                series=comparison_series(args.root, band - 1),
            ),
            indent=2,
            allow_nan=False,
        )
    )
