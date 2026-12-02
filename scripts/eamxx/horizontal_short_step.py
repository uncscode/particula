"""Test how the first native CASS transfer scales with wind travel."""

import argparse
import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
from particula.coupling.eamxx import GRAVITY
from scripts.eamxx.run_case import FIXTURES


def run(root, output, col, dt, zero, steps=2):
    """Run a native release with a fixed dycore-to-host step ratio."""
    template = root / "column-03"
    case = output / f"column-{col:02d}-dt{dt}-{'zero' if zero else 'standard'}"
    if steps > 2:
        case = case.with_name(case.name + "-continued")
    case.mkdir()
    state = case / "records"
    state.mkdir()
    seed = case / "release.npz"
    first = f"2000-07-24-{61100 + dt}"
    with np.load(root / f"release-{col:02d}.npz") as src:
        np.savez(
            seed,
            **{k: src[k] for k in src.files if k != "timestamp"},
            timestamp=first,
        )
    settings = (
        (template / "input.yaml")
        .read_text()
        .replace("time_step: 100", f"time_step: {dt}")
        .replace("number_of_steps: 31", f"number_of_steps: {steps}")
        .replace("pulse_time: 2000-07-24-61200", f"pulse_time: {first}")
    )
    settings = re.sub(
        r"exchange_directory: [^\n]+", f"exchange_directory: {state}", settings
    )
    if zero:
        settings, n = re.subn(
            r"^( +particula_num:) [^\n]+",
            r"\1 0.0",
            settings,
            flags=re.MULTILINE,
        )
        if n != 1:
            raise ValueError("missing initial number override")
    (case / "input.yaml").write_text(settings)
    (case / "output.yaml").write_text((template / "output.yaml").read_text())
    namelist, n = re.subn(
        r"(?m)^se_tstep\s*=.*$",
        f"se_tstep = {dt / 12:.15g}",
        (template / "namelist.nl").read_text(),
    )
    if n != 1:
        raise ValueError("missing dycore step")
    (case / "namelist.nl").write_text(namelist)
    fixture = (
        Path(os.getenv("EAMXX_BUILD", "/work/build-cpu"))
        / "tests/multi-process"
        / FIXTURES["dp"]
    )
    env = os.environ | dict(
        HOME=str(case),
        EAMXX_SPLIT_REFERENCE=str(seed),
        EAMXX_NESTED_PROBE="0",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        PYTHONPATH="/src/particula:/opt/particula-env/lib/python3.12/site-packages",
    )
    with (case / "run.log").open("w") as log:
        subprocess.run(  # noqa: S603 - fixed local MPI executable
            [
                "/usr/bin/mpirun",
                "--allow-run-as-root",
                "--oversubscribe",
                "-n",
                "2",
                str(fixture / fixture.name),
                "--use-colour",
                "no",
            ],
            cwd=case,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    result = []
    velocities = []
    for tick in range(1, steps + 1):
        number = np.zeros(100)
        seen = []
        for rank in (0, 1):
            with np.load(
                state / f"probe-2000-07-24-{61100 + tick * dt}-r{rank}.npz"
            ) as f:
                np.testing.assert_equal(float(f["dt"]), dt)
                ids = (f["x"] / 5000).astype(int) * 10 + (f["y"] / 5000).astype(
                    int
                )
                seen.extend(ids)
                number[ids] = (f["ratios"][..., 0] * f["dp"]).sum(axis=1) * (
                    5000**2 / GRAVITY
                )
                if tick <= 2:
                    velocities.append(f["winds"].reshape(-1, 2))
        np.testing.assert_array_equal(np.sort(seen), np.arange(100))
        result.append(number)
    np.testing.assert_equal(np.flatnonzero(result[0]), [col])
    x0, y0 = divmod(col, 10)
    xx, yy = np.indices((10, 10))
    remote = (
        np.maximum(abs((xx - x0 + 5) % 10 - 5), abs((yy - y0 + 5) % 10 - 5)) > 1
    ).ravel()
    wind = np.concatenate(velocities)
    # Any particle starting beyond both edge strips in each dimension stays
    # inside. Use domain-wide extrema to bound every interpolated trajectory.
    strips = (
        (np.maximum(wind.max(axis=0), 0) - np.minimum(wind.min(axis=0), 0))
        * dt
        / 5000
    )
    lost = 1 - result[1][col] / result[1].sum()
    return dict(
        origin=col,
        dt_seconds=dt,
        initial_background="zero" if zero else "standard",
        fraction_outside_origin=float(lost),
        outside_source_time_series=[
            float(1 - n[col] / n.sum()) for n in result
        ],
        fraction_beyond_adjacent_ring=float(
            result[1][remote].sum() / result[1].sum()
        ),
        uniform_resolved_wind_escape_upper_bound=float(
            1 - np.prod(1 - np.minimum(1, strips))
        ),
        peak_horizontal_component_m_s=float(abs(wind).max()),
        domain_number_relative_change=float(
            result[1].sum() / result[0].sum() - 1
        ),
    )


def continued(root, out):
    """Compare single injections after a common 100 s of native transport."""
    data = [run(root, out, 3, dt, False, 1 + 100 // dt) for dt in (10, 1)]
    (out / "continued.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


def main():
    """Run two source locations and a pre-release background control."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / "short-step"
    out.mkdir()
    data = [
        run(root, out, col, dt, False) for col in (3, 95) for dt in (100, 10, 1)
    ]
    data += [run(root, out, 3, dt, True) for dt in (100, 1)]
    (out / "results.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
    continued(root, out)


if __name__ == "__main__":
    main()
