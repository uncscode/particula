"""Compare isolated GPU and native core installs of one candidate wheel.

Run with python -I in a disposable environment. The first run leaves a
reference report and a real prepared archive for the second run.
"""

import argparse
import importlib.util
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import particula as par
from numpy import testing as npt
from particula import _doctor
from particula._cpu_batch import arrays
from particula.dynamics.chemistry import ReactionMechanism
from particula.execution.checkpoint_io import load_checkpoint, save_checkpoint
from particula.execution.cpu_restart import (
    load_cpu_checkpoint,
    save_cpu_checkpoint,
)
from particula.execution.cpu_simulation import CPUSimulation
from particula.execution.recording import run_until
from particula.util.chemical.chemical_properties import (
    get_chemical_stp_properties,
)
from particula.util.convert_units import get_unit_conversion

TUTORIAL = (
    Path(__file__).resolve().parents[1]
    / "docs/studies/tutorials/first_cpu_workflow.py"
)


def check_chemistry():
    """Verify the molar rate for a mass-balanced first-order conversion."""
    mechanism = ReactionMechanism(
        {
            "version": 1,
            "basis": "mol/m^3-air",
            "species": {"gas:A": {}, "gas:B": {}},
            "reactions": [
                {
                    "id": "convert",
                    "reactants": {"gas:A": 1},
                    "products": {"gas:B": 1},
                    "rate": {"type": "constant", "k": 2, "units": "1/s"},
                }
            ],
        }
    )
    gas = par.gas.GasData(
        ["A", "B"], np.array([0.01, 0.01]), np.zeros((1, 2)), np.zeros(2, bool)
    )
    rate = mechanism.bind(gas).kinetics(298).rate(0, np.array([3.0, 0.0]))
    npt.assert_array_equal(rate, [-6, 6])


def check_dilution(initial, process, directory):
    """Compare all stored fields and random streams after native restart."""
    owner = CPUSimulation(initial, process, time_step=0.1, root_seed=171)
    run_until(owner, 0.3)
    path = directory / "native.restart"
    save_cpu_checkpoint(owner.checkpoint(), path)
    resumed = CPUSimulation.resume(load_cpu_checkpoint(path), process)
    run_until(owner, 0.55)
    run_until(resumed, 0.55)
    npt.assert_equal(owner.checkpoint().rng, resumed.checkpoint().rng)
    npt.assert_equal(arrays(owner.snapshot()), arrays(resumed.snapshot()))


def check_missing_warp(initial, process, prepared):
    """Reject incompatible archives and requests before changing state."""
    before = {k: v.copy() for k, v in arrays(initial).items()}
    with npt.assert_raises_regex(ValueError, "require Warp"):
        load_cpu_checkpoint(prepared)
    with npt.assert_raises_regex(RuntimeError, "warp-lang"):
        load_checkpoint(prepared)
    with npt.assert_raises_regex(RuntimeError, "warp-lang"):
        process.resume(None, device="cuda:0")
    for device in ("cpu", "cuda:0"):
        with npt.assert_raises_regex(RuntimeError, "warp-lang"):
            process.prepare(initial, time_step=0.1, device=device)
    npt.assert_equal(arrays(initial), before)


def main():
    """Check a minimal GPU wheel or its independent core installation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--without-warp", action="store_true")
    args = parser.parse_args()
    directory = args.directory
    directory.mkdir(exist_ok=True)
    npt.assert_equal(
        importlib.util.find_spec("warp") is None, args.without_warp
    )
    for name in ("matplotlib", "polars", "pint", "thermo", "pandas"):
        npt.assert_equal(importlib.util.find_spec(name), None)
    with npt.assert_raises_regex(ImportError, "pint"):
        get_unit_conversion("m", "cm")
    with npt.assert_raises_regex(ImportError, "thermo"):
        get_chemical_stp_properties("water")
    check_chemistry()
    # The native AIOMFAC parcel study imports these CUDA types at startup.
    from particula.dynamics.parcel import ParcelRK23
    from particula.execution.multivapor_parcel import ResidentMultiVaporParcel

    if args.without_warp:
        with npt.assert_raises_regex(RuntimeError, "particula\\[gpu"):
            ResidentMultiVaporParcel(
                None,
                device="cuda:0",
                adaptive=ParcelRK23(),
                timestep=1.0,
                updraft=1.0,
            )
    # Exercise the fitted representation with and without Warp installed.
    exchange = runpy.run_path(
        str(
            TUTORIAL.parent
            / "building-an-aerosol/statistical_particle_exchange.py"
        )
    )
    exchange["simulate"]()
    tutorial = runpy.run_path(str(TUTORIAL))
    report = tutorial["simulate"](directory)
    initial, _ = tutorial["build_case"]()
    process = par.dynamics.Dilution(par.dynamics.DilutionStrategy(0.2))
    check_dilution(initial, process, directory)
    npt.assert_equal("warp" in sys.modules, False)
    checks = _doctor.report()["capabilities"]
    expected = "missing" if args.without_warp else "available"
    npt.assert_equal(checks["warp"]["status"], expected)
    context = sys.modules.get("warp._src.context")
    npt.assert_equal(getattr(context, "runtime", None), None)
    reference = directory / "reference.json"
    prepared = directory / "prepared.restart"
    if args.without_warp:
        npt.assert_equal(report, json.loads(reference.read_text()))
        check_missing_warp(initial, process, prepared)
    else:
        reference.write_text(json.dumps(report, allow_nan=False))
        with process.prepare(initial, time_step=0.1, device="cpu") as owner:
            save_checkpoint(owner.checkpoint(), prepared)


if __name__ == "__main__":
    main()
