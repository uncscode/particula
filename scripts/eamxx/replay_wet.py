"""Resume the wet checkpoint on a changed MPI layout with frozen host fields."""

import argparse
import json
from pathlib import Path

import numpy as np
from mpi4py import MPI
from particula.coupling.eamxx import FEEDBACK, GRAVITY
from particula.coupling.eamxx_reactive import ParticleExchange


def local_fields(frame, exchange):
    """Reconstruct local host views from the archived physical-order arrays."""
    xy = exchange.grid.local
    wind = frame["velocity"][xy]
    dp = np.diff(frame["interfaces"], axis=-1)
    fields = {
        "p_mid": frame["pressure"][xy],
        "p_int": frame["interfaces"][xy],
        "horiz_winds": wind[..., :2].swapaxes(1, 2),
        "omega": wind[..., 2],
        "qv": frame["qv"][xy],
        "T_mid": frame["temperature"][xy],
        "pseudo_density": (frame["air"] * GRAVITY / exchange.area)[xy],
        "pseudo_density_dry": (frame["dry_air"] * GRAVITY / exchange.area)[xy],
        "particula_precursor": (frame["a_in"] / frame["air"])[xy],
        "particula_vapor": (frame["b_in"] / frame["air"])[xy],
        # Preserve the recorded D_p exactly under D_p=K(dp/dz)^2.
        "shoc_mix_dz": dp[xy],
        "eddy_diff_heat": frame["diffusivity"][xy],
    }
    n, nz = fields["qv"].shape
    for key in (
        *FEEDBACK,
        "particula_num",
        "particula_mass",
        "particula_water",
    ):
        bands = {
            "aero_tau_sw": 14,
            "aero_ssa_sw": 14,
            "aero_g_sw": 14,
            "aero_tau_lw": 16,
        }
        fields[key] = np.empty((n, bands[key], nz) if key in bands else (n, nz))
    # The live runs verify the entire catalog. Replay needs only its reactants.
    catalog = {}
    for name in ("qv", "particula_precursor", "particula_vapor"):
        view = fields[name].view()
        view.setflags(write=False)
        catalog[name] = (view, "kg/kg", "physics_pg2", str(frame["timestamp"]))
    fields["transported_species"] = catalog
    return fields


def main():
    """Replay five steps after the crossing checkpoint on any rank count."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    root = args.root
    saved = sorted((root / "state-wet").glob("split-*.npz"))
    if len(saved) < 19:
        raise ValueError("need at least 19 complete wet snapshots")
    out = root / f"frozen-{comm.size}"
    if comm.rank == 0:
        out.mkdir(exist_ok=False)
        (out / saved[13].name).symlink_to(saved[13])
    comm.Barrier()
    i, j = np.unravel_index(np.arange(comm.rank, 100, comm.size), (10, 10))
    obj = ParticleExchange(
        out,
        comm.rank,
        "/work/inputdata/atm/scream/init",
        0.0002,
        (i + 0.5) * 5000,
        (j + 0.5) * 5000,
        comm.py2f(),
        2,
        1e8,
        25.0,
        "both",
        "surface",
        11,
    )
    obj.configure_species(["particula_precursor"], True, True)
    obj.restore(saved[13].stem.removeprefix("split-"))
    peaks = dict(
        position_m_Pa=0.0,
        water_kg_per_particle=0.0,
        dry_kg_per_particle=0.0,
        water_transfer_kg=0.0,
    )
    for path in saved[14:19]:
        with np.load(path, allow_pickle=False) as f:
            fields = local_fields(f, obj)
            net, _ = obj.step(str(f["timestamp"]), float(f["dt"]), fields)
            np.testing.assert_array_equal(obj.ids, f["ids"])
            np.testing.assert_array_equal(obj.count, f["count"])
            for name, a, b, tol in (
                ("position_m_Pa", obj.position, f["position"], 1e-11),
                ("water_kg_per_particle", obj.liquid, f["liquid"], 1e-28),
                ("dry_kg_per_particle", obj.mass, f["mass"], 1e-30),
                (
                    "water_transfer_kg",
                    net,
                    f["donor_water"][obj.grid.local],
                    1e-10,
                ),
            ):
                np.testing.assert_allclose(a, b, rtol=0, atol=tol)
                peaks[name] = max(
                    peaks[name], comm.allreduce(abs(a - b).max(), op=MPI.MAX)
                )
    if comm.rank == 0:
        (out / "comparison.json").write_text(
            json.dumps(
                dict(
                    ranks=comm.size,
                    steps=5,
                    particles=len(obj.ids),
                    max_abs=peaks,
                ),
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
