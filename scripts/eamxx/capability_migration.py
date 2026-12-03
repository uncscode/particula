"""Qualify an owned-particle MPI replay against live replicated CASS frames."""

import argparse
import json
from pathlib import Path

import numpy as np
from mpi4py import MPI
from particula.coupling.eamxx_split import (
    SEED_MASS,
    advance_positions,
    cell_ids,
    mix_positions,
)

ROW = np.dtype(
    [
        ("id", "i8"),
        ("p", "f8", 3),
        ("weight", "f8"),
        ("mass", "f8"),
        ("inert", "f8"),
    ]
)
CUT = 13  # Frame after release; crosses the same time as the live checkpoint.


def owners(f, cells, size):
    """Use the recorded live two-rank partition or a new x-stripe layout."""
    nx, ny, nz = f["pressure"].shape
    col = cells // nz
    if size == 2:
        return f["column_owner"].ravel()[col]
    return (col // ny) * size // nx


def route(comm, rows, destination):
    """Hand off entire rows and remove each outgoing copy from its source."""
    pieces = comm.alltoall(
        [rows[destination == rank] for rank in range(comm.size)]
    )
    return np.concatenate(pieces)


def uptake(comm, rows, f):
    """Collect area by cell, then allocate uptake to locally owned particles."""
    air = f["air"]
    cells = cell_ids(rows["p"], f["interfaces"])
    share = np.cbrt(rows["mass"] / SEED_MASS) ** 2
    local = np.bincount(
        cells, weights=rows["weight"] * share, minlength=air.size
    ).astype(np.float64, copy=False)
    area = np.empty_like(local)
    comm.Allreduce(local, area, op=MPI.SUM)
    gain = (
        -np.expm1(
            -float(f["config"][0]) * float(f["dt"]) * area / (air.ravel() * 1e8)
        )
        * f["gas_in"].ravel()
    )
    rows["mass"] += gain[cells] * share / area[cells]
    np.testing.assert_allclose(gain, f["gain"].ravel(), rtol=2e-13, atol=0)


def verify(comm, rows, f, initial_inert):
    """Verify identities, ownership, position, number and material."""
    local_cells = cell_ids(rows["p"], f["interfaces"])
    np.testing.assert_array_equal(
        owners(f, local_cells, comm.size), np.full(len(rows), comm.rank)
    )
    pieces = comm.gather(rows, root=0)
    if comm.rank != 0:
        return 0.0
    ordered = np.sort(np.concatenate(pieces), order="id")
    np.testing.assert_array_equal(ordered["id"], np.arange(len(f["count"])))
    np.testing.assert_array_equal(ordered["weight"], f["count"])
    np.testing.assert_array_equal(ordered["p"], f["position"])
    np.testing.assert_array_equal(ordered["inert"], initial_inert)
    np.testing.assert_allclose(
        ordered["mass"] - ordered["inert"],
        f["mass"] - initial_inert,
        rtol=5e-13,
        atol=0,
    )
    return float(np.max(abs(ordered["mass"] / f["mass"] - 1)))


def initialize(comm, folder, frames, mode, seed):
    """Release owned particles or read the pending checkpoint shards."""
    with np.load(frames[0]) as f:
        n = len(f["count"])
        inert = f["mass"] * np.where(np.arange(n) % 2 == 0, 0.2, 0.7)
        if mode == "continuous":
            if comm.size != 2:
                raise ValueError("start continuous reference on two ranks")
            if comm.rank == 0:
                folder.mkdir()
            comm.Barrier()
            all_ids = np.arange(n)
            take = owners(f, f["cells"], comm.size) == comm.rank
            rows = np.empty(take.sum(), dtype=ROW)
            for key, values in (
                ("id", all_ids),
                ("p", f["position"]),
                ("weight", f["count"]),
                ("mass", f["mass"]),
                ("inert", inert),
            ):
                rows[key] = values[take]
            start = 0
        else:
            meta = json.loads((folder / "manifest.json").read_text())
            if meta != dict(
                frame=CUT,
                stamp=frames[CUT].stem[6:],
                seed=seed,
                count=n,
                shards=2,
                phase="before_handoff_and_uptake",
            ):
                raise ValueError("incompatible fixed-flow checkpoint")
            shards = [
                np.load(folder / f"rank-{k}.npy")
                for k in range(comm.rank, 2, comm.size)
            ]
            rows = np.concatenate(shards) if shards else np.empty(0, dtype=ROW)
            start = CUT
    return n, inert, rows, start


def main():
    """Checkpoint before handoff and uptake on a crossing step."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("mode", choices=("continuous", "resume"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    comm = MPI.COMM_WORLD
    folder = args.output or args.root / "mpi-pending"
    frames = sorted((args.root / "state-active").glob("split-*.npz"))
    if len(frames) != 61:
        raise ValueError("expected 61 completed live frames")
    seed = 11
    n, inert, rows, start = initialize(comm, folder, frames, args.mode, seed)
    previous = None
    max_mass_error = 0.0
    moves = 0
    pending = None
    for i in range(start, len(frames)):
        with np.load(frames[i]) as f:
            current = f["pressure"], f["velocity"]
            if previous is not None:
                rows["p"] = advance_positions(
                    rows["p"], previous, current, 100, 25
                )
                mix_positions(
                    rows["p"],
                    current[0],
                    f["interfaces"],
                    f["pressure_diffusivity"],
                    100,
                    seed,
                    str(f["timestamp"]),
                    particle_ids=rows["id"],
                )
            cells = cell_ids(rows["p"], f["interfaces"])
            dest = owners(f, cells, comm.size)
            movers = comm.allreduce(int(np.count_nonzero(dest != comm.rank)))
            if i == CUT and args.mode == "continuous":
                pending = movers
                if pending == 0:
                    raise AssertionError("no crossing pending at checkpoint")
                np.save(folder / f"rank-{comm.rank}.npy", rows)
                comm.Barrier()
                if comm.rank == 0:
                    (folder / "manifest.json").write_text(
                        json.dumps(
                            dict(
                                frame=CUT,
                                stamp=str(f["timestamp"]),
                                seed=seed,
                                count=n,
                                shards=2,
                                phase="before_handoff_and_uptake",
                            )
                        )
                    )
            moves += movers
            rows = route(comm, rows, dest)
            if i:
                uptake(comm, rows, f)
            max_mass_error = max(max_mass_error, verify(comm, rows, f, inert))
            previous = current
    if comm.rank == 0:
        result = dict(
            ranks=comm.size,
            verified_frames=len(frames) - start,
            particles=n,
            mode=args.mode,
            migration_sends=moves,
            pending_at_checkpoint=pending,
            max_relative_particle_mass_difference=max_mass_error,
            positions_and_ids_exact=True,
        )
        (folder / f"{args.mode}-{comm.size}.json").write_text(
            json.dumps(result, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
