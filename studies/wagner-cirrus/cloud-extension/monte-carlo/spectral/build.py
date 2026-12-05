# %% Native ice-sphere extinction efficiency for direct transmission at 804 nm.
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from particula.optics import get_mie_efficiencies

HERE = Path(__file__).resolve().parent
WAVE_UM = 0.804
knots = np.loadtxt(
    HERE / "../../optics/index-knots.csv", delimiter=",", skiprows=1
)
INDEX = complex(
    np.interp(np.log(WAVE_UM), np.log(knots[:, 0]), knots[:, 1]),
    np.exp(
        np.interp(np.log(WAVE_UM), np.log(knots[:, 0]), np.log(knots[:, 2]))
    ),
)


def native(radii_um):
    radii_um = np.asarray(radii_um, dtype=float)
    return get_mie_efficiencies(
        radii_um * 1e-6, WAVE_UM * 1e-6, INDEX
    ).extinction


def evaluate(radii_um, workers):
    chunks = np.array_split(radii_um, (len(radii_um) + 31) // 32)
    with ProcessPoolExecutor(workers) as pool:
        return np.concatenate(list(pool.map(native, chunks)))


def build(workers):
    r = np.concatenate(
        (
            [0.0],
            np.linspace(0.001, 0.1, 100),
            np.linspace(0.11, 10.0, 990),
            np.linspace(10.0025, 70.0, 24000),
            np.linspace(70.025, 150.0, 3200),
            np.linspace(150.0625, 500.0, 5600),
        )
    )
    q = np.concatenate(([0.0], evaluate(r[1:], workers)))
    assert (
        np.all(np.isfinite(q)) and np.all(q[1:] > 0) and np.all(np.diff(r) > 0)
    )
    destination = HERE / "qext.csv"
    temporary = destination.with_suffix(".tmp")
    np.savetxt(
        temporary,
        np.column_stack([r, q]),
        header="radius_um,qext",
        comments="",
        delimiter=",",
        fmt=["%.8f", "%.16g"],
    )
    temporary.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    build(parser.parse_args().workers)
