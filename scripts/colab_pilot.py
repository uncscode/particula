"""Opt-in prepared CUDA pilot and independent final-state analyses."""

import argparse
import hashlib
import json
import platform
import re
from pathlib import Path
from runpy import run_path

import numpy as np

UNITS = {
    "masses": "kg per particle",
    "population": "count per slot",
    "density": "kg m^-3 material",
    "charge": "elementary charge",
    "volume": "m^3 air",
    "temperature": "K",
    "pressure": "Pa",
    "saturation_ratio": "1",
    "concentration": "kg m^-3 air",
    "molar_mass": "kg mol^-1",
    "partitioning": "boolean",
}


def _save(path: str, value: dict) -> None:
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, allow_nan=False, sort_keys=True)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _array(data: dict, field: str, shape: tuple[int, ...]) -> np.ndarray:
    values = np.asarray(data[field])
    if (
        values.shape != shape
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
        or (field != "charge" and np.any(values < 0))
    ):
        raise ValueError(f"Invalid {field}")
    return values.astype(np.float64)


def _validate(snapshot: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Check the prepared tutorial's axes, species and resolved slot state."""
    if (
        snapshot["schema_version"] != "1"
        or snapshot["units"] != UNITS
        or snapshot["distribution"] != "particle_resolved"
        or snapshot["materials"] != ["water", "dry"]
        or snapshot["gas"] != ["inert", "tracer", "water"]
    ):
        raise ValueError("Unexpected snapshot semantics")
    data = snapshot["arrays"]
    masses = _array(data, "masses", (8, 1024, 2))
    counts = _array(data, "population", (8, 1024))
    charge = _array(data, "charge", (8, 1024))
    volume = _array(data, "volume", (8,))
    density = _array(data, "density", (2,))
    if np.any(volume <= 0) or np.any(density <= 0):
        raise ValueError("Expected positive volumes and densities")
    for field, shape in (
        ("temperature", (8,)),
        ("pressure", (8,)),
        ("molar_mass", (3,)),
    ):
        if np.any(_array(data, field, shape) <= 0):
            raise ValueError(f"Expected positive {field}")
    for field in ("concentration", "saturation_ratio"):
        _array(data, field, (8, 3))
    if data["partitioning"] != [False, False, True]:
        raise ValueError("Unexpected gas partitioning")
    active = counts > 0
    if not active.any() or masses[~active].any() or charge[~active].any():
        raise ValueError("Invalid inactive slot or empty simulation")
    radius = np.cbrt(3 / (4 * np.pi) * (masses / density).sum(axis=2))
    if not np.isfinite(radius).all() or np.any(radius[active] <= 0):
        raise ValueError("Invalid active radius")
    return radius, counts, volume


def simulate() -> None:
    """Run every original tutorial check before saving its final snapshot."""
    import matplotlib.pyplot as plt
    import particula
    import warp as wp

    tutorial = Path("tutorial.txt")
    if not wp.is_cuda_available() or not wp.get_device("cuda:0").is_cuda:
        raise RuntimeError("This pilot requires cuda:0")
    final = run_path(str(tutorial))["run_example"]()
    wp.synchronize_device("cuda:0")
    plt.close("all")
    arrays = {}
    for owner, fields in (
        (final.particles, "masses population density charge volume"),
        (final.environment, "temperature pressure saturation_ratio"),
        (final.gas, "concentration molar_mass partitioning"),
    ):
        for field in fields.split():
            arrays[field] = getattr(owner, field).tolist()
    snapshot = {
        "schema_version": "1",
        "arrays": arrays,
        "units": UNITS,
        "gas": list(final.gas.name),
        "materials": ["water", "dry"],
        "distribution": final.particles.distribution_type,
        "time_s": 0.003,
        "device": "cuda:0",
        "gpu": wp.get_device("cuda:0").name,
        "tutorial_sha256": _sha(tutorial),
        "wrapper_sha256": _sha(Path(__file__)),
        "versions": {
            "particula": particula.__version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "warp": wp.__version__,
        },
        "checks": [
            "water_after_dilution",
            "refinement",
            "unchanged_input",
            "condensation",
            "exact_continuation",
        ],
    }
    _validate(snapshot)
    _save("final.json", snapshot)


def _plot(product: dict, path: str) -> None:
    import matplotlib.pyplot as plt

    edges = np.asarray(product["edges_m"])
    fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
    for box, values in enumerate(product["bin_density_m3"], 1):
        ax.stairs(
            values / np.diff(np.log10(edges)), edges * 1e9, label=str(box)
        )
    ax.set(
        xscale="log",
        xlabel="Radius (nm)",
        ylabel=r"$dN/d\log_{10}r$ (m$^{-3}$)",
        title=f"Final resolved counts · {product['bins']} bins",
    )
    ax.legend(title="Box", ncol=2)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def analyze(bins: int) -> None:
    """Bin particle radii in metres and check density in every box."""
    source = Path("final.json").read_bytes()
    radius, counts, volume = _validate(json.loads(source))
    active = radius[counts > 0]
    edges = np.geomspace(active.min() * 0.99, active.max() * 1.01, bins + 1)
    histogram = np.array(
        [
            np.histogram(r[n > 0], edges, weights=n[n > 0] / v)[0]
            for r, n, v in zip(radius, counts, volume, strict=True)
        ]
    )
    expected = counts.sum(axis=1) / volume
    np.testing.assert_allclose(
        histogram.sum(axis=1), expected, rtol=1e-12, atol=0
    )
    product = {
        "source_sha256": hashlib.sha256(source).hexdigest(),
        "bins": bins,
        "edges_m": edges.tolist(),
        "bin_density_m3": histogram.tolist(),
        "number_density_m3": expected.tolist(),
        "volume_m3": volume.tolist(),
    }
    _save(f"bins-{bins}.json", product)
    _plot(product, f"bins-{bins}.png")


def compare() -> None:
    """Compare all eight boxes and rebuild a plot from just the coarse bins."""
    coarse, fine = (
        json.loads(Path(f"bins-{n}.json").read_bytes()) for n in (32, 64)
    )
    if (
        not re.fullmatch("[0-9a-f]{64}", coarse["source_sha256"])
        or coarse["source_sha256"] != fine["source_sha256"]
    ):
        raise ValueError("Expected two analyses of the same simulation")
    for item, bins in ((coarse, 32), (fine, 64)):
        values = _array(item, "bin_density_m3", (8, bins))
        edges = _array(item, "edges_m", (bins + 1,))
        totals = _array(item, "number_density_m3", (8,))
        volume = _array(item, "volume_m3", (8,))
        if (
            item["bins"] != bins
            or np.any(volume <= 0)
            or edges[0] <= 0
            or np.any(np.diff(edges) <= 0)
        ):
            raise ValueError("Invalid histogram grid or volumes")
        np.testing.assert_allclose(
            values.sum(axis=1), totals, rtol=1e-12, atol=0
        )
    for field in ("number_density_m3", "volume_m3"):
        np.testing.assert_array_equal(coarse[field], fine[field])
    np.testing.assert_allclose(
        coarse["edges_m"], fine["edges_m"][::2], rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        coarse["bin_density_m3"],
        np.asarray(fine["bin_density_m3"]).reshape(8, 32, 2).sum(axis=2),
        rtol=1e-12,
        atol=0,
    )
    _plot(coarse, "rebuilt.png")
    print(
        json.dumps(
            {
                "source_sha256": coarse["source_sha256"],
                "number_density_m3": coarse["number_density_m3"],
            }
        )
    )


def main() -> None:
    """Select one explicit stage in a fresh, noninteractive process."""
    import matplotlib

    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("simulate", "32", "64", "compare"))
    stage = parser.parse_args().stage
    if stage == "simulate":
        simulate()
    elif stage == "compare":
        compare()
    else:
        analyze(int(stage))


if __name__ == "__main__":
    main()
