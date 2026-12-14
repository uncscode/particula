"""Opt-in prepared CUDA pilot and independent final-state analyses."""

import argparse
import hashlib
import json
import platform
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
    _save(
        "final.json",
        {
            "schema_version": "1",
            "arrays": arrays,
            "units": UNITS,
            "gas": list(final.gas.name),
            "materials": ["water", "dry"],
            "distribution": "particle_resolved",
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
        },
    )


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
    snapshot = json.loads(source)
    if (
        snapshot["units"] != UNITS
        or snapshot["distribution"] != "particle_resolved"
        or snapshot["materials"] != ["water", "dry"]
        or snapshot["gas"] != ["inert", "tracer", "water"]
    ):
        raise ValueError("Unexpected snapshot semantics")
    data = snapshot["arrays"]
    masses = np.asarray(data["masses"])
    counts = np.asarray(data["population"])
    volume = np.asarray(data["volume"])
    if (
        masses.shape != (8, 1024, 2)
        or counts.shape != (8, 1024)
        or volume.shape != (8,)
        or np.any(volume <= 0)
    ):
        raise ValueError("Unexpected snapshot axes or volumes")
    radius = np.cbrt(3 / (4 * np.pi) * (masses / data["density"]).sum(axis=2))
    edges = np.geomspace(radius.min() * 0.99, radius.max() * 1.01, bins + 1)
    histogram = np.array(
        [
            np.histogram(r, edges, weights=n / v)[0]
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
    if coarse["source_sha256"] != fine["source_sha256"] or (
        coarse["bins"],
        fine["bins"],
    ) != (32, 64):
        raise ValueError("Expected two analyses of the same simulation")
    for item in (coarse, fine):
        values = np.asarray(item["bin_density_m3"])
        if values.shape != (8, item["bins"]):
            raise ValueError("Incomplete histogram")
        np.testing.assert_allclose(
            values.sum(axis=1), coarse["number_density_m3"], rtol=1e-12, atol=0
        )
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
