"""Exercise the manual pilot without a device or provider."""

import hashlib
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scripts import colab_pilot


@pytest.fixture
def simulation(tmp_path, monkeypatch):
    """Supply a detached synthetic state and intercept only CUDA and execution."""
    pytest.importorskip("matplotlib")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tutorial.txt").write_text("synthetic")
    boxes = np.arange(1, 9)
    radii = np.linspace(1e-8, 1e-7, 1023)[None, :] * np.ones((8, 1))
    radii[:, 1:-1] *= 1 - boxes[:, None] * 0.001
    radii = np.pad(radii, ((0, 0), (0, 1)))
    counts = np.broadcast_to(boxes[:, None], radii.shape).astype(float)
    counts[:, -1] = 0
    counts[:, 1] += 3
    # Material volume fractions are 1/4 and 3/4 at distinct densities.
    masses = 4 * np.pi / 3 * radii[..., None] ** 3 * np.array([250.0, 1500.0])
    particles = SimpleNamespace(
        volume=boxes**2 * 0.25,
        population=counts,
        masses=masses,
        density=np.array([1000.0, 2000.0]),
        charge=np.zeros_like(counts),
        distribution_type="particle_resolved",
    )
    gas = SimpleNamespace(
        name=["inert", "tracer", "water"],
        concentration=np.ones((8, 3)),
        molar_mass=np.array([0.028, 0.2, 0.018]),
        partitioning=np.array([False, False, True]),
    )
    environment = SimpleNamespace(
        pressure=np.full(8, 101325),
        temperature=np.full(8, 288),
        saturation_ratio=np.ones((8, 3)),
    )
    state = SimpleNamespace(
        particles=particles, gas=gas, environment=environment
    )
    warp = SimpleNamespace(
        is_cuda_available=lambda: True,
        get_device=lambda key: SimpleNamespace(
            is_cuda=key == "cuda:0", name="synthetic"
        ),
        synchronize_device=lambda key: None,
        __version__="synthetic",
    )
    monkeypatch.setitem(sys.modules, "warp", warp)
    monkeypatch.setattr(
        colab_pilot, "run_path", lambda path: {"run_example": lambda: state}
    )
    return state, radii


def test_saved_analyses(tmp_path, simulation, monkeypatch):
    """Compare both fresh processes against independently defined radii."""
    state, radii = simulation
    p = state.particles
    colab_pilot.simulate()
    source = tmp_path / "final.json"
    snapshot = json.loads(source.read_bytes())
    assert snapshot["gpu"] == "synthetic"
    np.testing.assert_array_equal(snapshot["arrays"]["masses"], p.masses)
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    for stage in ("32", "64", "compare"):
        subprocess.run(  # noqa: S603
            [sys.executable, colab_pilot.__file__, stage],
            cwd=tmp_path,
            check=True,
        )
    for n in (32, 64):
        product = json.loads((tmp_path / f"bins-{n}.json").read_bytes())
        assert product["source_sha256"] == sha and product["bins"] == n
        np.testing.assert_array_equal(product["volume_m3"], p.volume)
        np.testing.assert_allclose(
            product["number_density_m3"], p.population.sum(axis=1) / p.volume
        )
        edges = np.geomspace(9.9e-9, 101e-9, n + 1)
        np.testing.assert_allclose(
            product["edges_m"], edges, rtol=1e-14, atol=0
        )
        for box in range(8):
            expected = np.histogram(
                radii[box], edges, weights=p.population[box]
            )[0]
            np.testing.assert_allclose(
                product["bin_density_m3"][box],
                expected / p.volume[box],
                rtol=1e-12,
                atol=0,
            )
        assert (tmp_path / f"bins-{n}.png").read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "rebuilt.png").stat().st_size > 0
    assert hashlib.sha256(source.read_bytes()).hexdigest() == sha
    monkeypatch.setattr(
        colab_pilot, "_plot", lambda *args: pytest.fail("bad product plotted")
    )
    for field, broken in (
        ("volume_m3", [-1] * 8),
        ("volume_m3", [1] * 8),
        ("number_density_m3", [-999] * 8),
        ("number_density_m3", [1] * 8),
        ("edges_m", [1] * 65),
        ("edges_m", [0] * 65),
        ("bin_density_m3", [[-1] * 64] * 8),
        ("bin_density_m3", [[float("nan")] * 64] * 8),
        ("bin_density_m3", [[1] * 64] * 7),
    ):
        (tmp_path / "bins-64.json").write_text(
            json.dumps({**product, field: broken})
        )
        with pytest.raises((ValueError, AssertionError)):
            colab_pilot.compare()


def test_no_cuda(simulation, tmp_path):
    """A CPU-only environment must refuse the pilot before running science."""
    sys.modules["warp"].is_cuda_available = lambda: False
    with pytest.raises(RuntimeError, match="cuda:0"):
        colab_pilot.simulate()
    assert not (tmp_path / "final.json").exists()


@pytest.mark.parametrize(
    "field",
    [
        "distribution",
        "gas",
        "species",
        "density",
        "counts",
        "volume",
        "charge",
        "inactive",
        "empty",
        "negative",
    ],
)
def test_invalid_snapshot(simulation, tmp_path, field):
    """Never label invalid arrays as a successful CUDA snapshot."""
    state, _ = simulation
    p = state.particles
    if field == "distribution":
        p.distribution_type = "discrete"
    elif field == "gas":
        state.gas.name.reverse()
    elif field == "species":
        p.masses = p.masses[..., :1]
    elif field == "density":
        p.density = p.density[:1]
    elif field == "counts":
        p.population[0, 0] = -1
    elif field == "volume":
        p.volume[0] = np.inf
    elif field == "charge":
        p.charge[0, -1] = 1
    elif field == "inactive":
        p.population[0, 0] = 0
    elif field == "empty":
        p.masses[0, 0] = 0
    else:
        p.masses[0, 0, 1] = -1
    with pytest.raises(ValueError):
        colab_pilot.simulate()
    assert not (tmp_path / "final.json").exists()
