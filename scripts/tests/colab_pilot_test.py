"""Exercise the two manual analyses without a device or provider."""

import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest
from scripts import colab_pilot


def test_saved_analyses(tmp_path):
    """Both processes normalize independent synthetic counts by each volume."""
    pytest.importorskip("matplotlib")
    volumes = np.arange(1, 9) * 0.25
    counts = np.arange(1, 9)[:, None] * np.ones((8, 1024))
    radii = np.tile(np.linspace(1e-8, 1e-7, 1024), (8, 1))
    masses = 4 * np.pi / 3 * radii[..., None] ** 3 * np.array([500.0, 500.0])
    source = tmp_path / "final.json"
    source.write_text(
        json.dumps(
            {
                "units": colab_pilot.UNITS,
                "distribution": "particle_resolved",
                "gas": ["inert", "tracer", "water"],
                "materials": ["water", "dry"],
                "arrays": {
                    "volume": volumes.tolist(),
                    "population": counts.tolist(),
                    "masses": masses.tolist(),
                    "density": [1000.0, 1000.0],
                },
            }
        )
    )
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
        np.testing.assert_allclose(product["number_density_m3"], [4096] * 8)
        assert (tmp_path / f"bins-{n}.png").read_bytes().startswith(b"\x89PNG")
    assert (tmp_path / "rebuilt.png").stat().st_size > 0
    assert hashlib.sha256(source.read_bytes()).hexdigest() == sha
