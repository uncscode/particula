"""Exercise the CPU shortwave calculations in the solar flux guide."""

from pathlib import Path

import numpy as np


def _run_example(heading):
    page = (
        Path(__file__).resolve().parents[1] / "docs/guide/optics/solar-flux.md"
    )
    section = page.read_text().split(heading)[1]
    snippet = section.split("```python\n")[1].split("```")[0]
    namespace = {}
    exec(compile(snippet, str(page), "exec"), namespace)  # noqa: S102
    return namespace


def test_ground_sky_radiance():
    """Check the reported brightness against the thin-layer limit."""
    result = _run_example("## Look up at the sky from the ground")["result"]
    np.testing.assert_allclose(result.sky_radiance, [5.7517e-5], rtol=1e-3)


def test_actinic_photon_conversion():
    """Compare photons per cm² per second per nm with a known beam."""
    namespace = _run_example("## Convert actinic flux to photons")
    # The direct-normal beam supplies 2 W/m²/nm at each wavelength.
    photon_j = 6.62607015e-34 * 299792458 / np.array([350e-9, 400e-9])
    np.testing.assert_allclose(
        namespace["photons_cm2_s_nm"] * photon_j, 2e-4, rtol=1e-14
    )
