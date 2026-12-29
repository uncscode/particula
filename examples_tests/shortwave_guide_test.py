"""Exercise the photon conversion in the solar flux guide."""

from pathlib import Path

import numpy as np


def test_actinic_photon_conversion():
    """Compare photons per cm² per second per nm with a known beam."""
    page = (
        Path(__file__).resolve().parents[1] / "docs/guide/optics/solar-flux.md"
    )
    section = page.read_text().split("## Convert actinic flux to photons")[1]
    snippet = section.split("```python\n")[1].split("```")[0]
    namespace = {}
    exec(compile(snippet, str(page), "exec"), namespace)  # noqa: S102
    # The direct-normal beam supplies 2 W/m²/nm at each wavelength.
    photon_j = 6.62607015e-34 * 299792458 / np.array([350e-9, 400e-9])
    np.testing.assert_allclose(
        namespace["photons_cm2_s_nm"] * photon_j, 2e-4, rtol=1e-14
    )
