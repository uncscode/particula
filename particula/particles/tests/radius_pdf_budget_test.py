"""Radius PDF budgets for synthetic boxes with different compositions."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula import Aerosol
from particula.execution.recording import Recorder
from particula.gas import EnvironmentData, GasData
from particula.particles import ParticleData
from particula.particles._population import number_density_weights

# A 10 nm sphere of the lighter material, in kg. A few dozen binary64
# roundoff units allow for cubing, differencing and summing four products.
_MASS = 4 * np.pi / 3 * 1000 * 1e-24
_RTOL = 1e-14


@pytest.fixture
def pdf():
    """Synthetic 10, 20, 50 and 90 nm spheres with additive volumes."""
    radii = np.array([1, 2, 5, 9]) * 1e-8
    light = np.array([[1, 0, 0, 1], [0, 1, 0, 0.5]])
    fractions = np.stack([light, 1 - light], axis=-1)
    density = np.array([1000.0, 2000.0])
    return ParticleData(
        masses=4 * np.pi / 3 * radii[None, :, None] ** 3 * fractions * density,
        population=np.array([[4, 1, 0, 3], [0, 3, 2, 1]]) * 1e8,
        charge=np.zeros((2, 4)),
        density=density,
        volume=np.array([0.25, 2.0]),
        distribution_type="continuous_pdf",
        radius_grid=radii,
    )


def test_node_contributions_keep_each_box_support(pdf):
    """Integrate one triangular basis function at a time.

    Particula (2026), distribution and volume rules, synthetic PDFs.
    https://github.com/uncscode/particula/blob/51209eb330bd08c04cbf580464275c1d5162e4b9/docs/guide/data-model/construction.md#distribution-and-volume-rules
    In 10 nm units each hat has half its base as area, giving widths
    (0.5, 2, 3.5, 2). The raw counts (2,2,0,6) and (0,6,7,2)
    become the following contributions in m^-3 after division by V.
    """
    assert_allclose(
        number_density_weights(pdf),
        [[8, 8, 0, 24], [0, 3, 3.5, 1]],
        rtol=_RTOL,
        atol=0,
    )


def test_number_integrates_only_the_measured_interval(pdf):
    """Move an interior knot on two piecewise linear profiles.

    Particula (2026), distribution and volume rules, synthetic PDFs.
    https://github.com/uncscode/particula/blob/51209eb330bd08c04cbf580464275c1d5162e4b9/docs/guide/data-model/construction.md#distribution-and-volume-rules
    From 10 to 90 nm a ramp from 1e8 to 9e8 m^-1 has mean 5e8 m^-1
    and area 40 particles. A tent peaking at 4e8 m^-1 at 50 nm has
    area 16. Moving the interior knots must preserve both areas.
    Extending the ramp linearly to zero radius would add 0.5 particles.
    """
    for knots in ([10, 20, 50, 90], [10, 50, 85, 90]):
        radius = np.array(knots, dtype=float)
        pdf.masses *= (radius * 1e-9 / pdf.radius_grid)[None, :, None] ** 3
        pdf.radius_grid = radius * 1e-9
        pdf.population[:] = np.array([radius, 40 - abs(radius - 50)]) * 1e7
        assert_allclose(pdf.number_density, [160, 8], rtol=_RTOL, atol=0)


def test_mass_density_resolves_different_mixtures_at_equal_radius(pdf):
    """Sum the two synthetic material contributions independently.

    Particula (2026), spherical masses and distribution and volume rules.
    https://github.com/uncscode/particula/blob/51209eb330bd08c04cbf580464275c1d5162e4b9/docs/guide/data-model/construction.md#distribution-and-volume-rules
    In light 10 nm sphere masses per m^3 the first box gives
    (8 + 24*729, 8*2*8). The second gives (3*8 + 729/2,
    3.5*2*125 + 729) since its last sphere is half heavy by volume.
    """
    assert_allclose(
        pdf.species_mass_density,
        _MASS * np.array([[17504, 128], [388.5, 1604]]),
        rtol=_RTOL,
        atol=0,
    )


def test_expansion_preserves_each_material_inventory(pdf):
    """Change air volume without adding or removing particles.

    Particula (2026), distribution and volume rules, synthetic PDFs.
    https://github.com/uncscode/particula/blob/51209eb330bd08c04cbf580464275c1d5162e4b9/docs/guide/data-model/construction.md#distribution-and-volume-rules
    The raw hat counts give (2 + 6*729, 2*2*8) light sphere masses
    in box one and (6*8 + 729, 7*2*125 + 2*729) in box two. Extensive
    kg must survive unequal expansion and compression of the carrier.
    """
    expected = _MASS * np.array([[4376, 32], [777, 3208]])
    assert_allclose(pdf.species_mass_inventory, expected, rtol=_RTOL, atol=0)
    pdf.volume[:] = [1.5, 0.125]
    assert_allclose(pdf.species_mass_inventory, expected, rtol=_RTOL, atol=0)


@pytest.fixture
def aerosol(pdf):
    """Add an empty tracer gas to both synthetic samples."""
    return Aerosol(
        particles=pdf,
        gas=GasData(
            ["tracer"], np.array([0.1]), np.zeros((2, 1)), np.array([False])
        ),
        environment=EnvironmentData(
            [298.15] * 2, [101325.0] * 2, np.zeros((2, 1))
        ),
    )


def test_recorded_pdf_follows_air_volume_at_each_time(aerosol):
    """Recover counts from each synthetic observation independently.

    Particula (2026), recover number density from a saved radius PDF.
    https://github.com/uncscode/particula/blob/51209eb330bd08c04cbf580464275c1d5162e4b9/docs/guide/getting-started/recording-restart.md#recover-number-density-from-a-saved-radius-pdf
    The three panel areas are (2.5,1.5,6) and (1.5,7.5,6) particles.
    At 3 s the first box loses two particles from the last node
    and the second gains four at 20 nm. Divide the new counts (8,19)
    by their new volumes (2,0.5) m^3.
    """
    recorder = Recorder(("particle_population", "number_density"))
    raw = aerosol.particles.population.copy()
    recorder.record(0.0, aerosol)
    aerosol.particles.volume[:] = [2, 0.5]
    updated = np.array([[4, 1, 0, 2], [0, 5, 2, 1]]) * 1e8
    aerosol.particles.population[:] = updated
    recorder.record(3.0, aerosol)
    aerosol.particles.population[:] = 0
    rows = recorder.arrays()
    assert_array_equal(rows["time"], [0, 3])
    assert_array_equal(rows["volume"], [[0.25, 2], [2, 0.5]])
    assert_array_equal(rows["particle_population"], [raw, updated])
    assert_allclose(
        rows["number_density"], [[40, 7.5], [4, 38]], rtol=_RTOL, atol=0
    )


def test_saved_pdf_requires_the_same_physical_grid(aerosol):
    """Reject a new radius scale even when synthetic counts agree.

    Particula (2026), recover number density from a saved radius PDF.
    https://github.com/uncscode/particula/blob/51209eb330bd08c04cbf580464275c1d5162e4b9/docs/guide/getting-started/recording-restart.md#recover-number-density-from-a-saved-radius-pdf
    Stretching radius twofold halves dN/dr (m^-1) at fixed count.
    Integrating the new row on the old grid would lose half the particles.
    """
    recorder = Recorder(("particle_population",))
    recorder.record(0.0, aerosol)
    pdf = aerosol.particles
    grid = pdf.radius_grid.copy()
    pdf.radius_grid *= 2
    pdf.masses *= 8
    pdf.population /= 2
    assert_array_equal(recorder.metadata["radius_grid_m"], grid)
    assert (
        recorder.metadata["observables"]["particle_population"]["unit"]
        == "m^-1"
    )
    with pytest.raises(ValueError, match="provenance"):
        recorder.record(1.0, aerosol)
    assert_array_equal(recorder.arrays()["time"], [0.0])
