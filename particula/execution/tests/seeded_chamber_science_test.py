"""Analytical tests of seeded-chamber physics and instrument likelihoods."""

# ruff: noqa: E402  # Check the optional Warp dependency before kernel imports.
import numpy as np
import pytest

wp = pytest.importorskip("warp")
from particula.dynamics.chemistry.observations import ObservationSeries
from particula.execution import _discovery_trajectory as chamber
from particula.execution import chamber_observation as instrument

pytestmark = pytest.mark.warp

# Allow fp64 rounding in transcendental functions and their adjoints. No
# absolute floor, since the smaller constituent volumes are below 1e-12.
RTOL = 5e-14


@pytest.fixture(params=["cpu", pytest.param("cuda:0", marks=pytest.mark.cuda)])
def device(request):
    """Keep allocation, launch and adjoints on the same device."""
    if request.param == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    with wp.ScopedDevice(request.param):
        yield


def _real(values, *, grad=False):
    return wp.array(
        np.asarray(values, dtype=np.float64),
        dtype=wp.float64,
        requires_grad=grad,
    )


def _indices(values):
    return wp.array(values, dtype=wp.int32)


def test_initialize_lognormal_volume_shares(device):
    """Recover equal counts and unequal constituent volumes from moles.

    NIST/SEMATECH (2012), e-Handbook §1.3.6.6.9, percent point function,
    https://doi.org/10.18434/M32189. For synthetic log-diameter scores
    -1, 0, 1 and geometric SD 2, the radii are 25, 50, 100 nm. Each
    cohort's summed constituent volumes must fill 2e9 spheres per m³.
    The gas dose starts entirely in air with no deposits or withdrawals.
    """
    # A sentinel distinguishes a missed write from an intentional zero.
    state = wp.full((4, 7), -1.0, dtype=wp.float64)
    molar_volumes = np.array([5e-5, 1e-4])  # m³/mol
    wp.launch(
        chamber.initialize,
        state.shape,
        [
            _real([3e-8, 0, 0]),
            _real([6e9, 100e-9, 2, 0]),
            _real([-1, 0, 1]),
            _real([0, 0.25, 0.75]),
            _real([0, *molar_volumes]),
            state,
        ],
    )
    rows = state.numpy()
    np.testing.assert_array_equal(rows[0], [3e-8, 0, 0, 0, 0, 0, 0])
    np.testing.assert_array_equal(rows[1:, 0], 0)
    np.testing.assert_array_equal(rows[1:, 3:6], 0)
    np.testing.assert_array_equal(rows[1:, -1], 2e9)
    radii = np.array([25, 50, 100]) * 1e-9
    volume = 2e9 * (4 * np.pi / 3) * radii**3
    np.testing.assert_allclose(
        rows[1:, 1:3] * molar_volumes,
        volume[:, None] * [0.25, 0.75],
        rtol=RTOL,
        atol=0,
    )


def test_inventory_excludes_deposits(device):
    """Distinguish equal suspended volumes from equal molar loadings.

    IUPAC (2025), 'molar', https://doi.org/10.1351/goldbook.M03971.
    In these synthetic cohorts, 2 mol of A occupy the volume of 1 mol
    of B. Both have 6e-12 m³/m³ suspended, even though their moles per
    m³ and the amounts already on the wall differ.
    """
    state = _real(
        [
            [0, 0, 0, 0, 0],
            [4e-8, 1e-8, 9e-8, 0, 3e9],
            [2e-8, 2e-8, 0, 7e-8, 5e9],
        ]
    )
    bulk = wp.empty((2, 4), dtype=wp.float64)
    wp.launch(chamber.inventory, 2, [state, _real([1e-4, 2e-4]), bulk])
    np.testing.assert_allclose(
        bulk.numpy()[:, [0, 1, 3]],
        [[6e-12, 3e9, 5e-8], [6e-12, 5e9, 4e-8]],
        rtol=RTOL,
        atol=0,
    )


def test_geometry_diameter_elasticities(device):
    """Check opposite diameter sensitivities to volume and number.

    Particula developers (2026), seeded-chamber model and seed units,
    https://github.com/uncscode/particula/blob/bcca458bfb18daf3d9377fb6ac472297c8285473/docs/guide/processes/resolved-chemistry.md#differentiate-a-candidate-mechanism-through-a-seeded-chamber
    For synthetic spheres V = N (4π/3) r³ per m³. Log differentiation
    gives d ln(2r) = (d ln V - d ln N)/3 for independent inputs.
    """
    number, radius = 2e9, 60e-9
    volume = number * (4 * np.pi / 3) * radius**3
    inventory = _real([[volume, number, 0, 1e-8]], grad=True)
    bulk = wp.full((1, 4), -1.0, dtype=wp.float64, requires_grad=True)
    with wp.Tape() as tape:
        wp.launch(chamber.geometry, 1, [inventory, bulk])
    np.testing.assert_allclose(
        bulk.numpy()[0], [volume, number, 2 * radius, 1e-8], rtol=RTOL, atol=0
    )
    tape.backward(grads={bulk: _real([[0, 0, 1, 0]])})
    slope = inventory.grad.numpy()[0]
    np.testing.assert_array_equal(slope[2:], 0)
    np.testing.assert_allclose(
        slope[:2] * [volume, number] / (2 * radius),
        [1 / 3, -1 / 3],
        rtol=RTOL,
        atol=0,
    )


def test_exchange_straddles_ideal_equilibrium(device):
    """Check simultaneous uptake and evaporation at Kn = 1.

    Shiraiwa and Pöschl (2021), Eqs. 1–2, https://doi.org/10.5194/acp-21-1565-2021
    and IUPAC (2025), Raoult's law, https://doi.org/10.1351/goldbook.15349.
    Synthetic ideal particles have solute mole fractions 1/4 and 3/4.
    At half saturation their driving concentrations are ±1e-8 mol/m³.
    For unit accommodation and mean path equal to radius, β = 1.5/3.033.
    """
    state = _real(
        [
            [2e-8, 0, 0, 0, 0, 0, 0],
            [0, 1e-8, 3e-8, 0, 0, 0, 1e9],
            [0, 6e-8, 2e-8, 0, 0, 0, 2e9],
        ]
    )
    volume = 1e9 * (4 * np.pi / 3) * (60e-9) ** 3
    bulk = _real([[volume, 1e9, 120e-9, 4e-8], [2 * volume, 2e9, 120e-9, 8e-8]])
    flux = wp.empty((2, 1), dtype=wp.float64)
    wp.launch(
        chamber.exchange,
        flux.shape,
        [
            state,
            bulk,
            _indices([0]),
            _indices([1]),
            _real([1e-5]),
            _real([60e-9]),
            _real([4e-8]),
            flux,
        ],
    )
    sink = 4 * np.pi * 1e-5 * 60e-9 * 1e9 * (1.5 / 3.033)  # s⁻¹
    np.testing.assert_allclose(
        flux.numpy()[:, 0],
        sink * np.array([1e-8, -2e-8]),
        rtol=RTOL,
        atol=0,
    )


def _particle_tendencies(rate, wall):
    """Run isolated particle dimerization or deposition without gas exchange."""
    number = np.array([16e9, 1e9])
    diameter = np.array([50e-9, 200e-9])
    volume = number * (np.pi / 6) * diameter**3
    moles = 1000 * volume  # mol/m³ air for 1000 mol/m³ of particle material
    state = np.zeros((3, 5))
    state[1:, 0] = moles
    state[1:, -1] = number
    bulk = np.column_stack((volume, number, diameter, moles))
    slope = wp.empty(state.shape, dtype=wp.float64)
    wp.launch(
        chamber.derivative,
        state.shape,
        [
            _real(state),
            _real(bulk),
            wp.empty((2, 0), dtype=wp.float64),
            _indices([]),
            _indices([]),
            _real([rate]),
            _indices([1]),
            _indices([0]),
            _indices([0]),
            _indices([[-2, 1]]),
            _real([number.sum(), 100e-9, 2, wall]),
            0.0,
            slope,
        ],
    )
    return state[1:], slope.numpy()[1:]


def test_particle_chemistry_uses_local_molarity(device):
    """Check _chemistry for 2A → B at equal local concentration.

    IUPAC (2025), law of mass action, association example (1),
    https://doi.org/10.1351/goldbook.08184. In both synthetic cohorts,
    k[A] = 0.003 m³/(mol s) × 1000 mol/m³ = 3 s⁻¹. Each event consumes
    two A, so per airborne mole of A the rates are -6 and +3 s⁻¹
    despite the fourfold difference in suspended volume fraction.
    """
    state, slope = _particle_tendencies(rate=0.003, wall=0)
    np.testing.assert_allclose(
        slope[:, :2] / state[:, :1], [[-6, 3], [-6, 3]], rtol=RTOL, atol=0
    )


def test_derivative_wall_reference_diameter(device):
    """Verify absolute deposition rates and the separate wall inventory.

    Particula developers (2026), synthetic inverse-diameter deposition,
    https://github.com/uncscode/particula/blob/bcca458bfb18daf3d9377fb6ac472297c8285473/docs/guide/processes/resolved-chemistry.md#differentiate-a-candidate-mechanism-through-a-seeded-chamber
    With 0.2 s⁻¹ at 100 nm, 50 and 200 nm cohorts lose 0.4 and 0.1
    per second. Depositing intact spheres removes number and suspended
    moles in the same proportion and credits those moles to the wall.
    """
    state, slope = _particle_tendencies(rate=0, wall=0.2)
    rates = np.column_stack(
        (
            slope[:, 0] / state[:, 0],
            slope[:, 2] / state[:, 0],
            slope[:, -1] / state[:, -1],
        )
    )
    np.testing.assert_allclose(
        rates, [[-0.4, 0.4, -0.4], [-0.1, 0.1, -0.1]], rtol=RTOL, atol=0
    )


def test_observe_selected_mass_channels(device):
    """Separate suspended organic mass from inert and deposited material.

    IUPAC (2025), molar mass, https://doi.org/10.1351/goldbook.12214.
    Synthetic gases in reverse order give 3 and 2 ng/m³. Across the
    two cohorts, 5 nmol/m³ of each organic at 0.10 and 0.15 kg/mol
    contribute 0.50 and 0.75 µg/m³. The last species is inert.
    The detector redistributes the same 3e9 particles/m³ into a
    40:60 bin split, distinct from the 1:2 cohort ratio.
    """
    state = np.zeros((3, 11))
    state[0, :2] = [1e-10, 5e-11]
    state[1:, 2:5] = np.array([[1, 3, 8], [4, 2, 9]]) * 1e-9
    state[1:, 7:9] = 1e-8
    state[1:, -1] = [1e9, 2e9]
    output = wp.empty(5, dtype=wp.float64)
    wp.launch(
        chamber.observe,
        5,
        [
            _real(state),
            _real([[1.2e9, 1.8e9]]),
            _real([0.02, 0.06, 0.1, 0.15, 0.2]),
            _indices([0, 0, 1, 1, 0]),
            _indices([1, 0]),
            output,
        ],
    )
    np.testing.assert_allclose(
        output.numpy(), [3e-12, 2e-12, 1.25e-9, 1.2e9, 1.8e9], rtol=RTOL, atol=0
    )


def test_sample_grid_integrates_overlapping_exposures():
    """Integrate a ramp that rises only during the purge.

    NIST (2010), DLMF §3.5(i), https://dlmf.nist.gov/3.5.i.
    The synthetic signal rises from 0 to 1.5 over [1, 2.5] s, then
    stays level. At 3 s the area is 1.125 + 0.75, of which 0.125
    precedes 1.5 s. Trapezoids are exact if both corners are present.
    The instantaneous reading at 2 s must retain the endpoint value.
    """
    max_step = 0.4
    grid, samples = instrument.sample_grid(
        np.array([2.0, 3.0]),
        np.array([[0, 2], [0.5, 1.5]]),
        2,
        max_step=max_step,
        purge=instrument.GasPurge(1, 2.5, 0.1),
    )
    widths = np.diff(grid)
    assert np.all((widths > 0) & (widths <= max_step))
    averages = np.zeros((2, 2))
    for time, rows in zip(grid, samples, strict=True):
        for sample, channel, weight in rows:
            averages[sample, channel] += weight * np.clip(time - 1, 0, 1.5)
    np.testing.assert_allclose(
        averages,
        [[0.25, 1], [0.75, 7 / 6]],
        rtol=RTOL,
        atol=0,
    )


def test_whitening_marginal_covariance():
    """Reconstruct the precision and normalization of observed channels.

    Rasmussen and Williams (2006), Eq. 2.30,
    https://doi.org/10.7551/mitpress/3206.001.0001.
    For synthetic observations the first marginal has determinant
    4 × 10 - 2² = 36, the next variance 9. The empty time contributes
    nothing. WᵀW must equal the padded marginal inverse, even when the
    missing channel is correlated with a retained one.
    """
    series = ObservationSeries.create(
        [0, 1, 2],
        [[1, np.nan, 3], [np.nan, 2, np.nan], [np.nan] * 3],
        [[4, 1, 2], [1, 9, 0], [2, 0, 10]],
    )
    factors, constant = instrument.whitening(series, 3)
    precision = np.zeros((3, 3, 3))
    precision[0] = np.array([[10, 0, -2], [0, 0, 0], [-2, 0, 4]]) / 36
    precision[1, 1, 1] = 1 / 9
    np.testing.assert_allclose(
        factors.transpose(0, 2, 1) @ factors, precision, rtol=RTOL, atol=0
    )
    assert constant == pytest.approx(
        np.log(18 * (2 * np.pi) ** 1.5), rel=RTOL, abs=0
    )


def test_exposure_add_shared_endpoint(device):
    """Share a detector reading across windows with different durations.

    NIST (2010), trapezoidal rule, https://dlmf.nist.gov/3.5.i.
    A synthetic 1 s segment contributes half its endpoint reading
    times 1 s to each integral. The 2 and 4 s averages thus gain 1/4
    and 1/8 of the reading in the requested, reversed channel order.
    """
    prediction = _real([[1, 2], [3, 4]])
    wp.launch(
        instrument.exposure_add,
        4,
        [
            _real([8, 24]),
            _indices([0, 0, 1, 1]),
            _indices([0, 1, 0, 1]),
            _indices([1, 0, 1, 0]),
            _real([0.25, 0.25, 0.125, 0.125]),
            prediction,
        ],
    )
    np.testing.assert_array_equal(prediction.numpy(), [[7, 4], [6, 5]])


def test_whiten_residual_signed_innovations(device):
    """Recover independent signed errors from correlated channel pairs.

    Rasmussen and Williams (2006), Algorithm 2.1, triangular solve,
    https://doi.org/10.7551/mitpress/3206.001.0001. Generate synthetic
    prediction errors from standardized pairs (u, v) = (2, -1) and
    (-1, 3). The first sample uses (2u, u + 4v) and the second uses
    (4u, -2u + 2v), reversing the correlation. Squaring alone would
    hide a reversal of the predicted-minus-observed residuals.
    """
    output = wp.empty((2, 2), dtype=wp.float64)
    inverse = _real([[[0.5, 0], [-0.125, 0.25]], [[0.25, 0], [0.25, 0.5]]])
    wp.launch(
        instrument.whiten_residual,
        output.shape,
        [
            _real([[9, 3], [1, 13]]),
            _real([[5, 5], [5, 5]]),
            inverse,
            output,
        ],
    )
    np.testing.assert_array_equal(output.numpy(), [[2, -1], [-1, 3]])


def test_gaussian_loss_value_and_gradient(device):
    """Preserve normalization and the signed likelihood gradient.

    Rasmussen and Williams (2006), Eq. 2.30,
    https://doi.org/10.7551/mitpress/3206.001.0001.
    For synthetic whitened errors the squared length is 14, hence
    the negative log density rises by 7 above its constant. Its
    derivative is the error itself, including the masked zero.
    """
    residual = _real([[1, -2], [0, 3]], grad=True)
    loss = _real([-0.5], grad=True)
    with wp.Tape() as tape:
        wp.launch(instrument.gaussian_loss, residual.shape, [residual, loss])
    tape.backward(loss=loss)
    np.testing.assert_array_equal(loss.numpy(), [6.5])
    np.testing.assert_array_equal(residual.grad.numpy(), residual.numpy())
