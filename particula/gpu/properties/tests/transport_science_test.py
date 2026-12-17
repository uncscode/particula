"""Independent SI checks using the same Warp kernels as the parity tests."""

import numpy as np
import pytest

from particula.gpu.tests.cuda_availability import warp_devices
from particula.util.constants import (
    AVOGADRO_NUMBER,
    BOLTZMANN_CONSTANT,
    GAS_CONSTANT,
)

wp = pytest.importorskip("warp")

from particula.gpu.properties.tests import (  # noqa: E402
    gas_properties_test as gas,
)
from particula.gpu.properties.tests import (  # noqa: E402
    particle_properties_test as particle,
)

pytestmark = pytest.mark.warp
# Short fp64 products, roots and exponentials, including device rounding.
_RTOL = 2e-14


@pytest.fixture(params=warp_devices(wp))
def device(request) -> str:
    """Exercise Warp CPU and each available CUDA test configuration."""
    return request.param


def _evaluate(device, kernel, first, *others):
    """Launch existing scalar kernels with aligned lanes and fp64 constants."""
    size = len(first)
    inputs = []
    for value in (first, *others):
        if np.isscalar(value):
            inputs.append(wp.float64(value))
        else:
            assert np.shape(value) == (size,)
            inputs.append(wp.array(value, dtype=wp.float64, device=device))
    result = wp.full(size, np.nan, dtype=wp.float64, device=device)
    wp.launch(kernel, dim=size, inputs=inputs, outputs=[result], device=device)
    return result.numpy()


def test_viscosity_at_reference_and_warmer_gas(device):
    """Check the Sutherland temperature law on a synthetic calibration.

    NASA (2020), VULCAN-CFD User Manual, Sutherland viscosity model,
    https://ntrs.nasa.gov/citations/20205000767
    At 225 K recover 15 µPa s. At 324 K the square-root ratio is 6/5,
    so the 3/2 power gives 216/125 and S = 99 K contributes 324/423.
    """
    mu = _evaluate(
        device, gas._dynamic_viscosity_kernel, [225, 324], 15e-6, 225, 99
    )
    np.testing.assert_allclose(
        mu, [15e-6, 15e-6 * 216 / 125 * 324 / 423], rtol=_RTOL, atol=0
    )


def test_mean_free_path_recovers_gas_viscosity(device):
    """Recover viscosity from synthetic dilute gas collision lengths.

    Sharipov and Seleznev (1998), Eq. (2.3), https://doi.org/10.1063/1.556019
    In this convention pressure times path length equals viscosity times
    sqrt(pi)/2 times the most probable speed. Doubling both T and molar
    mass fixes that speed while pressure and viscosity change independently.
    """
    path = _evaluate(
        device,
        gas._mean_free_path_kernel,
        [0.02, 0.04, 0.04],
        [200, 400, 300],
        [1e5, 5e4, 8e4],
        [1.4e-5, 2.1e-5, 1.8e-5],
        GAS_CONSTANT,
    )
    speed = np.sqrt(GAS_CONSTANT * np.array([20000, 20000, 15000]))
    recovered = path * [1e5, 5e4, 8e4] * 2 / (np.sqrt(np.pi) * speed)
    np.testing.assert_allclose(
        recovered, [1.4e-5, 2.1e-5, 1.8e-5], rtol=_RTOL, atol=0
    )


def test_partial_pressure_counts_trace_molecules(device):
    """Check ideal partial pressure from synthetic number densities.

    OpenStax (2016), University Physics Vol. 2, Sec. 2.1,
    https://openstax.org/books/university-physics-volume-2/pages/2-1-molecular-model-of-an-ideal-gas
    Each molecule contributes kT per cubic metre. Equal molecule counts
    need different kg/m³ for the two vapors. An absent vapor contributes zero.
    """
    masses = np.array([0.018, 0.044, 0.044, 0.018])
    counts = np.array([1e12, 1e12, 3e12, 0])
    pressure = _evaluate(
        device,
        gas._partial_pressure_kernel,
        counts * masses / AVOGADRO_NUMBER,
        masses,
        [250, 250, 300, 300],
        GAS_CONSTANT,
    )
    np.testing.assert_allclose(
        pressure,
        BOLTZMANN_CONSTANT * np.array([2.5e14, 2.5e14, 9e14, 0]),
        rtol=_RTOL,
        atol=0,
    )


def test_knudsen_transition_uses_radius(device):
    """Locate Kn = 1 for synthetic spheres spanning two mean free paths.

    Ku and Maynard (2005), below Eq. (1), https://doi.org/10.1016/j.jaerosci.2004.12.003
    Kn = 2 lambda/d. At fixed path, doubling diameter halves Kn.
    Doubling the path then restores Kn = 1. At 90 nm radius a 60 nm
    path gives 2/3, which also probes non-binary ratios.
    """
    kn = _evaluate(
        device,
        particle._knudsen_number_kernel,
        [60e-9, 60e-9, 120e-9, 60e-9],
        [60e-9, 120e-9, 120e-9, 90e-9],
    )
    np.testing.assert_allclose(kn, [1, 0.5, 1, 2 / 3], rtol=_RTOL, atol=0)


def test_slip_at_half_and_quarter_exponential_weight(device):
    """Resolve both terms of the empirical slip fit at synthetic Kn.

    Ku and Maynard (2005), below Eq. (1), https://doi.org/10.1016/j.jaerosci.2004.12.003
    Set 1.1/Kn to ln(2) and ln(4). The exponential adds 0.2 and 0.1
    respectively to the baseline excess slip per Kn of 1.257.
    """
    kn = 1.1 / np.log([2, 4])
    slip = _evaluate(device, particle._slip_correction_kernel, kn)
    np.testing.assert_allclose(
        (slip - 1) / kn, [1.457, 1.357], rtol=_RTOL, atol=0
    )


def test_mobility_balances_applied_force(device):
    """Recover the force on synthetic spheres in creeping flow.

    Ku and Maynard (2005), Eq. (1), https://doi.org/10.1016/j.jaerosci.2004.12.003
    Divide electrical mobility by elementary charge to obtain mechanical
    mobility in m/(N s). At 1 mm/s the required force is 3 pi mu d v / C.
    """
    mobility = _evaluate(
        device,
        particle._aerodynamic_mobility_kernel,
        [50e-9, 200e-9],
        [2.5, 1.25],
        [1.8e-5, 2e-5],
    )
    forces = np.pi * np.array([2.16e-15, 1.92e-14])
    np.testing.assert_allclose(
        mobility * forces, [1e-3] * 2, rtol=_RTOL, atol=0
    )


def test_mean_speed_is_first_maxwell_moment(device):
    """Integrate the equilibrium speed law for synthetic thermal particles.

    OpenStax (2016), University Physics Vol. 2, Sec. 2.4,
    https://openstax.org/books/university-physics-volume-2/pages/2-4-distribution-of-molecular-speeds
    In units of sqrt(kT/m), density is proportional to u² exp(-u²/2).
    Its first moment is the ratio of the cubic and quadratic integrals,
    2 and sqrt(pi/2). Masses in kg are chosen for 1 and 0.25 m/s units.
    """
    speed = _evaluate(
        device,
        particle._mean_thermal_speed_kernel,
        BOLTZMANN_CONSTANT * np.array([250, 16 * 300]),
        [250, 300],
        BOLTZMANN_CONSTANT,
    )
    np.testing.assert_allclose(
        speed, np.array([2, 0.5]) / np.sqrt(np.pi / 2), rtol=_RTOL, atol=0
    )


def test_transition_resistance_tracks_accommodation(device):
    """Separate gas transport and interfacial resistance for synthetic vapor.

    Shiraiwa and Pöschl (2021), Eq. (2), https://doi.org/10.5194/acp-21-1565-2021
    At unit accommodation the inverse Fuchs-Sutugin correction is
    3.033/1.5 at Kn = 1 and 1.13325/0.9375 at Kn = 1/4. Lowering
    alpha from 1 to 1/4 adds (4/3) Kn (4 - 1) at each fixed Kn.
    """
    beta = _evaluate(
        device,
        particle._vapor_transition_correction_kernel,
        [1, 1, 0.25, 0.25],
        [1, 0.25, 1, 0.25],
    )
    resistance = 1 / beta
    np.testing.assert_allclose(
        resistance[::2], [2.022, 1.2088], rtol=_RTOL, atol=0
    )
    np.testing.assert_allclose(
        resistance[1::2] - resistance[::2], [4, 1], rtol=_RTOL, atol=0
    )


def test_kelvin_length_balances_surface_work(device):
    """Match RT to capillary work per mole at the Kelvin radius.

    Petters and Kreidenweis (2007), Eq. (1), https://doi.org/10.5194/acp-7-1961-2007
    With D = 2r the exponent is unity when Laplace pressure 2 sigma/r
    times molar volume equals RT. Synthetic incompressible liquids have
    molar volumes of 18 and 40 cm³/mol.
    """
    length = _evaluate(
        device,
        particle._kelvin_radius_kernel,
        [0.072, 0.045],
        [1000, 1250],
        [0.018, 0.05],
        [290, 320],
        GAS_CONSTANT,
    )
    work = np.array([0.144 * 18e-6, 0.09 * 40e-6]) / length
    np.testing.assert_allclose(
        work, GAS_CONSTANT * np.array([290, 320]), rtol=_RTOL, atol=0
    )


def test_kelvin_factor_at_doubled_radius(device):
    """Recover a prescribed vapor enhancement and its square root.

    Petters and Kreidenweis (2007), Eq. (1), https://doi.org/10.5194/acp-7-1961-2007
    At fixed activity with synthetic Kelvin length r ln(1.21), the
    equilibrium pressure factor is 1.21 at r and 1.1 at 2r.
    """
    length = 10e-9 * np.log(1.21)
    factor = _evaluate(
        device, particle._kelvin_term_kernel, [10e-9, 20e-9], [length] * 2
    )
    np.testing.assert_allclose(factor, [1.21, 1.1], rtol=_RTOL, atol=0)


def test_pressure_driving_force_straddles_curved_equilibrium(device):
    """Resolve both flux directions near synthetic curved equilibrium.

    Petters and Kreidenweis (2007), Eq. (1), https://doi.org/10.5194/acp-7-1961-2007
    A planar equilibrium pressure of 800 Pa with factor 9/8 balances
    900 Pa in the gas. Perturb each input separately below its float32
    spacing. A rise in planar pressure adds 9/8 times that rise to the
    surface pressure. A fall in the factor lowers it by 800 Pa times
    the factor change. All products and residuals are binary-exact.
    """
    step = 2.0**-20
    factor_step = 2.0**-30
    delta = _evaluate(
        device,
        particle._partial_pressure_delta_kernel,
        [900 - step, 900, 900 + step, 900, 900],
        [800, 800, 800, 800 + step, 800],
        [1.125, 1.125, 1.125, 1.125, 1.125 - factor_step],
    )
    np.testing.assert_array_equal(
        delta, [-step, 0, step, -9 * step / 8, 800 * factor_step]
    )
