"""Check sampling-line ratios against transport solutions and inlet limits."""

import numpy as np
import pytest
from particula import gas, particles
from particula.instruments.sampling_line import (
    get_inlet_aspiration_ratio as aspiration,
)
from particula.instruments.sampling_line import get_inlet_entry_ratio as entry
from particula.instruments.sampling_line import (
    get_tube_diffusion_ratio as diffusion,
)
from particula.instruments.sampling_line import (
    get_tube_settling_ratio as settling,
)
from scipy.integrate import quad
from scipy.linalg import eigh_tridiagonal


def test_sampling_line():
    """Reproduce the 5 m by 10 mm tube at 8 L/min, then combine extremes."""
    diameter = np.array([3e-9, 10e-9, 7e-6, 10e-6])
    radius = diameter / 2
    tube, length, flow, wind = 0.010, 5.0, 8 / 60000, 4.0
    speed = flow / (np.pi * tube**2 / 4)
    temperature = 298.15
    viscosity = gas.get_dynamic_viscosity(temperature)
    path = gas.get_molecule_mean_free_path(
        temperature=temperature, pressure=101325
    )
    slip = particles.get_cunningham_slip_correction(
        particles.get_knudsen_number(path, radius)
    )
    mobility = particles.get_aerodynamic_mobility(radius, slip, viscosity)
    diffusivity = particles.get_diffusion_coefficient(temperature, mobility)
    w = particles.get_particle_settling_velocity(
        radius, 1000, slip, viscosity, fluid_density=1.184
    )
    tau = 1000 * np.pi * diameter**3 / 6 * mobility
    stokes = tau[-1] * wind / tube
    assert stokes == pytest.approx(0.1230, abs=5e-5)
    assert 0.75 * w[-1] * length / (tube * speed) == pytest.approx(
        0.66523, abs=5e-6
    )
    np.testing.assert_allclose(
        np.pi * diffusivity[:2] * length / flow,
        [0.0690899, 0.00633239],
        rtol=1e-6,
    )
    brownian = diffusion(diffusivity, length, flow)
    np.testing.assert_allclose(brownian[:2], [0.658, 0.920], atol=0.0005)
    assert diffusion(diffusivity[0], length / 2, flow) ** 2 == pytest.approx(
        0.595, abs=0.0005
    )
    factors = [
        aspiration(stokes, wind, speed),
        entry(stokes, wind, speed),
        settling(w[-1], length, tube, speed),
        brownian[-1],
    ]
    np.testing.assert_allclose(factors, [1.295, 0.853, 0.182, 1], atol=0.0005)
    assert np.prod(factors) == pytest.approx(0.201, abs=0.0005)

    # At 7 µm, 4 L/min and 8 m/s only aspiration is outside its fit.
    stokes = tau[2] * 8 / tube
    assert stokes == pytest.approx(0.12137, abs=5e-6)
    assert 8 / (speed / 2) == pytest.approx(9.425, abs=0.0005)
    assert entry(stokes, 8, speed / 2) == pytest.approx(0.590823)
    with pytest.raises(ValueError, match="aspiration.*wind_speed/tube_speed"):
        aspiration(stokes, 8, speed / 2)


@pytest.mark.parametrize(
    "fit, stokes, speeds",
    [(aspiration, (0.05, 2.03), (0.17, 5.6)), (entry, (0.01, 100), (1, 10))],
)
def test_inlet_ranges(fit, stokes, speeds):
    """Include endpoints and check both adjacent floats for each limit."""
    np.testing.assert_array_equal(fit(stokes, 2, 2), [1, 1])
    for bounds, index, name in [
        (stokes, 0, "stokes_number"),
        (speeds, 1, "wind_speed"),
    ]:
        for bound, direction in zip(bounds, [-np.inf, np.inf], strict=True):
            args = [0.25, 2.0, 1.0]
            args[index] = [bound, np.nextafter(bound, -direction)]
            assert np.all(np.isfinite(fit(*args)))
            args[index][0] = np.nextafter(bound, direction)
            with pytest.raises(ValueError, match=name):
                fit(*args)


def test_isokinetic_flow_conversion():
    """Use a single speed to keep the exact isokinetic limit after conversion."""
    flow = 1.7 * np.pi * 0.010**2 / 4 * 60000
    speed = (flow / 60000) / (np.pi * 0.010**2 / 4)
    assert speed > 1.7
    with pytest.raises(ValueError, match="entry"):
        entry(0.1, 1.7, speed)
    assert entry(0.1, speed, speed) == aspiration(0.1, speed, speed) == 1


def test_wind_slower_than_suction():
    """A slower wind depletes the aspirated sample and rules out Eq. 12."""
    assert 0.5 < aspiration(0.5, 1, 2) < 1
    with pytest.raises(ValueError, match="entry"):
        entry(0.5, 1, 2)


def test_settling_chords():
    """Integrate surviving flux over vertical chords of the cross section."""
    fall = np.array([0, 0.01, 0.25, 0.66523, 0.9, 0.999999, 1, 2])
    expected = []
    for epsilon in fall:
        limit = np.sqrt(1 - min(epsilon, 1) ** (2 / 3))
        integral, _ = quad(
            lambda s, e=epsilon: (1 - s**2) ** 1.5 - e,
            0,
            limit,
            epsabs=1e-14,
            epsrel=1e-13,
        )
        expected.append(16 / (3 * np.pi) * integral)
    result = settling(fall, 4, 1, 3)
    np.testing.assert_allclose(result, expected, atol=2e-15, rtol=1e-13)
    np.testing.assert_array_equal(result[[0, -2, -1]], [1, 0, 0])


def test_diffusion_graetz():
    """Solve radial diffusion in 800 annuli with a parabolic flow profile."""
    xi = np.array([0.0690899, 0.00633239, 0.002, 0.01, 0.02, 0.05, 0.1, 1.0])
    cells = 800
    radius = np.linspace(0, 1, cells + 1)
    # Integrate 2r(1-r²) across each cell. Face conductance is r/dr,
    # with zero flux at the axis and half a cell to the absorbing wall.
    flux = np.diff(radius**2 - radius**4 / 2)
    face = radius * cells
    face[-1] *= 2
    # Symmetrize by sqrt(flux). Omitted modes decay by at least exp(-40).
    rates, modes = eigh_tridiagonal(
        (face[:-1] + face[1:]) / flux,
        -face[1:-1] / np.sqrt(flux[:-1] * flux[1:]),
        select="v",
        select_range=(0, 20000),
    )
    weights = (np.sqrt(flux) @ modes) ** 2 / flux.sum()
    reference = np.exp(-np.outer(xi, rates)) @ weights
    result = diffusion(xi, 1, np.pi)
    np.testing.assert_allclose(result[:2], reference[:2], atol=0.0002, rtol=0)
    np.testing.assert_allclose(result, reference, atol=0.003, rtol=0)


def test_diffusion_limits_and_switch():
    """Check no loss, both sides of the switch and complete attenuation."""
    assert diffusion(0, 1, 1) == diffusion(1, 0, 1) == 1
    assert diffusion(1, 1e-18, 1) == pytest.approx(1, abs=1e-11)
    xi = [np.nextafter(0.02, 0), 0.02, 1e300]
    np.testing.assert_allclose(
        diffusion(xi, 1, np.pi), [0.8363384911, 0.8335685338, 0], rtol=1e-10
    )
    # Double the diameter and quarter the speed at the same flow.
    flow = np.pi * np.array([0.01, 0.02]) ** 2 / 4 * [1.6, 0.4]
    result = diffusion(1e-7, 5, flow)
    assert result[0] == result[1]


@pytest.mark.parametrize(
    "model, args, positive",
    [
        (aspiration, [0.2, 2, 1], (0, 1, 2)),
        (entry, [0.2, 2, 1], (0, 1, 2)),
        (settling, [0.2, 2, 1, 1], (2, 3)),
        (diffusion, [0.2, 2, 1], (2,)),
    ],
)
def test_array_contract(model, args, positive):
    """Validate before broadcasting and agree with scalar evaluations."""
    grid = [np.array([[0.1], [0.2]]), np.array([1, 2, 3]), *args[2:]]
    actual = model(*grid)
    expected = [[model(x, y, *args[2:]) for y in grid[1]] for x in (0.1, 0.2)]
    assert type(model(*args)) is float and actual.dtype == np.float64
    np.testing.assert_allclose(actual, expected, rtol=1e-14)
    assert model(np.empty((0, 3)), *grid[1:]).shape == (0, 3)
    with pytest.raises(ValueError):
        model(np.ones(2), *grid[1:])
    for i in range(len(args)):
        bad = args.copy()
        for value in [np.nan, np.inf, -1, 1j, True, "1", [np.ma.masked]]:
            bad[i] = value
            with pytest.raises(ValueError):
                model(*bad)
        bad[i] = 0
        if i in positive:
            with pytest.raises(ValueError):
                model(*bad)
        else:
            assert model(*bad) == 1


def test_precision_at_limits():
    """Keep wider values through domain checks and avoid product overflow."""
    above = np.nextafter(np.longdouble(5.6), np.longdouble(6))
    tiny = np.nextafter(np.longdouble(0), np.longdouble(1))
    with pytest.raises(ValueError, match="wind_speed"):
        aspiration(0.2, above, 1)
    with pytest.raises(ValueError, match="stokes_number"):
        aspiration(np.nextafter(np.longdouble(2.03), np.longdouble(3)), 2, 1)
    with pytest.raises(ValueError, match="diffusivity"):
        diffusion(-tiny, 1, 1)
    assert entry(0.1, tiny, tiny) == 1
    for scale in (1e-300, 1e300):
        assert settling(scale, scale, scale, scale) == pytest.approx(
            settling(1, 1, 1, 1), rel=1e-14
        )
        assert diffusion(scale, 0, scale) == 1
