"""Independent analytical checks of prescribed winds and atmospheric forcing."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from particula.coupling.flows import DirectionalMixing
from particula.coupling.grid import FlowGrid
from particula.coupling.kinematic import StratocumulusFlow
from particula.flow.kinematic.mountain_wave import MountainWave
from particula.flow.kinematic.parcel_wind import CirrusWave, TabulatedUpdraft
from particula.flow.kinematic.stratocumulus import StratocumulusEddy
from particula.flow.profiles import VocalsProfile
from particula.flow.sounding import Sounding, SoundingSequence

# Allow roundoff in a few float64 arithmetic and trigonometric operations.
# Keep zero absolute tolerance for small nonzero signals.
_RTOL = 2e-14


def test_signed_vertical_wavenumber():
    """Resolve both sides of the stationary wave cutoff in inverse m².

    Smith and Barstad (2004), Eq. 12, with l=0 and intrinsic frequency Uk.
    https://doi.org/10.1175/1520-0469(2004)061%3C1377:ALTOOP%3E2.0.CO;2
    A synthetic 3-4-5 triangle in inverse km gives m² = +16 or -16
    when N/U and k swap places. The negative branch requires decay.
    """
    for stability, k, expected in [(0.020, 3, 16), (0.012, 5, -16)]:
        wave = MountainWave(4, stability, 2000 * np.pi / k, 2)
        assert_allclose(
            wave.vertical_wavenumber_squared,
            expected * 1e-6,
            rtol=_RTOL,
            atol=0,
        )


def test_mountain_wave_polarization():
    """Check the phase tilt aloft and the quadrature of a decaying wave.

    Smith and Barstad (2004), Eqs. 11–12 and radiation condition.
    https://doi.org/10.1175/1520-0469(2004)061%3C1377:ALTOOP%3E2.0.CO;2
    Synthetic linear ridges have ka and |m|a <= 0.01. Above the crest at
    a quarter vertical wavelength, upward radiation gives w = -Uak and
    continuity gives u' = -mw/k. For imaginary m the crest acceleration
    and downslope descent are a quarter horizontal cycle apart. Both
    perturbations halve at ln(2)/|m|. Speeds are in m/s.
    """
    propagating = MountainWave(4, 0.020, 2000 * np.pi / 3, 2)
    z = 125 * np.pi  # m = 0.004 rad/m
    wind = propagating.velocity([[0, 0, z], [1000 * np.pi / 3, 0, z]])
    assert_allclose(
        wind - [4, 0, 0],
        [[0.032, 0, -0.024], [-0.032, 0, 0.024]],
        rtol=_RTOL,
        atol=0,
    )
    decaying = MountainWave(4, 0.012, 400 * np.pi, 2)
    z = 250 * np.log(2)
    wind = decaying.velocity([[0, 0, z], [100 * np.pi, 0, z]])
    # cos(pi/2) can leave a residual in the eastward component.
    assert_allclose(
        wind - [4, 0, 0],
        [[0.016, 0, 0], [0, 0, -0.020]],
        rtol=_RTOL,
        atol=5e-16,
    )


def test_cirrus_speed_at_shifted_extrema():
    """Locate opposite peaks and both slopes of a synthetic cosine in m/s.

    Particula (2026), CirrusWave phase convention (radians, period in s).
    https://github.com/uncscode/particula/blob/24d9cda9016d50c2154740c223dac9e5864049e3/particula/flow/kinematic/parcel_wind.py
    Starting one sixth of a cycle ahead puts the trough at 40 s and the
    crest at 100 s. The value halfway between them crosses zero upward.
    """
    wave = CirrusWave(amplitude=0.8, period=120, phase=np.pi / 3)
    assert_allclose(
        wave.velocity([0, 10, 40, 70, 100, 120]),
        [0.4, 0, -0.8, 0, 0.8, 0.4],
        rtol=_RTOL,
        atol=1e-15,  # phase roundoff at the two nodes
    )


def test_cirrus_displacement_at_short_and_half_periods():
    """Retain the signed displacement even for a tiny fraction of a wave.

    Particula (2026), CirrusWave, synthetic forcing.
    https://github.com/uncscode/particula/blob/24d9cda9016d50c2154740c223dac9e5864049e3/particula/flow/kinematic/parcel_wind.py
    At phase 2π/3 the initial speed is -0.4 m/s. Over 1 ps the error
    of w(0)t is bounded by 0.8(2π/120)t²/2 < 2.1e-26 m. Integrating
    the cosine over half a period gives -sqrt(3) times amplitude/omega.
    """
    wave = CirrusWave(amplitude=0.8, period=120, phase=2 * np.pi / 3)
    assert_allclose(wave.displacement(1e-12), -4e-13, rtol=6e-14, atol=0)
    assert_allclose(
        wave.displacement(60), -48 * np.sqrt(3) / np.pi, rtol=_RTOL, atol=0
    )


def _ramps():
    """Synthetic vertical speeds in m/s at irregular knots in seconds."""
    return TabulatedUpdraft(np.array([0, 2, 7, 10]), np.array([1, -3, 2, -1]))


def test_vertical_speed_between_reversals():
    """Preserve signed winds on both sides of off-center stagnation points.

    Particula (2026), TabulatedUpdraft, synthetic piecewise linear wind.
    https://github.com/uncscode/particula/blob/24d9cda9016d50c2154740c223dac9e5864049e3/particula/flow/kinematic/parcel_wind.py
    Accelerations -2, +1 and -1 m/s² give zeros at 0.5, 5 and 9 s.
    A time offset of 2^-24 s on the middle ramp adds 2^-24 m/s.
    Allow 1e-15 m/s for rounding near zero when interpolating by
    fractional time, well below the small offset.
    """
    offset = 2.0**-24
    assert_allclose(
        _ramps().velocity([0.5, 1.75, 3, 5, 5 + offset, 6.25, 7.5, 9, 9.75]),
        [0, -2.5, -2, 0, offset, 1.25, 1.5, 0, -0.75],
        rtol=_RTOL,
        atol=1e-15,
    )


def test_net_descent_with_partial_ramps():
    """Sum signed triangular areas through three reversals in metres.

    Particula (2026), TabulatedUpdraft, synthetic linear ramps.
    https://github.com/uncscode/particula/blob/24d9cda9016d50c2154740c223dac9e5864049e3/particula/flow/kinematic/parcel_wind.py
    From 0 to 0.5 s the first triangle adds 0.25 m. Descent to 5 s
    costs 3(1.5+3)/2 m. Ascent to 9 s adds 2(2+2)/2 m before the last
    half metre of descent. All areas are exact binary fractions.
    """
    assert_allclose(
        _ramps().displacement([0.5, 2, 5, 6, 7, 8, 9, 10]),
        [0.25, -2, -6.5, -6, -4.5, -3, -2.5, -3],
        rtol=_RTOL,
        atol=0,
    )


def test_rectangular_eddy_mass_streamfunction():
    """Resolve the amplitude and sign of both synthetic circulation cells.

    Arabas et al. (2015), Eq. 2, https://doi.org/10.5194/gmd-8-1677-2015
    Use a 2:1 rectangle instead of the paper's square. At half depth
    the sine is unity and the two centers have opposite streamfunctions
    of magnitude 0.4 * 1800 / π kg/(m s) for unit reference density.
    At one sixth depth and one sixth width both factors are one half.
    """
    eddy = StratocumulusEddy(1800, 900, 0.4)
    assert_allclose(
        eddy.streamfunction([0, 900, 300], [450, 450, 150]),
        np.array([-720, 720, -180]) / np.pi,
        rtol=_RTOL,
        atol=0,
    )


@pytest.mark.parametrize("device", ["cpu", "warp:cpu", "cuda:0"])
def test_rectangular_eddy_wind_components(device):
    """Check directional dry mass fluxes in a synthetic nonsquare eddy.

    Arabas et al. (2015), Eqs. 1–2, https://doi.org/10.5194/gmd-8-1677-2015
    For width/depth = 3 and speed 0.4 m/s, horizontal and vertical
    flux amplitudes are 1.2 and 0.8 kg/(m² s). At x=L/8, z=H/4 both
    trigonometric products are 1/2. Across the midplane only u reverses.
    At x=L/12, z=H/6 the products are 3/4 and 1/4 respectively.
    Use the prescribed density profile solely to undo the m/s conversion.
    """
    if device != "cpu":
        wp = pytest.importorskip("warp")
        if device == "cuda:0" and not wp.is_cuda_available():
            pytest.skip("requires CUDA")
    eddy = StratocumulusEddy(1800, 600, 0.4)
    points = np.array(
        [[225, 0, 150], [225, 0, 450], [-225, 0, 150], [150, 0, 100]]
    )
    flux = (
        eddy.velocity(points, 0, device=device)
        * eddy.profile.density(points[:, 2])[:, None]
    )
    assert_allclose(
        flux,
        [[0.6, 0, 0.4], [-0.6, 0, 0.4], [0.6, 0, -0.4], [0.9, 0, 0.2]],
        rtol=_RTOL,
        atol=0,
    )


def test_eddy_face_transfers_and_crosswind_mixing():
    """Integrate dry air through a quarter-width by half-depth cell.

    Arabas et al. (2015), Eqs. 1–2, https://doi.org/10.5194/gmd-8-1677-2015
    In this synthetic 4 by 2 by 2 grid, integrating the cosine flux
    from floor to midplane at x=0 gives 720/π kg/(m s). All of it exits
    through the top. The next quarter loses the west inflow and gains
    equal east inflow. The other half reverses both sets of transfers.
    Multiply by 3 m slice width and 5 s duration.
    For transverse diffusion K=0.9 m²/s the exchanged fraction is
    K dt / dy² = 1/2. Zero K along x and z precludes diffusive exchange
    even on faces with advection. Hydrostatic pressure loss divided by g gives
    column mass including vapor, so divide again by 1 + vapor/dry.
    Particula (2026), dry mass and reference gravity (9.81 m/s²).
    https://github.com/uncscode/particula/blob/24d9cda9016d50c2154740c223dac9e5864049e3/particula/flow/profiles.py
    """
    profile = VocalsProfile(vapor_mixing_ratio=0.01)
    grid = FlowGrid(
        (4, 2, 2),
        ((0, 1800), (0, 6), (0, 900)),
        ("periodic",) * 2 + ("closed",) * 4,
    )
    flow = StratocumulusFlow(StratocumulusEddy(1800, 900, 0.4, profile))
    frame = flow.interval(grid, 7, 12, DirectionalMixing((0, 0.9, 0)))
    transfer = 10800 / np.pi
    # Zero-flux faces can retain the roundoff of cos(pi/2).
    first = np.array([[-1, 0, 0, 0, 0, 1], [1, 0, 0, 0, -1, 0]])
    second = first[:, [1, 0, 2, 3, 4, 5]]
    faces = np.stack([first, second, -first, -second])
    assert_allclose(
        frame.transfer.reshape(4, 2, 2, 6),
        transfer * np.repeat(faces[:, None], 2, axis=1),
        rtol=_RTOL,
        atol=2e-12,
    )
    pressure = profile.sample([0, 450, 900])[1]
    mass = -np.diff(pressure) * (450 * 3) / (9.81 * 1.01)
    # Differencing pressures amplifies relative roundoff by about 40.
    assert frame.dry_air_mass is not None
    assert_allclose(frame.dry_air_mass, np.tile(mass, 8), rtol=5e-14, atol=0)
    mixing = frame.mixing.reshape(4, 2, 2, 6)
    expected = np.tile(mass / 2, (4, 1))
    assert_allclose(mixing[:, 0, :, 3], expected, rtol=5e-14, atol=0)
    assert_allclose(mixing[:, 1, :, 2], expected, rtol=5e-14, atol=0)
    assert_array_equal(mixing[..., [0, 1, 4, 5]], 0)
    assert_array_equal(mixing[:, 0, :, 2], 0)
    assert_array_equal(mixing[:, 1, :, 3], 0)


def _inversion():
    """Synthetic inversion at 200 m with drying aloft."""
    return Sounding(
        [100, 200, 400],
        [290, 294, 290],
        [99000, 97800, 95800],
        [0.008, 0.010, 0.002],
        [-1, 3, 1],
        [2, 0, -4],
    )


def test_sounding_inversion_on_unequal_layers():
    """Recover a synthetic inversion using geometric interpolation.

    Particula (2026), Sounding.thermodynamics, SI column contract.
    https://github.com/uncscode/particula/blob/24d9cda9016d50c2154740c223dac9e5864049e3/particula/flow/sounding.py
    At 125 and 350 m use 1/4 and 3/4 of the respective layer changes.
    Equal 291 K temperatures still accompany different total pressures
    (Pa) and water mixing ratios (kg/kg dry air).
    """
    assert_allclose(
        _inversion().thermodynamics([125, 200, 350]),
        [[291, 294, 291], [98700, 97800, 96300], [0.0085, 0.010, 0.004]],
        rtol=_RTOL,
        atol=0,
    )


def test_sounding_sequence_preserves_two_moving_gradients():
    """Blend a synthetic warming and drying profile after the first interval.

    Particula (2026), SoundingSequence.at, common geometric height datum.
    https://github.com/uncscode/particula/blob/24d9cda9016d50c2154740c223dac9e5864049e3/particula/flow/sounding.py
    At 8 s use 3/4 of the 6 s profile and 1/4 of the 14 s profile.
    At 200 m the later column contributes its first layer midpoint.
    At 300 m the 6 s column contributes its second layer midpoint.
    Check K, Pa, kg/kg dry air and signed m/s on both interior levels.
    """
    initial = Sounding(
        [100, 300, 400],
        [288, 286, 285],
        [98800, 96600, 95500],
        [0.007, 0.005, 0.003],
        [-2, 0, 2],
        [4, 0, -2],
    )
    later = Sounding(
        [100, 300, 400],
        [294, 298, 296],
        [99400, 97000, 96000],
        [0.004, 0.002, 0.001],
        [3, -1, 5],
        [-2, 2, 6],
    )
    sequence = SoundingSequence(
        (0, 6, 14), (initial, _inversion(), later), "start", "synthetic"
    )
    column = sequence.at(8)
    assert_array_equal(column.height, [100, 200, 300, 400])
    assert_allclose(
        [
            column.temperature[1:3],
            column.pressure[1:3],
            column.vapor[1:3],
            column.east[1:3],
            column.north[1:3],
        ],
        [
            [294.5, 293.5],
            [97900, 96850],
            [0.00825, 0.005],
            [2.5, 1.25],
            [0, -1],
        ],
        rtol=_RTOL,
        atol=0,
    )
