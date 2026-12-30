"""Check the synthetic column, UTC clock and ground-to-J handoff."""

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose
from particula.optics.radiative_transfer import solve_shortwave
from particula.optics.solar import SolarInput
from particula.optics.surface import lambertian_surface
from scipy.constants import c, h
from studies.sunlight import day
from studies.sunlight.day import Settings, run_day
from studies.sunlight.spectral import Spectrum, integrate, load_case


@pytest.fixture(scope="module")
def baseline():
    """Run the actual handoff with no pinned platform-dependent digest."""
    return run_day()


def test_clock_and_darkness(baseline):
    """Check against independent pressure-zero solar-center events."""
    history = baseline["history"]
    assert history["origin_utc"] == "2025-07-01T06:00:00Z"
    t = np.array(history["times_s"])
    assert t[0] == 0 and t[-1] == 86400
    assert np.all((np.diff(t) > 0) & (np.diff(t) <= 75))
    assert set(range(0, 86401, 75)) <= set(t)
    events = baseline["events_s"]
    rise, transit, setting = (events[k] for k in ("rise", "transit", "setting"))
    # PyEphem 4.2.1 (studies/sunlight/sources.md), KLAM at 2000 m.
    # Pressure zero, use_center=True for rise and set.
    assert_allclose(
        [rise, transit, setting],
        [21436.491, 47345.270, 73244.588],
        atol=2,
        rtol=0,
    )
    for event in (rise, setting):
        assert set(event + np.arange(-300, 301, 10)) <= set(t)
    assert baseline["peak_s"] == transit
    lit = (t > rise) & (t < setting)
    flux = np.array(baseline["spectrum"]["flux"])
    j = np.array(history["series"]["values"])
    assert np.all(j[lit] > 0) and np.all(flux[lit] > 0)
    assert np.all(j[~lit] == 0) and np.all(flux[~lit] == 0)
    assert np.interp(rise + 1800, t, j) > 0
    assert np.interp(rise + 1800 - 3600, t, j) == 0
    digest = sha256(
        json.dumps(history, sort_keys=True, separators=(",", ":")).encode()
    )
    assert digest.hexdigest() == baseline["history_sha256"]


def test_ground_and_si_quadrature(baseline):
    """Check all knots in SI and reconstruct the actual ground independently."""
    spec = baseline["spectrum"]
    flux = np.array(spec["flux"])
    wave = np.concatenate([cell["nodes_nm"] for cell in spec["cells"]]) * 1e-9
    weights = np.repeat([2e-9 / 4, 3e-9 / 4, 1e-9 / 4], 4)
    action = np.repeat([2e-23, 1e-23, 0], 4)
    terms = flux * weights * wave * action / (h * c)
    assert_allclose(
        baseline["bands_per_s"], terms.reshape(-1, 3, 4).sum(axis=2), rtol=1e-12
    )
    assert_allclose(
        baseline["history"]["series"]["values"], terms.sum(axis=1), rtol=1e-12
    )
    assert baseline["dose"] == pytest.approx(0.49649000408, rel=1e-8)
    assert baseline["max_closure_W_m2_m"] < 1e-4
    assert baseline["min_layer_absorption_W_m2_m"] > 0
    _, column, surface, _ = day._inputs(load_case(), Settings())
    events = baseline["events_s"]
    for t in (events["rise"] + 10, events["transit"], events["setting"] - 10):
        i = spec["times_s"].index(t)
        zenith, _, distance = baseline["zenith_deg_azimuth_deg_distance_au"][i]
        x = (wave * 1e9 - 350) / 6
        beam = 1e8 * (1 + x * x) / distance**2
        sun = SolarInput(wave, np.cos(np.deg2rad(zenith)), beam, 0, weights)
        out = solve_shortwave(column, sun, surface, streams=8, delta_m=False)
        assert_allclose(flux[i], out.actinic_flux[-1], rtol=1e-10)
        assert not np.allclose(flux[i], out.actinic_flux[0])


@pytest.mark.parametrize("layers", [2, 4, 8, 16])
def test_aerosol_overlap(layers):
    """Integrate optical depths including a partially filled bottom layer."""
    _, clear, _, beam = day._inputs(load_case(), Settings(layers=layers))
    _, hazy, _, other = day._inputs(
        load_case(), Settings(layers=layers, aerosol=True)
    )
    assert_allclose(beam, other)
    x = (clear.wavelength_m * 1e9 - 350) / 6
    assert_allclose(
        clear.interface_height_m, np.linspace(120000, 2000, layers + 1)
    )
    assert_allclose(clear.phase_moments, 1)
    scatter = clear.optical_depth * clear.single_scattering_albedo
    assert_allclose(scatter.sum(axis=0), 0.12 - 0.04 * x, rtol=1e-12)
    assert_allclose(
        (clear.optical_depth - scatter).sum(axis=0), 0.18 + 0.06 * x, rtol=1e-12
    )
    extra = hazy.optical_depth - clear.optical_depth
    assert_allclose(extra.sum(axis=0), 0.16 * (1 - x / 2), rtol=1e-12)
    assert np.all(extra[clear.interface_height_m[1:] >= 31500] == 0)
    assert_allclose(
        hazy.single_scattering_albedo * hazy.optical_depth,
        scatter + 0.75 * extra,
        rtol=1e-12,
    )


def test_angular_oracles():
    """Separate horizontal and scalar energy with equal incident irradiance."""
    case = load_case()
    cells, col, _, beam = day._inputs(case, Settings())
    wave = col.wavelength_m
    black = lambertian_surface(wave, 0)
    gas = replace(
        col,
        optical_depth=col.optical_depth * (1 - col.single_scattering_albedo),
        single_scattering_albedo=np.zeros_like(col.optical_depth),
    )
    out = solve_shortwave(gas, SolarInput(wave, 0.5, beam, 0), black)
    x = (wave * 1e9 - 350) / 6
    assert_allclose(
        out.actinic_flux[-1], beam * np.exp(-2 * (0.18 + 0.06 * x)), rtol=1e-12
    )
    conservative = replace(
        col, single_scattering_albedo=np.ones_like(col.optical_depth)
    )
    out = solve_shortwave(
        conservative,
        SolarInput(wave, 0.5, beam, 0),
        lambertian_surface(wave, 0.1),
    )
    assert_allclose(out.absorption / beam, 0, atol=1e-12)
    assert_allclose(
        out.up[-1],
        0.1 * (out.direct_down[-1] + out.diffuse_down[-1]),
        rtol=1e-12,
    )
    vacuum = replace(gas, optical_depth=np.zeros_like(gas.optical_depth))
    rows = []
    for mu, dni, sky in ((1, beam, 0), (0.5, 2 * beam, 0), (1, 0, beam)):
        out = solve_shortwave(vacuum, SolarInput(wave, mu, dni, sky), black)
        assert_allclose(
            out.direct_down[-1] + out.diffuse_down[-1], beam, rtol=1e-12
        )
        rows.append(tuple(map(float, out.actinic_flux[-1])))
    rates = integrate(
        Spectrum(
            cells=cells,
            kind="density",
            units="W/m^2/m",
            angular_basis="actinic-4pi-at-box",
            coordinates="vacuum-nm",
            temperature_k=275.154,
            pressure_pa=79397.239,
            branching_included=False,
            source="original-synthetic",
            times_s=(0, 1, 2),
            flux=tuple(rows),
        )
    ).history["series"]["values"]
    assert rates[0] > 0
    assert_allclose(rates[1:], 2 * rates[0], rtol=1e-12)


def test_fixture_identity(monkeypatch):
    """A changed prescription cannot masquerade as the frozen fixture."""
    original = Path.read_bytes

    def changed(path):
        return original(path) + (b"!" if path.name == "optics-v1.md" else b"")

    monkeypatch.setattr(Path, "read_bytes", changed)
    with pytest.raises(ValueError, match="fixture changed"):
        run_day()


@pytest.mark.parametrize(
    "bad",
    [
        dict(cadence_s=301),
        dict(streams=True),
        dict(layers=3),
        dict(subdivisions=False),
        dict(cutoff_deg=2),
        dict(aerosol=1),
    ],
)
def test_settings(bad):
    """Unsupported resolutions and ambiguous switches fail before solving."""
    with pytest.raises(ValueError):
        Settings(**bad)


@pytest.mark.parametrize("angle", [1, 5])
def test_mask(angle):
    """Check one-sided ramp widths and exact darkness at both new edges."""
    result = run_day(
        Settings(
            cadence_s=300, streams=2, layers=2, subdivisions=1, cutoff_deg=angle
        )
    )
    events = result["events_s"]
    start, end = events["start"], events["end"]
    assert events["rise"] < start < end < events["setting"]
    t = result["history"]["times_s"]
    j = result["history"]["series"]["values"]
    assert j[t.index(start)] == j[t.index(end)] == 0
    assert j[t.index(start + 1)] > 0 and j[t.index(end - 1)] > 0
    for edge in (start, end):
        assert result["zenith_deg_azimuth_deg_distance_au"][t.index(edge)][
            0
        ] == pytest.approx(90 - angle, abs=1e-7)


def test_refinement_gates(baseline):
    """Detect either sign of disagreement with the finer level."""
    from studies.sunlight.refine import _check, compare

    residual = compare(baseline, baseline)
    _check(residual)
    for field, limit in (
        ("dose_relative", 0.01),
        ("peak_relative", 0.01),
        ("peak_shift_s", 60),
    ):
        for sign in (-1, 1):
            with pytest.raises(ValueError, match="unresolved"):
                _check({**residual, field: sign * np.nextafter(limit, np.inf)})


@pytest.mark.parametrize(
    ("field", "level", "dose"),
    [
        ("streams", 2, 0.49992935558),
        ("subdivisions", 1, 0.49114562666),
        ("layers", 2, 0.49813690268),
        ("cadence_s", 300, 0.49648654424),
    ],
)
def test_resolution_reaches_solver(baseline, field, level, dose):
    """Distinguish each coarse run from the frozen baseline and each other."""
    coarse = run_day(Settings(**{field: level}))
    # Regression values from the one-factor replay, including the much
    # smaller dose change when only the regular clock is coarsened.
    assert coarse["dose"] == pytest.approx(dose, rel=1e-8)
    assert coarse["dose"] != pytest.approx(baseline["dose"], rel=1e-8)
    times = coarse["history"]["times_s"]
    if field == "cadence_s":
        assert max(np.diff(times)) == 300
        assert set(times) < set(baseline["history"]["times_s"])
    else:
        assert times == baseline["history"]["times_s"]
        assert coarse["peak_per_s"] != pytest.approx(baseline["peak_per_s"])
    assert len(coarse["heights_m_asl"]) == (3 if field == "layers" else 9)
    nodes = 3 if field == "subdivisions" else 12
    assert np.shape(coarse["spectrum"]["flux"]) == (len(times), nodes)


def test_signed_spectral_comparison():
    """Include a knot at 300 s, exclude the larger error one second later."""
    from studies.sunlight.refine import compare

    def record(times, values, dose, peak):
        return dict(
            history=dict(times_s=times, series=dict(values=values)),
            events_s=dict(rise=0, setting=1000),
            bands_per_s=[[v, 0] for v in values],
            dose=dose,
            peak_per_s=max(values),
            peak_s=peak,
        )

    coarse = record(
        [0, 300, 301, 1000], [0, 2, 5, 0], 300 + 3.5 + 699 * 2.5, 301
    )
    fine = record([0, 500, 1000], [0, 1, 0], 500, 500)
    result = compare(coarse, fine)
    assert result["dose_relative"] == pytest.approx(2051 / 500 - 1)
    assert result["peak_relative"] == 4
    assert result["peak_shift_s"] == -199
    assert result["max_abs_per_s"] == pytest.approx(5 - 301 / 500)
    assert result["low_sun_abs_per_s"] == pytest.approx(1.4)
    assert_allclose(result["band_dose_difference"], [1551, 0])

    reflected = record([0, 699, 700, 1000], [0, 5, 2, 0], 2051, 699)
    sunset = compare(reflected, fine)
    assert sunset["low_sun_abs_per_s"] == pytest.approx(1.4)
    assert sunset["peak_shift_s"] == 199


@pytest.mark.parametrize("failure", [None, 1, 2])
def test_replay_gates_both_pairs(monkeypatch, tmp_path, failure):
    """Only the last two consecutive pairs of each sequence are gated."""
    from studies.sunlight import refine

    calls = []
    check = refine._check

    def stub(settings):
        return dict.fromkeys(
            (
                "dose",
                "peak_per_s",
                "peak_s",
                "max_closure_W_m2_m",
                "min_layer_absorption_W_m2_m",
                "history_sha256",
            ),
            tuple(vars(settings).values()),
        )

    def compare(a, b):
        return dict(
            dose_relative=0,
            peak_relative=0,
            peak_shift_s=0,
            pair=(a["dose"], b["dose"]),
        )

    def gate(result):
        calls.append(result["pair"])
        if len(calls) == failure:
            result["peak_relative"] = -0.02
        check(result)

    monkeypatch.setattr(refine, "run_day", stub)
    monkeypatch.setattr(refine, "compare", compare)
    monkeypatch.setattr(refine, "_check", gate)
    if failure:
        with pytest.raises(ValueError, match="unresolved"):
            refine.replay(tmp_path / "days")
    else:
        refine.replay(tmp_path / "days")
    expected = []
    for field, levels in refine.LEVELS.items():
        middle, base, fine = [
            tuple(vars(Settings(**{field: value})).values())
            for value in levels[1:]
        ]
        expected.extend([(middle, base), (base, fine)])
    assert calls == expected[:failure]


def test_injected_energy_error(monkeypatch):
    """A perturbation to the top reflected flux must stop the handoff."""
    from types import SimpleNamespace

    original = day._solve

    def broken(*args):
        solved = original(*args)
        return SimpleNamespace(
            up=solved.up + 1.0,
            direct_down=solved.direct_down,
            diffuse_down=solved.diffuse_down,
            absorption=solved.absorption,
        )

    monkeypatch.setattr(day, "_solve", broken)
    with pytest.raises(ValueError, match="spectral energy balance"):
        run_day()


def test_negative_layer_with_closed_column(monkeypatch):
    """An interior flux shift cancels in the column but reverses one layer."""
    original = day._solve

    def changed(*args):
        solved = original(*args)
        up = solved.up.copy()
        up[1] -= 2 * solved.absorption[0]
        result = replace(solved, up=up)
        assert np.any(result.absorption[0] < 0)
        assert_allclose(
            result.absorption.sum(axis=0),
            solved.absorption.sum(axis=0),
            rtol=1e-13,
        )
        return result

    monkeypatch.setattr(day, "_solve", changed)
    with pytest.raises(ValueError, match="invalid spectral energy balance"):
        run_day()
