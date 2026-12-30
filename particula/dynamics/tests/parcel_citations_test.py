"""Only calculations contributing to accepted parcel and energy results count."""

from dataclasses import replace

import numpy as np
import pytest
from particula import Aerosol, citations
from particula.citations._collection import attempt
from particula.dynamics import optical_heating
from particula.dynamics.parcel import CP, ParcelRK23, run_parcel
from particula.dynamics.statistical_heating import get_statistical_heating
from particula.dynamics.tests.multibox_runnable_test import batch
from particula.dynamics.tests.optical_heating_test import DT, illuminated_state
from particula.dynamics.tests.parcel_fixtures import (
    parcel_trace_fixture,  # noqa: F401
)
from particula.dynamics.tests.statistical_parcel_test import (
    _bind,
    _make_cloud_parcel,
)
from particula.execution.cpu_simulation import CPUSimulation
from particula.flow.kinematic.parcel_wind import CirrusWave, TabulatedUpdraft
from particula.optics import OpticalConfig
from particula.optics.solar import SolarInput
from particula.optics.surface import lambertian_surface


def _uses(report):
    return {
        scope
        for snapshot in report.snapshots()
        for scope in snapshot.data()["observed"]
    }


def _layer():
    state, _ = _make_cloud_parcel(wet_seed=True)
    wave = np.array([450e-9, 650e-9])
    return (
        state.particles,
        OpticalConfig(wave, particle_index=1.5 + 0.08j),
        SolarInput(wave, 0.7, 2e9, 0.0),
        lambertian_surface(wave, 0.1),
    )


def test_calculated_and_prescribed_parcel_heat(trace, tmp_path):
    """An equal temperature history cannot identify the source of W/kg."""
    args = _layer()
    options = dict(updraft=0.0, timestep=1.0, steps=2, phase_exchange=False)
    with citations.collect() as computed:
        layer = get_statistical_heating(
            *args,
            interface_height=[1000, 0],
            layer_box_ids=(0,),
            heat_capacity=1200,
        )
        # Match the K/s tendency using this parcel's constant dry cp.
        power = CP * layer.temperature_rate[0]
        heated = run_parcel(trace.initial, heating_rate=power, **options)
    with citations.collect() as prescribed:
        supplied = run_parcel(trace.initial, heating_rate=power, **options)
    with citations.collect() as control:
        dark = run_parcel(trace.initial, **options)
    assert heated.temperature[-1] > dark.temperature[-1]
    np.testing.assert_array_equal(heated.temperature, supplied.temperature)
    np.testing.assert_allclose(
        heated.temperature - dark.temperature,
        heated.time * layer.temperature_rate[0],
        rtol=0,
        atol=2e-13,
    )
    assert {"heating.layer", "optics.shortwave", "optics.population"} <= _uses(
        computed.cite()
    )
    assert "Crnivec2019HeatingRates" in computed.cite().data()["works"]
    assert "Sageev1984LaserHeating" not in computed.cite().data()["works"]
    bibliography = tmp_path / "heating.bib"
    computed.cite().export(bibliography, format="bibtex")
    assert r"{\v{C}}rnivec" in bibliography.read_text()
    for run in (control, prescribed):
        assert _uses(run.cite()) == {
            "parcel.thermodynamics",
            "parcel.equilibrium",
            "gas.vapor_pressure.clausius_clapeyron",
        }
        assert "Crnivec2019HeatingRates" not in run.cite().data()["works"]


def test_failed_column_discards_population_optics():
    """A bad interface order fails after optical integration."""
    args = _layer()
    with citations.collect() as run, pytest.raises(ValueError):
        get_statistical_heating(
            *args,
            interface_height=[0, 1000],
            layer_box_ids=(0,),
            heat_capacity=1200,
        )
    assert not _uses(run.cite())


@pytest.mark.parametrize("irradiance", [0, 9e4])
def test_droplet_capture(irradiance):
    """A dark equilibrium gives no optical energy to the droplets."""
    state, process = illuminated_state(irradiance=irradiance)
    owner = CPUSimulation(state, process, time_step=DT, capture_citations=True)
    owner.step(0)
    assert not _uses(owner.cite(mode="observed"))
    owner.step(DT)
    observed = owner.cite(mode="observed")
    with citations.collect() as direct:
        process.execute(state, DT)
    np.testing.assert_array_equal(
        owner.snapshot().particles.masses, state.particles.masses
    )
    expected = (
        {
            "heating.droplet.implicit",
            "optics.homogeneous",
            "optics.efficiencies",
            "optics.area",
            "activity.kappa",
            "gas.vapor_pressure.buck.liquid",
        }
        if irradiance
        else set()
    )
    assert _uses(observed) == expected | {"particula"}
    assert _uses(direct.cite()) == expected
    assert ("Sageev1984LaserHeating" in observed.data()["works"]) == bool(
        irradiance
    )


def test_failed_and_discarded_heating():
    """Roll back earlier boxes and successful but unselected trials."""
    single, light = illuminated_state()
    expanded = batch(single)
    state = Aerosol(
        particles=expanded.particles,
        gas=expanded.gas,
        environment=expanded.environment,
    )
    light.attach_fields(state)
    state.environment.temperature[1] = 373.15
    state.gas.concentration[1, 1] = 1.0
    before = state.particles.masses.copy()
    with citations.collect() as run:
        with pytest.raises(ValueError, match="temperature left"):
            light.execute(state, DT)
        with attempt():
            light.execute(single, DT)
    np.testing.assert_array_equal(before, state.particles.masses)
    assert not _uses(run.cite())


def test_rejected_cycle_discards_earlier_heating():
    """Two native processes share the cycle acceptance boundary."""
    state, light = illuminated_state()
    hot = optical_heating.OpticalHeating(
        light.optics, [1e12], gas_water="water", name="second"
    )
    hot.attach_fields(state)
    owner = CPUSimulation(
        state, light | hot, time_step=DT, capture_citations=True
    )
    with pytest.raises(ValueError, match="temperature left"):
        owner.step(DT)
    assert owner.time == 0
    assert not _uses(owner.cite(mode="observed"))


def test_replaced_heating_step(monkeypatch):
    """A substituted thermal result cannot establish the native model."""
    state, light = illuminated_state()
    original = optical_heating.heating_step
    monkeypatch.setattr(
        optical_heating, "heating_step", lambda *a: original(*a)
    )
    with citations.collect() as run:
        light.execute(state, DT)
    assert not _uses(run.cite())


@pytest.mark.parametrize("kind", ["mass", "thermal"])
def test_parcel_growth(trace, kind):
    """Resolve optional accommodation laws separately from continuum growth."""
    key = kind + "_accommodation"
    options = dict(updraft=0.1, timestep=0.05, steps=2)
    expected = run_parcel(trace.initial, **options, **{key: 0.3})
    with citations.collect() as run:
        actual = run_parcel(trace.initial, **options, **{key: 0.3})
    np.testing.assert_array_equal(actual.wet_radius, expected.wet_radius)
    assert _uses(run.cite()) == {
        "parcel.thermodynamics",
        "parcel.equilibrium",
        "parcel.growth",
        "parcel." + key,
        "gas.thermal_conductivity",
        "gas.vapor_pressure.clausius_clapeyron",
    }


def test_updraft_and_failed_ascent(trace):
    """Keep wave calculations with their returned trajectory only."""
    initial = replace(trace.initial, vapor=0.0)
    options = dict(steps=1, timestep=1.0, phase_exchange=False)
    with citations.collect() as rejected, pytest.raises(ValueError):
        run_parcel(
            initial, updraft=CirrusWave(), heating_rate=np.nan, **options
        )
    assert not _uses(rejected.cite())
    with citations.collect() as wave:
        run_parcel(initial, updraft=CirrusWave(), **options)
    with citations.collect() as table:
        run_parcel(initial, updraft=TabulatedUpdraft([0, 1], [1, 1]), **options)
    assert _uses(table.cite()) == {
        "parcel.thermodynamics",
        "gas.vapor_pressure.clausius_clapeyron",
    }
    assert _uses(wave.cite()) == _uses(table.cite()) | {"flow.cirrus"}


@pytest.mark.parametrize("exchange", [False, True])
def test_statistical_handoff(exchange):
    """Only the integration consumes an active vapor surface calculation."""
    state, reference = _make_cloud_parcel(wet_seed=True)
    with citations.collect() as setup:
        handoff = _bind(state, reference)
    with citations.collect() as evolution:
        trajectory = run_parcel(
            handoff.initial,
            updraft=1,
            timestep=1e-4,
            steps=1,
            phase_exchange=exchange,
        )
    with citations.collect() as read:
        handoff.aerosol_at(trajectory, -1)
    for run in (setup, read):
        assert "parcel.multivapor" not in _uses(run.cite())
    expected = {"parcel.multivapor", "gas.vapor_pressure.clausius_clapeyron"}
    if exchange:
        expected |= {"parcel.surface_balance", "gas.thermal_conductivity"}
    assert _uses(evolution.cite()) == expected
    assert "Rothenberg2016Activation" in evolution.cite().data()["works"]


def test_replay_uses_only_new_growth(trace):
    """Trace provenance and stored wet radii confer no ascent credit."""
    pytest.importorskip("warp")
    from particula.dynamics.parcel_replay import replay

    with citations.collect() as run:
        result = replay(trace, max_step=0.125)
    with citations.collect() as restored:
        replay(trace, checkpoint=result.checkpoint, max_step=0.125)
    assert not _uses(restored.cite())
    assert _uses(run.cite()) == {
        "parcel.replay",
        "parcel.growth",
        "parcel.equilibrium",
        "gas.vapor_pressure.clausius_clapeyron",
        "gas.thermal_conductivity",
    }


def test_accepted_motion_only(trace):
    """A capacity failure discards the terminal-speed calculation."""
    pytest.importorskip("warp")
    from particula.dynamics.tests.parcel_motion_test import (
        MotionState,
        advance_motion,
        column,
        tracer,
    )

    cells = column(trace, (2, 1, 1))
    start = MotionState(0.0, (tracer("A", "0", (0.5, 0.5, 0.5)),))
    options = dict(air_velocity=(1, 0, 0), duration=0.75)
    with (
        citations.collect() as rejected,
        pytest.raises(ValueError, match="capacity"),
    ):
        advance_motion(cells, start, capacity={"0": 1, "1": 0}, **options)
    assert not _uses(rejected.cite())
    with citations.collect() as accepted:
        end = advance_motion(cells, start, capacity=1, **options)
    assert end.particles[0].position[2] < 0.5
    assert "parcel.motion" in _uses(accepted.cite())
    assert "Mailler2023AerSett" in accepted.cite().data()["works"]


@pytest.mark.parametrize("case", ["dark", "lossless", "disjoint"])
def test_unheated_column_retains_flux_diagnostics(case):
    """Lossless flux roundoff and unilluminated absorbers supply no heat."""
    particles, _, _, surface = _layer()
    wave = np.array([450e-9, 650e-9])
    index = [1.5, 1.5 if case == "lossless" else 1.5 + 0.08j]
    beam = [0.0 if case == "dark" else 2e9, 2e9 if case == "lossless" else 0.0]
    with citations.collect() as run:
        layer = get_statistical_heating(
            particles,
            OpticalConfig(wave, particle_index=index),
            SolarInput(wave, 0.7, beam, 0.0),
            surface,
            interface_height=[1000, 0],
            layer_box_ids=(0,),
            heat_capacity=1200,
        )
    np.testing.assert_allclose(layer.power_density, 0, atol=1e-14)
    assert "optics.shortwave" in _uses(run.cite())
    assert "heating.layer" not in _uses(run.cite())
    assert "Crnivec2019HeatingRates" not in run.cite().data()["works"]


@pytest.mark.parametrize(
    "device,exchange",
    [("cpu", True), ("cpu", 1), ("warp:cpu", True), ("cuda:0", True)],
)
def test_zero_count_class_still_evolves(trace, device, exchange):
    """A diagnostic class has a wet radius even without inventory feedback."""
    if device != "cpu":
        wp = pytest.importorskip("warp")
        if device == "cuda:0" and not wp.is_cuda_available():
            pytest.skip("requires an NVIDIA CUDA device")
    initial = replace(trace.initial, number=np.zeros_like(trace.initial.number))
    options = dict(updraft=1.0, timestep=1.0, steps=2, device=device)
    with citations.collect() as run:
        wet = run_parcel(initial, phase_exchange=exchange, **options)
    with citations.collect() as frozen:
        fixed = run_parcel(initial, phase_exchange=False, **options)
    assert np.all(wet.wet_radius[-1] > fixed.wet_radius[-1])
    assert "parcel.growth" in _uses(run.cite())
    assert "parcel.growth" not in _uses(frozen.cite())


def test_supplied_terminal_speed(trace, monkeypatch):
    """Replacing Stokes speed inside the system query cannot earn credit."""
    pytest.importorskip("warp")
    from particula.dynamics.tests.parcel_motion_test import (
        MotionState,
        advance_motion,
        column,
        tracer,
    )
    from particula.particles.properties import settling_velocity

    start = MotionState(0.0, (tracer("A", "0", (0.5, 0.5, 0.5)),))
    monkeypatch.setattr(
        settling_velocity,
        "get_particle_settling_velocity",
        lambda *args, **kwargs: 1e-4,
    )
    with citations.collect() as run:
        advance_motion(
            column(trace),
            start,
            duration=0.1,
            air_velocity=(0, 0, 0),
            capacity=1,
        )
    assert not _uses(run.cite())
    if hasattr(settling_velocity, "_stokes_method"):
        monkeypatch.undo()
        monkeypatch.setattr(
            settling_velocity, "_stokes_method", lambda: lambda **kwargs: 1e-4
        )
        with citations.collect() as substituted:
            advance_motion(
                column(trace),
                start,
                duration=0.1,
                air_velocity=(0, 0, 0),
                capacity=1,
            )
        assert not _uses(substituted.cite())


@pytest.mark.parametrize("adaptive", [None, ParcelRK23()])
def test_precomputed_warp_output(trace, monkeypatch, adaptive):
    """A replacement backend returning an existing trace used no solver."""
    pytest.importorskip("warp")
    from particula.gpu.kernels import parcel, parcel_rk23

    result = run_parcel(trace.initial, updraft=1.0, timestep=1.0, steps=2)
    if adaptive is None:
        monkeypatch.setattr(parcel, "run_warp_parcel", lambda *args: result)
    else:
        monkeypatch.setattr(
            parcel_rk23, "run_adaptive_parcel", lambda *args: result
        )
    with citations.collect() as run:
        run_parcel(
            trace.initial,
            updraft=1.0,
            timestep=1.0,
            steps=2,
            adaptive=adaptive,
            device="warp:cpu",
        )
    assert _uses(run.cite()) == {"parcel.equilibrium"}


def test_initial_root_eligibility(trace, monkeypatch):
    """Neither zero humidity nor a replacement vapor law proves a root."""
    from particula.dynamics import parcel

    options = dict(updraft=0.0, timestep=1.0, steps=2, phase_exchange=False)
    dry = replace(trace.initial, pressure=1.0, vapor=5e-324)
    with citations.collect() as run:
        result = run_parcel(dry, **options)
    np.testing.assert_array_equal(result.wet_radius[0], dry.dry_radius)
    assert "parcel.equilibrium" not in _uses(run.cite())
    law = parcel._saturation_pressure
    monkeypatch.setattr(parcel, "_saturation_pressure", lambda t: law(t))
    with citations.collect() as supplied:
        run_parcel(trace.initial, **options)
    assert not _uses(supplied.cite())


def test_unresolved_energy_and_custom_advance(monkeypatch):
    """Only a native energy update can accept the staged droplet optics."""
    state, light = illuminated_state(irradiance=1e-305)
    with citations.collect() as run:
        light.execute(state, 1e-20)
    assert not _uses(run.cite())
    state, light = illuminated_state()
    monkeypatch.setattr(optical_heating._WATER, "phase", "liquid")
    with citations.collect() as supplied:
        light.advance(state, time=0.0, time_step=DT, context=None)
    assert not _uses(supplied.cite())


@pytest.mark.parametrize("dark", [True, False])
def test_distinct_thermal_and_vapor_terms(dark):
    """Separate dark evaporation from illumination without water loss."""
    state, light = illuminated_state(
        irradiance=0 if dark else 1e3, gas_offset=-0.001 if dark else 0.01
    )
    with citations.collect() as run:
        light.execute(state, DT)
    expected = (
        {"activity.kappa", "gas.vapor_pressure.buck.liquid"}
        if dark
        else {
            "heating.droplet.implicit",
            "optics.homogeneous",
            "optics.efficiencies",
            "optics.area",
        }
    )
    assert _uses(run.cite()) == expected


def test_published_substep_survives_later_failure():
    """A direct batch retains its first successful state and citations."""
    from particula import _cpu_batch

    state, light = illuminated_state(irradiance=4e7)
    expected, single = illuminated_state(irradiance=4e7)
    with citations.collect() as completed:
        single.execute(expected, DT)
    with citations.collect() as partial:
        with pytest.raises(ValueError, match="temperature left"):
            light.execute(state, 2 * DT, sub_steps=2)
    for key, value in _cpu_batch.arrays(expected).items():
        np.testing.assert_array_equal(_cpu_batch.arrays(state)[key], value)
    assert "heating.droplet.implicit" in _uses(completed.cite())
    assert _uses(partial.cite()) == _uses(completed.cite())


@pytest.mark.parametrize("time_step", [0.0, DT])
def test_validation_optics_are_not_heating(monkeypatch, time_step):
    """Optics queried by a replacement validator supply no accepted heat."""
    state, light = illuminated_state()
    original = light.validate

    def validate(aerosol):
        optical_heating.particle_optics(aerosol.particles, light.optics)
        original(aerosol)

    monkeypatch.setattr(light, "validate", validate)
    with citations.collect() as run:
        light.execute(state, time_step)
    assert not _uses(run.cite())
