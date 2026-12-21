"""Independent checks for the isolated CAS3 transfer and filtered lamp."""

import runpy
from copy import deepcopy
from itertools import pairwise
from math import exp, expm1, pi, sqrt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from particula.dynamics.chemistry import ReactionMechanism
from particula.dynamics.chemistry.catalog.spectral_photolysis import (
    synthetic_no2_photolysis,
)
from particula.dynamics.chemistry.process import GasChemistry
from particula.dynamics.condensation.species_mapping import (
    CondensationSpeciesMap,
)
from particula.execution.cpu_simulation import CPUSimulation
from scipy.constants import R, c, h

ROOT = Path(__file__).resolve().parents[1]
SOURCE = (
    ROOT
    / "docs/studies/examples/coupled-populations/radiation/soap_transfer.py"
)


@pytest.fixture(scope="module")
def demo():
    """Read the maintained source without executing the figure."""
    return SimpleNamespace(**runpy.run_path(str(SOURCE)))


@pytest.mark.parametrize("scheme", ["pmcamx-soap", "pmcamx-soap-alt"])
def test_external_terms(demo, scheme, monkeypatch):
    """Compare each gas term with isolated SOACHEM and independent losses."""
    monkeypatch.chdir(ROOT)
    call = demo.source(scheme)
    terms = demo.imported_mass(call, "CAS3")
    # The host rounds the remaining exponential before subtraction.
    reacted = 1 - float(
        np.float32(exp(-8.1e-13 * 2.608e14 * 101325 / 300 * 1e-7))
    )
    production = reacted * 1.4 * (0.7 * 0.0046 + 0.3 * 0.0023)
    loss = 1 - float(np.float32(exp(-880641.0 * 1e-7)))
    gain = 0.001 * loss * 1.075
    expected = [0, production, gain, production * loss, 1.262570440e-4]
    factor = 101325 / (8.3144 * 300) * 150e-9
    for volume in (0.25, 2.0):
        for key, ppm in zip(
            ("initial", "production", "aging_gain", "aging_loss", "final"),
            expected,
            strict=True,
        ):
            for scale in (1.0, volume):
                assert terms[key] * scale == pytest.approx(
                    ppm * factor * scale, rel=5e-7, abs=0
                )
    bins = call["bins_ppm"]
    assert bins["CAS2"]["final"] == pytest.approx(
        production * loss * 1.075, rel=5e-7, abs=0
    )
    excess = (production + 0.001) * loss * 0.075
    assert call["aging_excess_ppm"] == pytest.approx(excess, rel=5e-7, abs=0)
    sink = 0.001 * (1 - float(np.float32(exp(-3522564.0 * 1e-7))))
    for name in ("COO1", "COOB1"):
        assert bins[name]["unpaired_loss"] == pytest.approx(
            sink, rel=5e-7, abs=0
        )
    assert call["unpaired_loss_ppm"] == pytest.approx(2 * sink, rel=5e-7, abs=0)
    for volume in (0.25, 2.0):
        budget = demo.external_terms(call, volume)
        for key, ppm, mass in (
            ("production", production, 150),
            ("excess", excess, 150),
            ("COO1", -sink, 250),
            ("COOB1", -sink, 250),
        ):
            assert budget[key] == pytest.approx(
                ppm * factor * volume * mass / 150, rel=5e-7, abs=0
            )
        initial = 0.001 * factor * volume * (1 + 500 / 150)
        assert budget["initial"] == pytest.approx(initial, rel=1e-14, abs=0)
        assert budget["final"] == pytest.approx(
            initial
            + factor * volume * (production + excess - 2 * sink * 250 / 150),
            rel=5e-7,
            abs=0,
        )
    # Removing a sink leaves the bin endpoints intact but breaks the ledger.
    with monkeypatch.context() as missing:
        missing.setitem(bins["COO1"], "unpaired_loss", 0.0)
        with pytest.raises(AssertionError):
            demo.external_terms(call, 2.0)
    bins["CNSB2"]["initial"] = 0.001
    with pytest.raises(ValueError, match="Missing mass evidence"):
        demo.external_terms(call, 2.0)
    for name in ("CNSB2", "CNSB1", "COOB1"):
        with pytest.raises(ValueError, match="Only CAS3"):
            demo.imported_mass(call, name)


def _radius(coating):
    volume = (coating / 1500 + 1e-8 / 1000) / 2e9
    return (3 * volume / (4 * pi)) ** (1 / 3)


def _flux(vapor, coating):
    """Evaluate the transport and Kelvin equations in mass units."""
    r = _radius(coating)
    viscosity = 1.716e-5 * (300 / 273.15) ** 1.5 * (273.15 + 110.4) / 410.4
    kn = viscosity / 101325 * sqrt(pi * R * 300 / (2 * 0.150)) / r
    beta = 0.075 * (1 + kn) / (kn**2 + kn + 0.0283 * kn + 0.075)
    activity = (coating / 150) / (coating / 150 + 1e-8 / 220)
    kelvin = exp(2e-10 * 0.150 / (1500 * R * 300 * r))
    return 4 * pi * r * 1.18e-5 * beta * (vapor - 1e-8 * activity * kelvin)


@pytest.mark.parametrize("volume", [0.25, 2.0])
@pytest.mark.parametrize(("vapor", "coating"), [(2e-8, 0.0), (0.0, 2e-8)])
def test_single_cycle(demo, volume, vapor, coating):
    """Gas conversion precedes exchange, including net evaporation."""
    state = demo.chamber(volume, vapor, coating=coating, precursor=1e-8)
    end, ledger = demo.interval(state, 0, 1, 1, 0.002)
    reacted = -1e-8 * expm1(-0.002)
    per_particle = _flux(vapor + reacted, coating)
    transfer = per_particle * 2e9
    assert (transfer > 0) == (coating == 0)
    final = coating + transfer
    measured = demo.observe(end)
    assert measured["radius_nm"] == pytest.approx(
        _radius(final) * 1e9, rel=1e-11
    )
    assert measured["fraction"] == pytest.approx(
        final / (1e-8 + final), rel=1e-10, abs=0
    )
    particles = end.particles
    assert particles.population[0, 0] == volume * 2e9
    assert particles.masses[0, 0, 0] - state.particles.masses[
        0, 0, 0
    ] == pytest.approx(per_particle, rel=1e-10, abs=0)
    for scale, unit, particle in (
        (1, "kg_m3", particles.species_mass_density),
        (volume, "kg", particles.species_mass_inventory),
    ):
        np.testing.assert_allclose(
            particle[0], np.array([final, 1e-8]) * scale, rtol=1e-10, atol=0
        )
        expected = [1e-8 - reacted, vapor + reacted - transfer]
        np.testing.assert_allclose(
            end.gas.concentration[0] * scale,
            np.array(expected) * scale,
            rtol=1e-10,
            atol=0,
        )
        for name, conversion, other in (
            ("X", -reacted, 0),
            ("CAS3", reacted, -transfer),
        ):
            row = ledger["species"][name]
            assert row["chemistry"][unit] == pytest.approx(
                conversion * scale, rel=2e-9, abs=0
            )
            assert row["other_processes"][unit] == pytest.approx(
                other * scale, rel=1e-10, abs=0
            )
            assert row["replacement"][unit] == row["target_change"][unit] == 0


@pytest.mark.parametrize("empty", [True, False])
def test_controls(demo, empty):
    """Both an absent seed and an empty map isolate gas chemistry."""
    state = demo.chamber(2.0, 2e-9, precursor=1e-8, empty=empty)
    end, ledger = demo.interval(state, 0, 5, 5, 0.002, enabled=empty)
    np.testing.assert_array_equal(end.particles.masses, state.particles.masses)
    assert ledger["species"]["CAS3"]["other_processes"]["kg"] == 0
    assert end.gas.concentration[0, 1] == pytest.approx(
        2e-9 - 1e-8 * expm1(-0.01), rel=1e-9, abs=0
    )


def test_integer_box_inputs(demo):
    """Whole m³ and zero gas inventories still use the native schema."""
    state = demo.chamber(2, 0, precursor=0)
    assert state.particles.volume.dtype == np.float64
    assert state.gas.concentration.dtype == np.float64
    np.testing.assert_array_equal(state.particles.volume, [2.0])
    np.testing.assert_array_equal(state.gas.concentration, [[0.0, 0.0]])


def test_float32_box_volume(demo):
    """Scale count with the stored volume without rounding the product."""
    volume = np.float32(0.15)
    particles = demo.chamber(volume, 0).particles
    assert particles.volume[0] == float(volume)
    assert particles.population[0, 0] / particles.volume[0] == demo.NUMBER
    assert particles.species_mass_density[0, 1] == pytest.approx(
        demo.SEED, rel=1e-15, abs=0
    )


def test_seedless_fraction(demo, monkeypatch):
    """Distinguish pure coating from an empty sample."""
    monkeypatch.setitem(demo.chamber.__globals__, "SEED", 0.0)
    coated = demo.chamber(2.0, 0.0, coating=1e-8)
    empty = demo.chamber(2.0, 0.0, empty=True)
    assert demo.observe(coated)["fraction"] == 1.0
    assert demo.observe(empty)["fraction"] == 0.0


@pytest.mark.parametrize("temperature", [298.0, 310.0])
def test_changed_box_temperature(demo, monkeypatch, temperature):
    """Both paths reject an edited box before changing either phase."""
    state = demo.chamber(0.25, 20e-9)
    state.environment.temperature[0] = temperature
    gas = state.gas.concentration.copy()
    masses = state.particles.masses.copy()
    population = state.particles.population.copy()
    with pytest.raises(ValueError, match="away from 300 K"):
        demo.interval(state, 0, 10, 10, 0.0)
    monkeypatch.setitem(
        demo.equilibration.__globals__, "chamber", lambda *a, **kw: state
    )
    with pytest.raises(ValueError, match="away from 300 K"):
        demo.equilibration(20e-9, 0.0)
    np.testing.assert_array_equal(state.environment.temperature, [temperature])
    np.testing.assert_array_equal(state.gas.concentration, gas)
    np.testing.assert_array_equal(state.particles.masses, masses)
    np.testing.assert_array_equal(state.particles.population, population)
    assert not state.fields.specs


def test_rollback(demo):
    """A reversed gas order fails after the gas process stages a change."""
    state = demo.chamber(2.0, 1e-9, precursor=1e-8)
    gas = demo.reaction(state, 0.002)
    gas.initialize_budget(state)
    transfer = demo.exchange(state)
    transfer.condensation_strategy.species_map = CondensationSpeciesMap(
        ("CAS3", "X"), ((0, 0),)
    )
    owner = CPUSimulation(state, gas | transfer, time_step=5)
    with pytest.raises(ValueError, match="complete gas order"):
        owner.step(5)
    assert owner.time == owner.completed_steps == 0
    after = owner.snapshot()
    np.testing.assert_array_equal(
        after.gas.concentration, state.gas.concentration
    )
    np.testing.assert_array_equal(
        after.particles.masses, state.particles.masses
    )
    assert gas.report(after) == gas.report(state)


@pytest.mark.parametrize(
    "total,coating,reference",
    [
        (20e-9, 0.0, (6.623734474, 13.376265526)),
        (20e-9, 20e-9, (6.623734474, 13.376265526)),
        (0.76932757507e-9, 0.0, (0.448885441, 0.320442171)),
    ],
)
def test_isolated_equilibrium(demo, total, coating, reference):
    """Compare both phases with EQPARTO and the ideal activity balance."""
    end = demo.equilibration(total, coating)
    phases = np.array([end["vapor"], end["coating"]])
    np.testing.assert_allclose(phases * 1e9, reference, atol=2e-6, rtol=0)
    assert phases.sum() == pytest.approx(total, rel=1e-13, abs=0)
    assert phases[0] == pytest.approx(
        1e-8 / (1 + 1e-8 * 150 / (220 * phases[1])), rel=1e-9, abs=0
    )


@pytest.mark.parametrize("coating", [0.0, 8e-9])
def test_filtered_beam(demo, coating):
    """Resolve the two bands independently by Beer attenuation."""
    particles = demo.chamber(0.25, 0.0, coating=coating).particles
    config = demo.OpticalConfig(
        [350e-9, 400e-9], species_index=[[1.55 + 0.04j, 1.45 + 0.01j]] * 2
    )
    first, second = demo.population_optics(particles, config).extinction[0]
    expected = (
        10 * exp(-1000 * first) * 350e-9 * 1e-22
        + 8 * exp(-1000 * second) * 400e-9 * 0.25e-22
    ) / (h * c)
    assert demo.frequency(particles) == pytest.approx(
        expected, rel=1e-13, abs=0
    )


def test_feedback(demo):
    """Recover the exact accumulated dose from successive left endpoints."""
    vapor = 0.76932757507e-9
    clear = demo.experiment(vapor, depth_scale=0.0)
    frozen = demo.experiment(vapor, frozen=True)
    updated = demo.experiment(vapor)
    darkened = demo.experiment(vapor, depth_scale=2)
    exact = (10 * 350e-9 * 1e-22 + 8 * 400e-9 * 0.25e-22) / (h * c)
    for row in clear:
        assert row["j"] == pytest.approx(exact, rel=1e-14)
    assert updated[0]["j"] == frozen[0]["j"]
    assert updated[-1]["j"] < updated[0]["j"]
    cases = [clear, frozen, updated, darkened]
    for a, b in pairwise(cases):
        assert a[-1]["x"] < b[-1]["x"]
        assert a[-1]["coating"] > b[-1]["coating"]
    for row in updated:
        current = demo.chamber(2.0, row["vapor"], coating=row["coating"])
        assert row["j"] == pytest.approx(
            demo.frequency(current.particles), rel=1e-13, abs=0
        )
    for trace in cases:
        dose = 0.0
        for a, b in pairwise(trace):
            dose += a["j"] * (b["time"] - a["time"])
            assert b["x"] == pytest.approx(2e-8 * exp(-dose), rel=3e-9, abs=0)
            assert b["x"] + b["vapor"] + b["coating"] == pytest.approx(
                2e-8 + vapor, rel=2e-13, abs=0
            )


def test_refinement(demo):
    """Halve one clock at a time with the other held constant."""

    def endpoint(optical, step):
        row = demo.experiment(0.76932757507e-9, optical=optical, step=step)[-1]
        return np.array(
            [
                row[key]
                for key in (
                    "j",
                    "x",
                    "vapor",
                    "coating",
                    "radius_nm",
                    "fraction",
                )
            ]
        )

    middle = endpoint(15, 5)
    for triple in (
        (endpoint(60, 5), endpoint(30, 5), middle),
        (middle, endpoint(15, 2.5), endpoint(15, 1.25)),
    ):
        coarse, fine = np.abs(np.diff(triple, axis=0))
        assert np.all(fine < 0.6 * coarse)


def test_missing_inputs(demo, monkeypatch):
    """The lamp supplies neither elemental identities nor a photolysis lock."""
    state = demo.chamber(2.0, 1e-9)
    raw = demo.reaction(state, 0.002).bound.mechanism.to_dict()
    raw["species"] = {"gas:X": {}, "gas:CAS3": {}}
    with pytest.raises(ValueError, match="elemental compositions"):
        GasChemistry(
            ReactionMechanism.from_dict(raw).bind(state.gas), track_budget=True
        )
    raw["reactions"][0]["rate"] = {"type": "photolysis", "units": "1/s"}
    with pytest.raises(ValueError, match="lock and supplied J"):
        ReactionMechanism.from_dict(raw).bind(state.gas)
    with pytest.raises(ValueError, match="spectrum"):
        synthetic_no2_photolysis(
            inputs={
                "format": "particula.closed-gas-inputs/1",
                "provenance": "Broadband rejection",
                "units": "mol/m^3",
                "columns": [],
                "temperature_K": 300,
                "pressure_Pa": 101325,
                "duration_s": 600,
            },
            spectrum={"broadband_W_m2": 18},
        )
    monkeypatch.setitem(demo.exchange.__globals__, "TEMPERATURE", 298)
    with pytest.raises(ValueError, match="away from 300 K"):
        demo.exchange(state)


def _check_dry_phases(demo, result, volume, total, coating, stop, host):
    """Check each phase against the flux integral and the isolated endpoint."""
    measured = demo.observe(result)
    assert result.particles.population[0, 0] == volume * 2e9
    assert measured["x"] == 0
    phases = np.array([measured["vapor"], measured["coating"]])
    assert np.all(phases >= 0)
    np.testing.assert_allclose(
        phases, [total - coating, coating], rtol=1e-9, atol=1e-22
    )
    assert phases.sum() == pytest.approx(total, rel=1e-12, abs=0)
    np.testing.assert_allclose(
        result.particles.species_mass_inventory[0],
        np.array([coating, 1e-8]) * volume,
        rtol=1e-9,
        atol=1e-22 * volume,
    )
    assert measured["radius_nm"] == pytest.approx(
        _radius(coating) * 1e9, rel=1e-9
    )
    assert measured["fraction"] == pytest.approx(
        coating / (coating + 1e-8), abs=1e-9
    )
    if stop == 3600:
        np.testing.assert_allclose(phases * 1e9, host, atol=2e-6, rtol=0)


def _check_dry_restarts(process, device, checkpoints, references):
    """Compare each restore and continuation with the uninterrupted run."""
    from particula.dynamics.chemistry.tests.resolved_test import (
        _same_state,
        _snapshot,
    )

    for start, checkpoint in checkpoints.items():
        with process.resume(checkpoint, device=device) as restored:
            _same_state(
                _snapshot(restored, start // 10, start), references[start]
            )
            if device == "cuda:0":
                restored.capture()
                _same_state(
                    _snapshot(restored, start // 10, start), references[start]
                )
            for stop, expected in references.items():
                if stop > start:
                    restored.run(stop // 10 - restored.completed_steps)
                    _same_state(_snapshot(restored, stop // 10, stop), expected)


@pytest.mark.parametrize(
    "volume,total,coating,host",
    [
        (0.25, 20e-9, 0.0, (6.623734474, 13.376265526)),
        (2.0, 20e-9, 20e-9, (6.623734474, 13.376265526)),
        (2.0, 0.76932757507e-9, 0.0, (0.448885441, 0.320442171)),
    ],
)
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_prepared_dry_exchange(demo, volume, total, coating, host, device):
    """Check four prepared substeps against matched NumPy steps and hand fluxes."""
    wp = pytest.importorskip("warp")
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    from particula.dynamics.chemistry.tests.resolved_test import (
        _check_metadata,
        _snapshot,
    )

    state = demo.chamber(volume, total - coating, coating=coating)
    inputs = deepcopy(state)
    vapor_pressure = 10e-9 * R * 300 / 0.150
    process = demo.exchange(state)
    cpu = CPUSimulation(state, process, time_step=2.5)
    references = {}
    checkpoints = {}
    with process.prepare(state, device=device, time_step=10.0) as prepared:
        if device == "cuda:0":
            prepared.capture()
        for stop in (0, 10, 180, 360, 1800, 3600):
            if stop:
                prepared.run(stop // 10 - prepared.completed_steps)
            while cpu.time < stop:
                coating += 2.5 * 2e9 * _flux(total - coating, coating)
                cpu.step(stop)
            host_state = _snapshot(cpu, int(stop / 2.5), stop)
            device_state = _snapshot(prepared, stop // 10, stop)
            _check_metadata(host_state, inputs)
            _check_metadata(device_state, inputs, vapor_pressure=vapor_pressure)
            for result in (host_state, device_state):
                _check_dry_phases(
                    demo, result, volume, total, coating, stop, host
                )
            if stop >= 180:
                references[stop] = deepcopy(device_state)
            if stop in (180, 1800):
                checkpoints[stop] = prepared.checkpoint()

    _check_dry_restarts(process, device, checkpoints, references)


@pytest.mark.parametrize("initialized", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_lamp_requires_cpu_budget(demo, initialized, device):
    """Prepared exchange must reject the lamp without changing its budget."""
    wp = pytest.importorskip("warp")
    if device == "cuda:0" and not wp.is_cuda_available():
        pytest.skip("CUDA device unavailable")
    from particula import ProcessRegistry
    from particula.dynamics.chemistry.adapter import GasChemistryAdapter
    from particula.dynamics.chemistry.tests.resolved_test import _same_state

    state = demo.chamber(2.0, 0.76932757507e-9, precursor=20e-9)
    gas = demo.reaction(state, demo.frequency(state.particles))
    if initialized:
        gas.initialize_budget(state)
        budget = deepcopy(gas.report(state))
    else:
        assert not state.fields.specs
    inputs = deepcopy(state)
    before = demo.observe(state)
    registry: ProcessRegistry[GasChemistryAdapter] = ProcessRegistry()
    registry.register(GasChemistry, GasChemistryAdapter())
    with pytest.raises(
        NotImplementedError, match="gas budgets require native CPU"
    ):
        (gas | demo.exchange(state)).prepare(
            state, time_step=5.0, device=device, process_registry=registry
        )
    assert demo.observe(state) == before
    _same_state(state, inputs)
    # The report omits corrections carried into the next CPU step.
    fields, saved = state.fields, inputs.fields
    assert fields.specs == saved.specs
    for actual, expected in (
        (dict(fields.items()), dict(saved.items())),
        (dict(fields.transaction_arrays()), dict(saved.transaction_arrays())),
    ):
        assert actual.keys() == expected.keys()
        for name, values in expected.items():
            np.testing.assert_array_equal(
                actual[name], values, strict=True, err_msg=name
            )
    if initialized:
        assert gas.report(state) == budget
    else:
        assert not state.fields.specs


def test_competing_cas3_owners(demo):
    """Reject a second CAS3 writer in either physical process order."""
    state = demo.chamber(0.25, 2e-9, precursor=1e-8)
    gas = GasChemistry(demo.reaction(state, 0.002).bound, prescribed=["CAS3"])
    gas.initialize_budget(state)
    transfer = demo.exchange(state)
    before = demo.observe(state)
    for process in (transfer | gas, gas | transfer):
        with pytest.raises(ValueError, match="prescribed"):
            CPUSimulation(state, process, time_step=1)
        assert demo.observe(state) == before


def test_stale_lamp_control(demo):
    """An old frequency must fail the interactive optical check after growth."""
    state = demo.chamber(2.0, 2e-9, precursor=2e-8)
    frozen = demo.frequency(state.particles)
    end, _ = demo.interval(state, 0, 30, 5, frozen)
    assert demo.observe(end)["radius_nm"] > demo.observe(state)["radius_nm"]
    assert demo.frequency(end.particles) != pytest.approx(
        frozen, rel=1e-9, abs=0
    )
