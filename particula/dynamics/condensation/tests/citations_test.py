"""Distinguish evaluated rates, thermal feedback and accepted updates."""

from copy import deepcopy

import numpy as np
import pytest
from particula import citations, dynamics, gas, particles
from particula.dynamics.condensation import mass_transfer
from particula.dynamics.condensation.tests.condensation_cpu_modes_test import (
    _multivapor_fixture,
)
from particula.dynamics.condensation.tests.statistical_condensation_test import (
    _make_case,
)
from particula.dynamics.condensation.tests.ventilation_test import (
    HEAT,
    VAPOR,
    L,
    P,
    T,
    _case,
    _expected,
)
from particula.execution.cpu_simulation import CPUSimulation


def _observed(run):
    (snapshot,) = run.cite().snapshots()
    return set(snapshot.data()["observed"])


@pytest.mark.parametrize("mode", ["reference", "optimized", "mixed_precision"])
def test_rates_and_updates(mode):
    """Thermal feedback slows uptake without changing the integration rule."""
    gains = []
    for latent in (False, True):
        state, strategy = _multivapor_fixture(latent=latent, boxes=4, slots=8)
        process = dynamics.MassCondensation(strategy, algorithm_mode=mode)
        before = state.particles.masses.copy()
        control = deepcopy(state)
        process.execute(control, 1e-5)
        with citations.collect() as query:
            rates = process.rate(state)
        with citations.collect() as update:
            process.execute(state, 1e-5)
        np.testing.assert_array_equal(
            control.particles.masses, state.particles.masses
        )
        np.testing.assert_array_equal(
            control.gas.concentration, state.gas.concentration
        )
        gains.append(state.particles.masses - before)
        assert np.all(rates > 0)
        used = _observed(query)
        assert {
            "condensation.flux",
            "condensation.transition",
            "condensation.kelvin",
            "activity.ideal.molar",
        } <= used
        assert "condensation.euler" not in used
        assert _observed(update) == used | {
            "condensation.euler",
            "condensation.inventory",
        }
        for scope in (
            "condensation.latent_heat",
            "gas.thermal_conductivity",
            "gas.latent_heat.constant",
        ):
            assert (scope in used) == latent
        assert not any("ventilation" in scope for scope in used)
    assert np.all((gains[1] > 0) & (gains[1] < gains[0]))


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize(
    "kind",
    [
        dynamics.CondensationIsothermal,
        dynamics.CondensationLatentHeat,
        dynamics.CondensationIsothermalStaggered,
    ],
)
def test_statistical_and_zero_duration(kind, mode):
    """Node work belongs to a successful rate or step, never to setup."""
    process, statistical, ordinary = _make_case(kind, compressed=True)
    process.algorithm_mode = mode
    strategy = process.condensation_strategy
    with citations.collect() as setup:
        strategy.step(ordinary.particles, ordinary.gas, 298.0, P, 0)
        process.execute(ordinary, 0)
        process.execute(statistical, 0)
    assert not setup.cite().snapshots()
    with citations.collect() as query:
        process.rate(statistical)
    with citations.collect() as update:
        process.execute(statistical, 1e-6)
    assert "condensation.statistical" in _observed(query)
    assert "condensation.staggered" not in _observed(query)
    schedule = (
        "condensation.staggered"
        if kind is dynamics.CondensationIsothermalStaggered
        else "condensation.euler"
    )
    assert _observed(update) == _observed(query) | {
        schedule,
        "condensation.inventory",
    }


@pytest.mark.parametrize(
    "vapor,heat", [(1, 1), (VAPOR, 1), (1, HEAT), (VAPOR, HEAT)]
)
def test_ventilation(vapor, heat):
    """Compare signed evaporation to the independent two-resistance balance."""
    state, law = _case(
        vapor_ventilation_factor=vapor,
        heat_ventilation_factor=heat,
        heat_transition_factor=0.65,
    )
    with citations.collect() as run:
        actual = law.mass_transfer_rate(state.particles, state.gas, T, P)
    np.testing.assert_allclose(
        actual[:, 0], _expected(0.7, vapor, heat, 0.65), rtol=2e-14, atol=0
    )
    used = _observed(run)
    assert {
        "condensation.heat_transition",
        "gas.vapor_pressure.buck.liquid",
    } <= used
    assert ("condensation.ventilation.vapor" in used) == np.any(
        np.asarray(vapor) > 1
    )
    assert ("condensation.ventilation.heat" in used) == np.any(
        np.asarray(heat) > 1
    )
    assert "condensation.euler" not in used


def test_fallback_and_viscosity_override():
    """No heat, no air viscosity parameterization and no inactive airflow."""
    state, law = _case(latent=0, vapor_ventilation_factor=np.array([1, 3]))
    state.particles.population[0, 1] = 0
    state.particles.masses[0, 1] = 0
    with citations.collect() as run:
        law.mass_transfer_rate(state.particles, state.gas, T, P, 1.8e-5)
    assert _observed(run) == {
        "condensation.flux",
        "condensation.transport",
        "condensation.transition",
        "gas.mean_free_path",
        "particle.transport.knudsen",
        "activity.ideal.mass",
        "condensation.kelvin",
        "gas.vapor_pressure.buck.liquid",
    }


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_fixed_tension_with_phase_map(mode):
    """A phase label alone does not make fixed tension composition dependent."""
    state, law = _case()
    law.surface_strategy.phase_index = np.array([0])
    process = dynamics.MassCondensation(law, algorithm_mode=mode)
    with citations.collect() as run:
        process.rate(state)
    assert "condensation.kelvin" in _observed(run)
    assert "condensation.tension.volume" not in _observed(run)


def test_heat_ventilation_needs_resistance_on_the_enhanced_slot():
    """A supplied factor cannot enhance a vanishing thermal term."""
    state, law = _case(heat_ventilation_factor=HEAT)
    law.vapor_pressure_strategy = gas.ConstantVaporPressureStrategy(0.0)
    with citations.collect() as run:
        assert np.all(
            law.mass_transfer_rate(state.particles, state.gas, T, P) > 0
        )
    assert "condensation.flux" in _observed(run)
    assert "condensation.ventilation.heat" not in _observed(run)

    for flow, expected in (([3.0, 1.0], False), ([1.0, 3.0], True)):
        with citations.collect() as direct:
            rate = mass_transfer.get_mass_transfer_rate_latent_heat(
                -2.0,
                1e-10,
                T,
                0.018,
                L,
                0.025,
                np.array([0.0, 1200.0]),
                2.5e-5,
                heat_ventilation_factor=np.array(flow),
            )
        assert np.all(rate < 0)
        assert (
            "condensation.ventilation.heat" in _observed(direct)
        ) == expected


def test_native_heat_flow_follows_surface_composition():
    """Only the second particle contains the volatile material."""
    state, law = _multivapor_fixture(
        boxes=1,
        slots=2,
        n_mat=2,
        n_vol=1,
        latent=True,
        activity_kind="ideal_mass",
    )
    state.particles.masses[0, 0, 0] = 0
    args = state.particles, state.gas, T, P
    still = law.mass_transfer_rate(*args)
    for flow, expected in (([3.0, 1.0], False), ([1.0, 3.0], True)):
        law.heat_ventilation_factor = np.array(flow)
        with citations.collect() as run:
            rate = law.mass_transfer_rate(*args)
        assert rate[0, 0] > 0
        np.testing.assert_allclose(rate[0], still[0], rtol=2e-14, atol=0)
        if expected:
            assert rate[1, 0] > still[1, 0]
        else:
            np.testing.assert_allclose(rate[1], still[1], rtol=2e-14, atol=0)
        assert ("condensation.ventilation.heat" in _observed(run)) == expected


def test_empty_mapping():
    """A valid empty map cannot select any growth model."""
    process, _, state = _make_case()
    law = process.condensation_strategy
    law.skip_partitioning_indices = [1, 2]
    with citations.collect() as empty:
        process.execute(state, 1e-5)
        assert not np.any(process.rate(state))
    assert not empty.cite().snapshots()


def test_failed_statistical_publication(monkeypatch):
    """A failure after the node updates discards their provisional uses."""
    from particula.dynamics.condensation.statistical_condensation import (
        StatisticalCondensationLayout,
    )

    process, state, _ = _make_case()

    def reject(*args):
        raise ValueError("reconstruction")

    monkeypatch.setattr(StatisticalCondensationLayout, "restore", reject)
    with citations.collect() as run:
        with pytest.raises(ValueError, match="reconstruction"):
            process.execute(state, 1e-5)
    assert not run.cite().snapshots()


def test_supplied_transport():
    """Standalone flux has no implicit path, pressure, surface or solver."""
    with citations.collect() as plain:
        rate = mass_transfer.get_mass_transfer_rate(-2.0, 1e-10, T, 0.018)
    with citations.collect() as warm:
        limited = mass_transfer.get_mass_transfer_rate_latent_heat(
            -2.0, 1e-10, T, 0.018, L, 0.025, 1200.0, 2.5e-5
        )
    assert rate < limited < 0
    assert _observed(plain) == {"condensation.flux"}
    assert _observed(warm) == {"condensation.flux", "condensation.latent_heat"}


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_mapped_laws_only(mode):
    """Skip pressure and activity for the unused lane, even in a full plan."""
    state, law = _multivapor_fixture(
        boxes=4, slots=4, n_mat=2, n_vol=2, activity_kind="kappa", phased=True
    )
    law.vapor_pressure_strategy = [
        gas.WaterBuckStrategy(phase="ice"),
        gas.ConstantVaporPressureStrategy(1.0),
    ]
    law.skip_partitioning_indices = [0]
    process = dynamics.MassCondensation(law, algorithm_mode=mode)
    with citations.collect() as solute:
        process.rate(state)
    uses = _observed(solute)
    assert {
        "activity.kappa.solute",
        "condensation.tension.volume",
        "gas.vapor_pressure.constant",
    } <= uses
    assert "gas.vapor_pressure.buck.ice" not in uses
    assert "activity.kappa" not in uses
    law.skip_partitioning_indices = [1]
    with citations.collect() as water:
        process.rate(state)
    assert {"activity.kappa", "gas.vapor_pressure.buck.ice"} <= _observed(water)
    assert "activity.kappa.solute" not in _observed(water)
    assert "gas.vapor_pressure.constant" not in _observed(water)


def test_unqualified_provider_leaves_owner_gap():
    """The organic-only provider does not establish a full BAT mixture."""
    state, law = _multivapor_fixture(boxes=1, slots=1, n_mat=2, n_vol=2)
    law.activity_strategy = particles.ActivityNonIdealBinary(
        molar_mass=0.14, oxygen2carbon=0.6, density=1500.0
    )
    process = dynamics.MassCondensation(law)
    with citations.collect() as direct:
        assert np.any(process.rate(state))
    assert not direct.cite().snapshots()
    tracked = CPUSimulation(
        state, process, time_step=0.01, capture_citations=True
    )
    tracked.step(0.01)
    (snapshot,) = tracked.cite(mode="observed").snapshots()
    assert snapshot.data()["observed"] == ["particula"]
    assert (
        "Unqualified condensation strategy or provider"
        in snapshot.data()["gaps"]
    )


def test_owner_acceptance_and_visibility():
    """Private native evidence survives only on the opted-in owner."""
    state, law = _case(heat_ventilation_factor=HEAT)
    process = dynamics.MassCondensation(law)
    tracked = CPUSimulation(
        state, process, time_step=0.01, capture_citations=True
    )
    tracked.step(0)
    assert not tracked.cite(mode="observed").snapshots()
    with citations.collect() as outer:
        tracked.step(0.01)
    assert _observed(outer) == {"particula"}
    (snapshot,) = tracked.cite(mode="observed").snapshots()
    assert "condensation.ventilation.heat" in snapshot.data()["observed"]
    assert "condensation.ventilation.vapor" not in snapshot.data()["observed"]


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_replaced_flux_is_not_native(mode, monkeypatch):
    """A substituted calculation cannot claim the built-in transport."""
    from particula.dynamics.condensation import (
        _optimized_cpu,
        condensation_strategies,
    )

    state, strategy = _case(latent=0)
    process = dynamics.MassCondensation(strategy, algorithm_mode=mode)
    zero = np.zeros((2, 1))
    if mode == "reference":
        monkeypatch.setattr(
            condensation_strategies,
            "get_mass_transfer_rate",
            lambda *args: zero[:, 0],
        )
    else:
        monkeypatch.setattr(
            _optimized_cpu,
            "evaluate_fast_box_rates",
            lambda *args, **kwargs: zero,
        )
    with citations.collect() as run:
        np.testing.assert_array_equal(process.rate(state), 0)
    assert not run.cite().snapshots()


def test_replaced_activity_does_not_leak_nested_uses(monkeypatch):
    """A callback can probe another strategy without using it."""
    state, law = _case()
    _, probe = _case(heat_ventilation_factor=HEAT)

    def custom(*args):
        probe.rate(state.particles, state.gas, T, P)
        return np.ones((2, 1))

    monkeypatch.setattr(law.activity_strategy, "neutral_activities", custom)
    with citations.collect() as run:
        law.rate(state.particles, state.gas, T, P)
    assert not run.cite().snapshots()


@pytest.mark.parametrize("mode", ["reference", "optimized"])
@pytest.mark.parametrize(
    "kind, expected",
    [
        ("ideal_mass", {"activity.ideal.mass"}),
        ("ideal_volume", {"activity.ideal.volume"}),
        ("ideal_molar", {"activity.ideal.molar"}),
        ("bat", {"activity.bat.excess", "activity.bat.coefficients"}),
        ("kappa", {"activity.kappa.dry", "activity.kappa.solute"}),
    ],
)
def test_activity_needs_material(mode, kind, expected):
    """An occupied, massless discrete slot has no composition."""
    state, law = _multivapor_fixture(
        boxes=1, slots=3, n_mat=2, n_vol=2, activity_kind=kind
    )
    state.particles.distribution_type = "discrete"
    state.particles.masses[:] = 0
    process = dynamics.MassCondensation(law, algorithm_mode=mode)
    with (
        citations.collect() as empty,
        pytest.raises(ValueError, match="occupied bin"),
    ):
        process.rate(state)
    assert not empty.cite().snapshots()
    state.particles.population[0, [0, 2]] = 0
    state.particles.masses[0, 1, 1] = 1e-18
    with citations.collect() as dry:
        process.rate(state)
    assert "condensation.flux" in _observed(dry)
    assert {k for k in _observed(dry) if k.startswith("activity.")} == expected


def test_replaced_step_cannot_claim_native_update(monkeypatch):
    """An external update may query a rate without using the native solver."""
    state, law = _case()
    process = dynamics.MassCondensation(law, algorithm_mode="reference")
    owner = CPUSimulation(
        state, process, time_step=0.01, capture_citations=True
    )

    def replace(self, aerosol, time_step, sub_steps=1):
        self.condensation_strategy.mass_transfer_rate(
            aerosol.particles, aerosol.gas, T, P
        )
        return aerosol

    monkeypatch.setattr(dynamics.MassCondensation, "_execute_box", replace)
    with citations.collect() as direct:
        process.execute(state, 0.01)
    assert not direct.cite().snapshots()
    owner.step(0.01)
    (snapshot,) = owner.cite(mode="observed").snapshots()
    assert snapshot.data()["observed"] == ["particula"]
    assert any("Unqualified condensation" in g for g in snapshot.data()["gaps"])


@pytest.mark.parametrize("mode", ["reference", "optimized"])
def test_replaced_inventory(monkeypatch, mode):
    """Even a forwarding replacement has no verified update provenance."""
    from particula.dynamics.condensation import (
        _optimized_cpu,
        condensation_strategies,
    )

    module, name = (
        (condensation_strategies, "finalize_native_transfer")
        if mode == "reference"
        else (_optimized_cpu, "_finalize_species_fast")
    )
    original = getattr(module, name)
    monkeypatch.setattr(module, name, lambda *a, **kw: original(*a, **kw))
    state, law = _case()
    process = dynamics.MassCondensation(law, algorithm_mode=mode)
    with citations.collect() as run:
        process.execute(state, 0.01)
    assert not run.cite().snapshots()


@pytest.mark.parametrize("heat, expected", [(0.5, False), (0.9, True)])
def test_supplied_transition_ratio(heat, expected):
    """A shared transition factor cancels from the thermal correction."""
    with citations.collect() as run:
        mass_transfer.get_mass_transfer_rate_latent_heat(
            -2.0,
            1e-10,
            T,
            0.018,
            L,
            0.025,
            1200.0,
            2.5e-5,
            vapor_transition_factor=0.5,
            heat_transition_factor=heat,
        )
    assert ("condensation.heat_transition" in _observed(run)) == expected


def test_supplied_factors_use_solver_precision():
    """Sub-float64 differences cannot select a separate conductance."""
    args = -2.0, 1e-10, T, 0.018, L, 0.025, 1200.0, 2.5e-5
    baseline = mass_transfer.get_mass_transfer_rate_latent_heat(*args)
    delta = np.longdouble("1e-18")
    with citations.collect() as run:
        rate = mass_transfer.get_mass_transfer_rate_latent_heat(
            *args,
            vapor_transition_factor=np.longdouble(0.5),
            heat_transition_factor=np.longdouble(0.5) + delta,
            vapor_ventilation_factor=np.longdouble(1) + delta,
            heat_ventilation_factor=np.longdouble(1) + delta,
        )
    np.testing.assert_array_equal(rate, baseline)
    assert _observed(run) == {"condensation.flux", "condensation.latent_heat"}


def test_statistical_coupling_remains_unqualified():
    """Statistical CPU coupling can reuse cached data outside the direct path."""
    process, state, _ = _make_case()
    owner = CPUSimulation(
        state, process, time_step=1e-6, capture_citations=True
    )
    owner.step(1e-6)
    (snapshot,) = owner.cite(mode="observed").snapshots()
    assert snapshot.data()["observed"] == ["particula"]
    assert (
        "StatisticalCoupling and cache reuse are unqualified"
        in snapshot.data()["gaps"]
    )
