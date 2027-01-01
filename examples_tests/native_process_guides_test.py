"""Run the published native process snippets and check physical outcomes."""

import re
from pathlib import Path
from typing import Any

import numpy as np
import particula as par
import pytest

FEATURES = Path(__file__).resolve().parents[1] / "docs/guide/processes"


def snippets(name):
    """Read exact Python fences in publication order."""
    page = FEATURES / f"{name.replace('_', '-')}.md"
    pages = [page]
    if name in {"condensation", "coagulation"}:
        pages.append(FEATURES.parent / "gpu/direct" / f"{name}.md")
    return page, [
        block
        for source in pages
        for block in re.findall(
            r"```python\n(.*?)\n```", source.read_text(), re.DOTALL
        )
    ]


@pytest.mark.parametrize("name", ["wall_loss", "coagulation"])
def test_cpu_process_guide_snippets(name):
    """CPU construction, builders, factories and composed workflows execute."""
    page, blocks = snippets(name)
    namespace = {}
    for block in blocks:
        if "particula.gpu" in block or "WarpBrownian" in block:
            continue  # Optional imports are tested separately.
        exec(compile(block, str(page), "exec"), namespace)  # noqa: S102
    aerosol = namespace["aerosol"]
    assert isinstance(aerosol, par.Aerosol)
    assert aerosol.particles.distribution_type == "discrete"
    assert np.all(np.isfinite(aerosol.particles.masses))
    assert np.all(aerosol.particles.population >= 0)
    assert 0 < aerosol.particles.number_density.item() < 1e8
    assert 0 <= aerosol.gas.concentration.item() < 1e-6
    assert aerosol.gas is namespace["gas"]
    assert aerosol.environment is namespace["environment"]


@pytest.mark.parametrize("name", ["wall_loss", "coagulation", "condensation"])
def test_optional_process_guide_imports(name):
    """Optional GPU declarations remain valid with Warp installed."""
    pytest.importorskip("warp")
    page, blocks = snippets(name)
    namespace = {}
    for block in blocks:
        if "particula.gpu" in block or "WarpBrownian" in block:
            exec(compile(block, str(page), "exec"), namespace)  # noqa: S102


def test_wall_loss_quick_start_discrete_decay():
    """Forty explicit Euler steps match their analytical finite-step decay."""
    page, blocks = snippets("wall_loss")
    block = next(b for b in blocks if "# 3. Compute instantaneous wall" in b)
    namespace = {}
    exec(compile(block, str(page), "exec"), namespace)  # noqa: S102
    initial = par.particles.create_lognormal_binned_particle_data(
        distribution_type="discrete"
    )
    coefficient = namespace["wall_loss"].loss_coefficient(
        initial, temperature=298.15, pressure=101325.0
    )
    expected = initial.population * (1.0 - 0.25 * coefficient) ** 40
    final = namespace["particle"]
    np.testing.assert_allclose(final.population, expected, rtol=1e-12)
    np.testing.assert_array_equal(final.masses, initial.masses)
    np.testing.assert_array_equal(final.charge, initial.charge)
    assert final.number_density.item() < initial.number_density.item()


def test_custom_wall_loss_strategy(monkeypatch):
    """The FAQ runs alone and native neutral loss uses the array method."""
    page, blocks = snippets("wall_loss")
    (block,) = [b for b in blocks if "class ConstantWallLoss(" in b]
    namespace = {}
    exec(compile(block, str(page), "exec"), namespace)  # noqa: S102
    strategy = namespace["strategy"]
    particle = namespace["particle"]
    np.testing.assert_array_equal(particle.population, [[90.0, 180.0]])

    def unexpected_call(*args, **kwargs):
        pytest.fail("Native neutral loss called the ParticleData method")

    monkeypatch.setattr(strategy, "loss_coefficient", unexpected_call)
    rate = strategy.rate(particle, 298.15, 101325.0)
    np.testing.assert_allclose(rate, [-1.8, -3.6], rtol=1e-12)
    strategy.step(particle, 298.15, 101325.0, time_step=10.0)
    np.testing.assert_allclose(particle.population, [[81.0, 162.0]], rtol=1e-12)


def test_brownian_quick_start_number_loss():
    """The published single-material PMF evolves number without changing bins."""
    page, blocks = snippets("coagulation")
    block = next(b for b in blocks if "# 3. Compute instantaneous kernel" in b)
    namespace = {}
    exec(compile(block, str(page), "exec"), namespace)  # noqa: S102
    initial = par.particles.create_lognormal_binned_particle_data(
        distribution_type="discrete"
    )
    final = namespace["particle"]
    assert 0 < final.number_density.item() < initial.number_density.item()
    assert np.all(final.population >= 0)
    np.testing.assert_array_equal(final.masses, initial.masses)
    # This finite-grid PMF method is not an exact mass-conserving merge.
    assert np.all(np.isfinite(final.species_mass_inventory))
    assert np.all(final.species_mass_inventory > 0)


def test_condensation_guide_all_snippets():
    """Run all CPU recipes, including native factories and composed calls."""
    page, blocks = snippets("condensation")
    namespace = {}
    for block in blocks:
        if "particula.gpu" not in block:
            exec(compile(block, str(page), "exec"), namespace)  # noqa: S102
    pressure = namespace["pressure_pa"]
    assert pressure == pytest.approx(191.41, abs=0.005)
    for name in ("law", "factory_law"):
        assert namespace[name].pure_vapor_pressure(258.15) == pressure
    aerosol = namespace["aerosol"]
    assert aerosol.particles.distribution_type == "particle_resolved"
    assert aerosol.gas.concentration[0, 1] == 1e-6
    assert 0 <= aerosol.gas.concentration[0, 0] < 1e-6


@pytest.mark.parametrize("index", [2, 3, 4, 5, 8, 9, 11, 12, 15, 17, 18])
def test_condensation_recipe_inventories(index):
    """Each closed recipe conserves mapped extensive particle-plus-gas mass."""
    page, blocks = snippets("condensation")
    # Recipe indices are relative to the shared setup, after standalone examples.
    setup = next(
        i for i, block in enumerate(blocks) if "def make_example(" in block
    )
    namespace = {}
    exec(compile(blocks[setup], str(page), "exec"), namespace)  # noqa: S102
    prefix, body = blocks[setup + index].split(
        "particle, gas = aerosol.particles, aerosol.gas\n", 1
    )
    exec(compile(prefix, str(page), "exec"), namespace)  # noqa: S102
    aerosol = namespace["aerosol"]
    if index == 11:
        # The discrete quick start deliberately selects the original defaults.
        aerosol.particles = par.particles.create_lognormal_binned_particle_data(
            distribution_type="discrete"
        )
    particle, gas = aerosol.particles, aerosol.gas
    namespace.update(particle=particle, gas=gas)
    initial_particle = np.sum(
        particle.masses * particle.population[..., None], axis=1
    )
    initial_gas = gas.concentration.copy() * particle.volume[:, None]
    exec(compile(body, str(page), "exec"), namespace)  # noqa: S102
    final = namespace["particle"]
    final_particle = np.sum(final.masses * final.population[..., None], axis=1)
    np.testing.assert_allclose(
        final_particle + gas.concentration * final.volume[:, None],
        initial_particle + initial_gas,
        rtol=1e-12,
        atol=1e-30,
    )
    assert np.all(final.masses >= 0)
    assert np.all(gas.concentration >= 0)
    if index in [8, 18]:
        np.testing.assert_array_equal(
            gas.concentration[:, 1] * final.volume,
            initial_gas[:, 1],
        )
    if index == 3:
        np.testing.assert_allclose(
            namespace["energy_released"],
            np.sum(final_particle - initial_particle) * 2.4e6,
            rtol=1e-10,
            atol=1e-20,
        )
    if index == 4:
        assert np.all(final.radii[0] < namespace["diameter"] / 2)
        assert (
            gas.concentration.item() * final.volume.item() > initial_gas.item()
        )


def test_dilution_guide_decay_and_held_state():
    """Exact published decay scales counts and every gas lane at fixed volume."""
    page, blocks = snippets("dilution")
    namespace = {}
    for block in blocks:
        exec(compile(block, str(page), "exec"), namespace)  # noqa: S102
    aerosol = namespace["result"]
    assert aerosol is namespace["aerosol"]
    assert aerosol.particles is namespace["particles"]
    assert aerosol.gas is namespace["gas"]
    assert aerosol.environment is namespace["environment"]
    np.testing.assert_allclose(
        aerosol.particles.population, [[4 / np.e, 8 / np.e]], rtol=1e-12
    )
    sample_volume_m3 = 2e-3  # The guide represents 2 L within a 30 L chamber.
    assert namespace["residence_time"] == pytest.approx(600.0)
    assert namespace["coefficient"] == pytest.approx(1 / 600)
    np.testing.assert_allclose(
        aerosol.particles.number_density,
        [12 / (np.e * sample_volume_m3)],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        aerosol.gas.concentration, [[3e-6 / np.e, 5e-6 / np.e]], rtol=1e-12
    )
    np.testing.assert_array_equal(aerosol.particles.volume, [sample_volume_m3])
    np.testing.assert_array_equal(
        aerosol.particles.masses, [[[1e-18], [2e-18]]]
    )
    np.testing.assert_array_equal(aerosol.environment.temperature, [298.15])
    np.testing.assert_array_equal(
        aerosol.environment.saturation_ratio, [[1.0, 0.0]]
    )


def test_nucleation_guide_mapped_inventory():
    """Published fixed-slot source conserves precursor mass and leaves inert gas."""
    page, blocks = snippets("nucleation")
    namespace = {}
    for block in blocks:
        if "particula.gpu" not in block:
            exec(compile(block, str(page), "exec"), namespace)  # noqa: S102
    aerosol = namespace["result"]
    assert aerosol is namespace["aerosol"]
    assert aerosol.particles is namespace["particles"]
    assert aerosol.gas is namespace["gas"]
    assert aerosol.environment is namespace["environment"]
    particles = aerosol.particles
    assert particles.masses.shape == (1, 3, 1)
    assert np.any(particles.population > 0)
    np.testing.assert_array_equal(particles.volume, [0.25])
    assert 0 <= aerosol.gas.concentration[0, 0] < 1e-12
    assert aerosol.gas.concentration[0, 1] == 2e-6
    total = np.sum(particles.masses * particles.population[..., None])
    total += aerosol.gas.concentration[0, 0] * 0.25
    np.testing.assert_allclose(total, 2.5e-13, rtol=1e-12, atol=1e-30)


def test_native_scientific_direct_calls(monkeypatch):
    """Direct native composition preserves inert gas and accounts for sinks."""
    page = FEATURES / "index.md"
    blocks = re.findall(r"```python\n(.*?)\n```", page.read_text(), re.DOTALL)
    namespace = {}
    monkeypatch.setattr(
        par.runnable.RunnableABC,
        "prepare",
        lambda *args, **kwargs: pytest.fail(
            "CPU process guide must not start prepared-device execution"
        ),
    )
    for block in blocks:
        exec(compile(block, str(page), "exec"), namespace)  # noqa: S102
    aerosol = namespace["aerosol"]
    particles = aerosol.particles
    np.testing.assert_array_equal(
        aerosol.gas.concentration[:, 0], namespace["initial_gas"][:, 0]
    )
    initial = namespace["initial_particle_mass"] + (
        namespace["initial_gas"][:, [2, 1]] * 0.25
    )
    final = (
        np.sum(particles.masses * particles.population[..., None], axis=1)
        + aerosol.gas.concentration[:, [2, 1]] * 0.25
    )
    assert np.all(final <= initial * (1 + 1e-12))
    assert np.all(final >= 0)
    assert 0 <= particles.number_density.item() <= 16.0
    lost = particles.population == 0
    assert np.all(particles.masses[lost] == 0)
    assert np.all(particles.charge[lost] == 0)


def test_backend_selection_guide_does_not_execute():
    """Published registration selects by identity without invoking the adapter."""
    page = FEATURES.parent / "gpu/backend-selection.md"
    blocks = re.findall(r"```python\n(.*?)\n```", page.read_text(), re.DOTALL)
    namespace = {}
    for block in blocks:
        exec(compile(block, str(page), "exec"), namespace)  # noqa: S102
    adapter = namespace["adapter"]
    assert adapter.calls == 0
    assert namespace["context"].resolve(namespace["request"]) is adapter
    assert adapter.calls == 0


def _foundations_namespace():
    """Execute portable foundation snippets without changing their devices."""
    wp = pytest.importorskip("warp")
    pages = [
        FEATURES.parent / name
        for name in [
            "gpu/slots.md",
            "data-model/index.md",
            "gpu/execution.md",
            "gpu/direct/coagulation-configuration.md",
        ]
    ]
    blocks = [
        (source, block)
        for source in pages
        for block in re.findall(
            r"```python\n(.*?)\n```", source.read_text(), re.DOTALL
        )
    ]
    namespace = {}
    for page, block in blocks:
        exec(compile(block, str(page), "exec"), namespace)  # noqa: S102
        if "activate_slots_gpu(" in block:
            wp.synchronize()
            np.testing.assert_array_equal(
                namespace["activated_counts"].numpy(), [1]
            )
            particles = namespace["particles"]
            np.testing.assert_allclose(
                particles.masses.numpy(),
                [[[1e-18, 2e-18], [2e-18, 3e-18]]],
                rtol=1e-12,
            )
            np.testing.assert_array_equal(
                particles.population.numpy(), [[1.0, 1.0]]
            )
            # Explicit upload/activation does not mutate the CPU source.
            np.testing.assert_array_equal(
                namespace["particle_data"].population, [[1.0, 0.0]]
            )
    return namespace


def test_foundations_warp_cpu_snippet_sequence():
    """Portable activation and native construction remain covered without CUDA."""
    namespace = _foundations_namespace()
    particle = namespace["particle_data"]
    assert particle.distribution_type == "particle_resolved"
    np.testing.assert_allclose(particle.number_density, [1e6])
    np.testing.assert_allclose(
        particle.species_mass_inventory, [[1e-18, 2e-18]], rtol=1e-12
    )


@pytest.mark.cuda
def test_foundations_complete_snippet_sequence():
    """The published CUDA transfers round-trip on actual CUDA hardware."""
    wp = pytest.importorskip("warp")
    if not wp.is_cuda_available():
        pytest.skip("Published transfer snippets require CUDA")
    namespace = _foundations_namespace()
    # The thermodynamics example continues from the uploaded two-species gas.
    for name in (
        "gpu/transfers.md",
        "gpu/direct/condensation-configuration.md",
    ):
        page = FEATURES.parent / name
        for block in re.findall(
            r"```python\n(.*?)\n```", page.read_text(), re.DOTALL
        ):
            exec(compile(block, str(page), "exec"), namespace)  # noqa: S102
    assert namespace["gpu_particle"].masses.device.is_cuda
    restored = namespace["restored_particle"]
    assert restored.distribution_type == "particle_resolved"
    np.testing.assert_allclose(restored.number_density, [1e6])
    np.testing.assert_allclose(
        restored.species_mass_inventory, [[1e-18, 2e-18]], rtol=1e-12
    )
    assert namespace["restored_gas"].name == ["tracer", "water"]
    np.testing.assert_array_equal(
        namespace["restored_gas"].concentration, [[2e-8, 3e-6]]
    )
    assert namespace["gpu_gas"].partitioning.shape == (1, 2)
    np.testing.assert_array_equal(
        namespace["restored_environment"].saturation_ratio, [[0.5, 0.2]]
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param("warp:cpu", marks=pytest.mark.warp),
        pytest.param("cuda:0", marks=[pytest.mark.warp, pytest.mark.cuda]),
    ],
)
@pytest.mark.parametrize("ceiling", ["0.002", "0.0033333333"])
def test_forced_interval_guide(device, ceiling):
    """Apply each published chamber call, also with a near-divisor step."""
    if device != "cpu":
        wp = pytest.importorskip("warp")
        if device == "cuda:0" and not wp.is_cuda_available():
            pytest.skip("Requires a CUDA device")
    page, blocks = snippets("parcels")
    cpu, warp, cuda = [b for b in blocks if "advance_forced_interval(" in b]
    code = cpu
    if device != "cpu":
        setup = cpu[: cpu.index("trial = ")]
        apply = cpu[cpu.index("next_q = ") :]
        call = warp if device == "warp:cpu" else cuda
        code = f"{setup}{call}\n{apply}"
    assert "max_step_s=0.002" in code
    code = code.replace("max_step_s=0.002", f"max_step_s={ceiling}")
    namespace: dict[str, Any] = {}
    exec(compile(code, str(page), "exec"), namespace)  # noqa: S102
    trial = namespace["trial"]
    assert trial.device == device
    assert {0.01, 0.02} <= {s.end_s for s in trial.steps}
    np.testing.assert_array_equal(trial.samples[-1].q, namespace["next_q"])
    np.testing.assert_array_equal(
        trial.samples[-1].temperature, namespace["next_temp"]
    )


def test_host_interval_guide():
    """Use the chamber setup and apply the split transfers once."""
    page, blocks = snippets("parcels")
    setup = next(b for b in blocks if "def chamber_state(" in b)
    host = next(b for b in blocks if "advance_host_interval(" in b)
    code = setup[: setup.index("temp = np.array")] + host
    namespace: dict[str, Any] = {}
    exec(compile(code, str(page), "exec"), namespace)  # noqa: S102
    growth = namespace["growth"]
    assert growth.particles.distribution_type == "particle_resolved"
    gain = growth.particles.masses[0, 0, 1] - 4e-15
    assert gain > 0
    np.testing.assert_allclose(
        growth.vapor_kg, [-(5e7 + 0.25) * gain], rtol=2e-15, atol=0
    )


def test_ccn_retrieval_equilibrium_examples(capsys):
    """The guide prints a dry cutoff and converts the peak ratio to percent."""
    page, blocks = snippets("ccn_retrieval")
    for block in blocks:
        exec(compile(block, str(page), "exec"), {})  # noqa: S102
    assert capsys.readouterr().out.splitlines() == [
        "104.53745 nm",
        "0.14994% at 934.46 nm",
    ]
