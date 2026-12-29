"""Check native construction and unchanged functional activity guide snippets."""

import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def execute_page(relative_path, fence="python"):
    """Execute the guide snippets for the selected installation."""
    page = ROOT / relative_path
    namespace = {}
    snippets = re.findall(
        rf"```{re.escape(fence)}\n(.*?)\n```", page.read_text(), re.DOTALL
    )
    assert snippets
    for snippet in snippets:
        exec(compile(snippet, str(page), "exec"), namespace)  # noqa: S102
    return namespace


def test_object_oriented_native_builder_units():
    """The three-bin tutorial retains its physical sizes and concentration."""
    namespace = execute_page(
        "docs/contribute/architecture/object-oriented-patterns.md"
    )
    particles = namespace["particles"]
    radii = np.array([100e-9, 200e-9, 300e-9])
    masses = 4 * np.pi / 3 * radii**3 * 2500
    concentration = np.array([1e8, 1e9, 1e10])
    assert particles.distribution_type == "discrete"
    np.testing.assert_allclose(particles.radii, [radii], rtol=1e-12)
    np.testing.assert_allclose(particles.masses[0, :, 0], masses, rtol=1e-12)
    np.testing.assert_allclose(particles.population, [concentration])
    np.testing.assert_allclose(
        particles.species_mass_density, [[masses @ concentration]], rtol=1e-12
    )
    np.testing.assert_array_equal(particles.volume, [1.0])
    np.testing.assert_array_equal(particles.charge, [[0.0, 0.0, 0.0]])
    derived = particles.radii
    derived[:] = 0
    np.testing.assert_allclose(particles.radii, [radii], rtol=1e-12)


def test_linked_ideal_activity_molar_fractions():
    """The functional activity entrypoint remains independent of native state."""
    import runpy

    index = ROOT / "docs/studies/examples/thermodynamics/activity/index.md"
    assert "(ideal_activity_example.py)" in index.read_text()
    namespace = runpy.run_path(
        str(index.with_name("ideal_activity_example.py"))
    )
    amounts = np.array([0.5e-9 / 18.015e-3, 0.5e-9 / 200e-3])
    np.testing.assert_allclose(
        namespace["activity"], amounts / amounts.sum(), rtol=1e-12
    )


def test_design_pattern_function_and_strategy_examples():
    """The functional example keeps symmetric cubic-radius kernel scaling."""
    namespace = execute_page("docs/contribute/architecture/design-patterns.md")
    kernel = namespace["kernel"]
    assert kernel.shape == (2, 2)
    assert np.all(np.isfinite(kernel)) and np.all(kernel > 0)
    np.testing.assert_allclose(kernel, kernel.T, rtol=1e-12)
    np.testing.assert_allclose(kernel[1, 1] / kernel[0, 0], 8, rtol=1e-12)
    assert (
        namespace["coagulation_process"].coagulation_strategy
        is namespace["combined_strategy"]
    )


def test_activity_selection_uses_requested_composition_scale():
    """Equal masses give different mole fractions for unequal molar masses."""
    guide = execute_page("docs/guide/processes/activity.md")
    moles = np.array([1 / 0.018015, 1 / 0.200])
    np.testing.assert_allclose(guide["molar_activity"], moles / moles.sum())
    np.testing.assert_allclose(guide["mass_activity"], [0.5, 0.5])


def test_kappa_guide_water_activity(capsys):
    """Doubling the water mass at fixed salt loading increases water activity."""
    execute_page("docs/guide/processes/activity/kappa.md")
    assert capsys.readouterr().out.splitlines() == ["0.871", "0.931"]


def test_activity_feature_equilibrium_organic_balance():
    """The completed recipes separate reservoir water from organic inventory."""
    namespace = execute_page("docs/guide/processes/activity/bat.md")
    result = namespace["result"]
    organic = np.array([1.0, 5.0, 10.0])
    fractions = result.partition_coefficients
    assert np.all(np.isfinite(fractions))
    assert np.all((fractions >= 0) & (fractions <= 1))
    phases = [result.alpha_phase, result.beta_phase]
    liquid_organic = sum(
        phase.total_concentration - phase.water_concentration
        for phase in phases
    )
    np.testing.assert_allclose(
        liquid_organic, np.sum(organic * fractions), rtol=1e-12
    )
    np.testing.assert_allclose(
        liquid_organic + np.sum(organic * (1 - fractions)),
        organic.sum(),
        rtol=1e-12,
    )
    assert sum(phase.water_concentration for phase in phases) > 0


def test_activity_guide_aiomfac_phase_and_salt_examples():
    """Follow both optional recipes and check the physical inventories."""
    import pytest

    pytest.importorskip("particula_aiomfac")
    namespace = execute_page(
        "docs/guide/processes/activity/aiomfac.md",
        fence='python title="Requires particula-aiomfac"',
    )
    assert namespace["liquids"].beta is not None
    assert namespace["result"].relative_humidity == pytest.approx(0.77)
    inventory = namespace["state"].inventory
    assert sum(inventory.solids.values()) == pytest.approx(0)
    assert sum(inventory.liquid_ions.values()) == pytest.approx(1.0)


def test_activity_theory_coefficient_identity():
    """BAT activity equals its coefficient times the appropriate mole fraction."""
    namespace = execute_page("docs/theory/thermodynamics/activity-theory.md")
    np.testing.assert_allclose(
        namespace["activity_water"],
        namespace["gamma_water"] * 0.7,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        namespace["activity_organic"],
        namespace["gamma_organic"] * 0.3,
        rtol=1e-12,
    )


def test_equilibrium_theory_species_balance():
    """The functional solver preserves each organic species with water separate."""
    namespace = execute_page("docs/theory/thermodynamics/equilibria-theory.md")
    assert namespace["optimizer"].success
    np.testing.assert_allclose(
        namespace["result"].partition_coefficients, namespace["system"][2]
    )
    alpha, beta, system = (
        namespace["alpha"],
        namespace["beta"],
        namespace["system"],
    )
    organic = np.array([1.0, 2.0, 3.0])
    fraction = system[2]
    assert np.all((fraction >= 0) & (fraction <= 1))
    np.testing.assert_allclose(
        alpha[0] + beta[0] + organic * (1 - fraction), organic, rtol=1e-12
    )
    np.testing.assert_allclose(
        alpha[2] + beta[2] - alpha[3] - beta[3], system[0], rtol=1e-12
    )


def require_explicit_launch_device(monkeypatch, wp):
    """Reject implicit device selection even when only Warp CPU is available."""
    launch = wp.launch

    def checked_launch(*args, **kwargs):
        assert kwargs.get("device") is not None
        return launch(*args, **kwargs)

    monkeypatch.setattr(wp, "launch", checked_launch)


def test_warp_theory_quick_start(tmp_path, monkeypatch):
    """The exact file-backed Warp primer runs explicitly on its CPU backend."""
    import runpy

    import pytest

    wp = pytest.importorskip("warp")
    require_explicit_launch_device(monkeypatch, wp)
    page = ROOT / "docs/contribute/architecture/warp/index.md"
    blocks = re.findall(r"```python\n(.*?)\n```", page.read_text(), re.DOTALL)
    source = tmp_path / "warp_primer.py"
    source.write_text("\n\n".join(blocks))
    namespace = runpy.run_path(str(source))
    assert namespace["positions"].device.is_cpu
    assert namespace["result"].shape == (10000, 3)
    assert np.all(np.isfinite(namespace["result"]))
    np.testing.assert_allclose(
        namespace["result"],
        np.tile([1e-6, 0.0, -2e-6], (10000, 1)),
        rtol=1e-6,
        atol=0,
    )
    positions = wp.array(np.zeros((2, 3)), dtype=wp.vec3, device="cpu")
    velocities = wp.array(np.full((2, 3), 2.0), dtype=wp.vec3, device="cpu")
    wp.launch(
        namespace["update_particle_positions"],
        dim=2,
        inputs=[positions, velocities, 0.25],
        device="cpu",
    )
    wp.synchronize()
    np.testing.assert_allclose(positions.numpy(), np.full((2, 3), 0.5))


def test_warp_mass_and_diffusion_recipes(tmp_path, monkeypatch):
    """Run each file-backed kernel recipe with its own imports on Warp CPU."""
    import runpy

    import pytest

    wp = pytest.importorskip("warp")
    require_explicit_launch_device(monkeypatch, wp)
    page = ROOT / "docs/contribute/architecture/warp/kernels.md"
    text = page.read_text()
    mass = text.split("## Kernel Basics")[1].split("## Function Inlining")[0]
    diffusion = text.split("### Diffusion Coefficient Calculation")[1]
    for name, section in [("mass", mass), ("diffusion", diffusion)]:
        blocks = re.findall(r"```python\n(.*?)\n```", section, re.DOTALL)
        source = tmp_path / f"{name}.py"
        source.write_text("\n\n".join(blocks))
        namespace = runpy.run_path(str(source), run_name=name)
        if name == "mass":
            expected = 1000 * np.pi / 6 * np.array([1e-6, 2e-6]) ** 3
            np.testing.assert_allclose(
                namespace["masses"].numpy(), expected, rtol=1e-6, atol=0
            )
        else:
            namespace["test_diffusion_matches_numpy"]()


@pytest.mark.parametrize(
    ("lesson", "heading"),
    [
        ("kernels.md", "### Warp Functions"),
        ("teaching/fluids.md", "### Brownian Coagulation Kernel"),
    ],
)
def test_warp_davies_slip(tmp_path, lesson, heading):
    """Check both compiled lessons against the diameter form at Kn = 1.36."""
    import runpy

    wp = pytest.importorskip("warp")
    page = ROOT / "docs/contribute/architecture/warp" / lesson
    section = page.read_text().split(heading)[1]
    block = re.findall(r"```python\n(.*?)\n```", section, re.DOTALL)[0]
    source = tmp_path / f"{page.stem}.py"
    source.write_text(block)
    namespace = runpy.run_path(str(source), run_name=page.stem)

    diameter, mean_free_path = 100e-9, 68e-9
    diameters = wp.array([diameter], dtype=float, device="cpu")
    if lesson == "kernels.md":
        slip = wp.zeros_like(diameters)
        wp.launch(
            namespace["compute_slip_corrections"],
            dim=1,
            inputs=[diameters, mean_free_path],
            outputs=[slip],
            device="cpu",
        )
    else:
        slip = wp.map(
            namespace["cunningham_correction"],
            diameters,
            mean_free_path,
            device="cpu",
        )
    expected = 1 + 2 * mean_free_path / diameter * (
        1.257 + 0.4 * np.exp(-0.55 * diameter / mean_free_path)
    )
    actual = slip.numpy()[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=0)
    assert f"{actual:.5f}" == "2.95181"


def test_warp_brownian_motion_at_chamber_scale(tmp_path, monkeypatch):
    """Resolve nanometre steps at a nonzero position in the published loop."""
    import runpy

    from particula.particles import get_cunningham_slip_correction
    from particula.util.constants import BOLTZMANN_CONSTANT

    wp = pytest.importorskip("warp")
    require_explicit_launch_device(monkeypatch, wp)
    page = ROOT / "docs/contribute/architecture/warp/teaching/fluids.md"
    lesson = page.read_text().split("## Size Distribution Moment")[0]
    blocks = re.findall(r"```python\n(.*?)\n```", lesson, re.DOTALL)
    source = tmp_path / "brownian_loop.py"
    source.write_text("\n\n".join(blocks))
    simulate = runpy.run_path(str(source), run_name="brownian_loop")[
        "simulate_aerosol"
    ]

    # At 0.375 m a float32 coordinate would lose all three increments.
    start = np.full((1, 3), 0.375)
    draws = np.array([[1.0, -2.0, 0.5]])
    monkeypatch.setattr(
        np.random, "normal", lambda mean, std, n: np.full(n, mean)
    )
    monkeypatch.setattr(np.random, "uniform", lambda *args: start.copy())
    monkeypatch.setattr(np.random, "randn", lambda *args: draws.copy())
    for dt in (1e-9, 5e-10):
        result = simulate(n_particles=1, n_steps=1, dt=dt, device="cpu")
        # Growth precedes diffusion. Use the updated diameter in metres.
        diameter = float(result["diameters"][0])
        kn = 2 * 6.8e-8 / diameter
        slip = get_cunningham_slip_correction(kn)
        diffusion = (
            BOLTZMANN_CONSTANT
            * 298.15
            * slip
            / (3 * np.pi * 1.81e-5 * diameter)
        )
        expected = draws * np.sqrt(2 * diffusion * dt)
        np.testing.assert_allclose(
            result["positions"] - start, expected, rtol=1e-6, atol=0
        )


def test_warp_theory_native_environment_round_trip():
    """The actual native helper example preserves all thermodynamic lanes."""
    import pytest

    pytest.importorskip("warp")
    page = ROOT / "docs/contribute/architecture/warp/datastructures.md"
    blocks = re.findall(r"```python\n(.*?)\n```", page.read_text(), re.DOTALL)
    block = next(b for b in blocks if "from_warp_environment_data" in b)
    namespace = {}
    exec(compile(block, str(page), "exec"), namespace)  # noqa: S102
    result = namespace["restored"]
    np.testing.assert_array_equal(result.temperature, [298.15, 305.0])
    np.testing.assert_array_equal(result.pressure, [101325.0, 90000.0])
    np.testing.assert_array_equal(
        result.saturation_ratio, [[0.95, 1.05, 0.75], [0.8, 0.9, 1.1]]
    )


def test_warp_roadmap_toy_gradient(tmp_path, monkeypatch):
    """The teaching Tape example differentiates its quadratic on Warp CPU."""
    import runpy

    import pytest

    wp = pytest.importorskip("warp")
    require_explicit_launch_device(monkeypatch, wp)
    page = ROOT / "docs/contribute/architecture/warp/autodiff-limitations.md"
    blocks = re.findall(r"```python\n(.*?)\n```", page.read_text(), re.DOTALL)
    source = tmp_path / "warp_tape_example.py"
    source.write_text(blocks[0])
    namespace = runpy.run_path(str(source))
    assert namespace["x"].device.is_cpu
    np.testing.assert_allclose(namespace["gradient"], [5.0, 7.0, 9.0])
    np.testing.assert_array_equal(namespace["x"].grad.numpy(), [0, 0, 0])
