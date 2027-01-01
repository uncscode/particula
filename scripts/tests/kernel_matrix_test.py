"""Fast drift and dispatch checks, including hosts without Warp."""

import inspect

import pytest
from particula import dynamics as dyn
from particula.dynamics.coagulation.charged_kernel_strategy import (
    ChargedKernelStrategyABC,
)
from particula.dynamics.coagulation.coagulation_strategy.charged_coagulation_strategy import (
    _CHARGED_MODELS,
)
from particula.execution.prepared_processes import _plan_coagulation_mechanisms
from scripts.coagulation_validation.kernel_matrix import (
    FITS,
    LAWS,
    PAGE,
    gpu,
    render,
    routes,
    strategy,
)


def _public(base):
    return {
        cls
        for _, cls in inspect.getmembers(dyn, inspect.isclass)
        if cls is not base and issubclass(cls, base)
    }


def test_registry_coverage():
    """Fail on unclassified public laws, builders, fits, modes or flags."""
    assert set(dyn.CoagulationFactory().get_builders()) == {
        "brownian",
        "charged",
        "sedimentation",
        "turbulent_shear",
        "turbulent_dns",
        "van_der_waals",
        "combine",
    }
    assert _public(dyn.CoagulationStrategyABC) == {
        type(strategy(row))
        for row in routes()
        if row.name not in ("custom", "radius table")
    }
    assert (
        _public(ChargedKernelStrategyABC)
        == set(FITS.values())
        == set(_CHARGED_MODELS)
    )
    assert (
        set(LAWS)
        == set(gpu.CANONICAL_COAGULATION_MECHANISMS)
        == set(gpu._COAGULATION_MECHANISM_FLAGS)
    )
    assert set(gpu.COAGULATION_ALGORITHM_MODES) == {"reference", "optimized"}
    assert {(r.mask, r.fit) for r in routes() if r.mask} == {
        (mask, fit)
        for mask in (*range(1, 16), 16, 20, 24, 28)
        for fit in (FITS if mask & 2 else ("hard_sphere",))
    }
    assert PAGE.read_text() == render()


@pytest.mark.parametrize("mode", gpu.COAGULATION_ALGORITHM_MODES)
def test_native_dispatch(mode):
    """Check exact native translation without allocating device state."""
    for row in routes():
        if row.name == "radius table":
            with pytest.raises(ValueError, match="standalone"):
                strategy(row)
            continue
        law = strategy(row)
        if row.mask is None:
            with pytest.raises(ValueError, match="stokes|translation"):
                _plan_coagulation_mechanisms(law, algorithm_mode=mode)
            continue
        values = _plan_coagulation_mechanisms(law, algorithm_mode=mode).values
        assert values.get("algorithm_mode", "optimized") == mode
        assert values.get("charged_model") == (
            row.fit if row.mask & 2 else None
        )
        if row.mask not in (1, 2):
            assert {LAWS[key] for key in values["mechanisms"]} == set(row.terms)
        if row.mask & 16:
            assert values["hamaker_constant"] == 7e-21
            assert values["relative_permittivity"] == 1.0


@pytest.mark.parametrize("other", ["brownian", "charged_hard_sphere"])
def test_dispersion_overlap_rejected(other):
    """Reject thermal overlap during planning before a state or RNG exists."""
    laws = {
        row.name: strategy(row) for row in routes() if row.mask in (1, 2, 16)
    }
    with pytest.raises(ValueError, match="already includes"):
        dyn.CombineCoagulationStrategy(
            [
                laws["van der Waals"],
                laws["Brownian" if other == "brownian" else "hard_sphere"],
            ]
        )
    with pytest.raises(ValueError, match="already includes"):
        gpu.resolve_coagulation_mechanism_config(
            gpu.CoagulationMechanismConfig(
                mechanisms=("van_der_waals", other),
                hamaker_constant=7e-21,
                relative_permittivity=1.0,
            )
        )


def test_size_first_rejects_before_drawing(monkeypatch):
    """No non-Brownian law may run the Brownian-only proposal."""
    import numpy as np
    from particula.dynamics.coagulation import (
        statistical_coagulation as sampler,
    )
    from particula.particles.tests.statistical_particle_data_test import (
        _build_test_aerosol,
        _fit_test_population,
        _make_singleton_fixture,
    )

    fit = _fit_test_population(
        _make_singleton_fixture(), capacity=2, buffer_capacity=1
    )
    state = _build_test_aerosol(fit.copy())
    monkeypatch.setattr(
        sampler,
        "get_statistical_ticket",
        lambda *_: pytest.fail("unexpected RNG draw"),
    )
    for row in routes():
        if row.name == "radius table":
            continue
        process = dyn.Coagulation(
            strategy(row),
            statistical_sampler="size_first",
            statistical_max_batch_size=4 if row.mask == 1 else 1,
        )
        with pytest.raises(ValueError, match="size_first|full_pairs"):
            process.execute(state, 1.0)
        np.testing.assert_array_equal(
            state.particles.population, fit.population
        )
        for actual, expected in zip(
            state.particles.boxes, fit.boxes, strict=True
        ):
            np.testing.assert_array_equal(actual.rng, expected.rng)
            assert actual.clock == expected.clock


def test_device_model_inventory():
    """Catch even a new device-only fit before it gains a Python strategy."""
    import ast

    # The resolver currently keeps this ordered ID registry local. If it
    # moves to a module constant, compare that constant directly instead.
    tree = ast.parse(
        inspect.getsource(gpu.resolve_coagulation_mechanism_config)
    )
    registries = [
        ast.literal_eval(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "models"
            for target in node.targets
        )
    ]
    assert registries == [tuple(FITS)]


@pytest.mark.parametrize(
    "module,control,inventory",
    [
        (
            "dynamics/coagulation/sedimentation_kernel.py",
            "settling_model",
            {"stokes", "drag"},
        ),
        (
            "dynamics/coagulation/statistical_coagulation.py",
            "process.statistical_sampler",
            {"full_pairs", "size_first"},
        ),
        (
            "gpu/statistical_coagulation.py",
            "sampler",
            {"full_pairs", "size_first"},
        ),
    ],
)
def test_inline_admission_inventories(module, control, inventory):
    """Detect additions to inline allowlists, even on hosts without Warp."""
    import ast
    from pathlib import Path

    # These validators currently have no importable registry. Require a
    # deliberate update if the control or the validation expression moves.
    source = Path(dyn.__file__).parents[1] / module
    checks = [
        set(ast.literal_eval(node.comparators[0]))
        for node in ast.walk(ast.parse(source.read_text()))
        if isinstance(node, ast.Compare)
        and isinstance(node.ops[0], ast.NotIn)
        and ast.unparse(node.left) == control
    ]
    assert checks == [inventory]
