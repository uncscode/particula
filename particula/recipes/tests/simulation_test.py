"""Closed schema, reproducible identities and native execution settings."""

import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from particula.dynamics import Coagulation, CoagulationFactory
from particula.recipes import (
    operation_catalog,
    resolve_simulation,
    run_simulation,
    save_aerosol,
    simulation_schema,
)

RECIPE = Path(__file__).with_name("simulation.json").read_bytes()
INVALID = [
    ("schema_version", 2),
    ("kind", "analysis"),
    ("initial_state", "restart"),
    ("execution_mode", "warp_prepared"),
    ("device", "cuda:0"),
    ("plugin", "install"),
    ("processes", []),
    ("processes", [{}, {}]),
    ("processes.0.operation", "particula.dynamics.Coagulation"),
    ("processes.0.version", "2"),
    ("processes.0.sub_steps", True),
    ("processes.0.sub_steps", 10001),
    ("processes.0.algorithm_mode", "gpu"),
    ("processes.0.parameters.distribution_type", "particle_resolved"),
    ("processes.0.parameters.distribution_type_units", "1"),
    ("processes.0.parameters.strategy", {"operation": "other"}),
    ("integration.steps", 1.5),
    ("integration.steps", 1000001),
    ("integration.time_step_s", 0),
    ("integration.time_step_s", False),
    ("integration.time_step_units", "min"),
    ("integration.root_seed", 0),
    ("observations.every_steps", -1),
    ("observations.fields", []),
    ("observations.fields", ["volume", "volume"]),
    ("observations.fields", ["histogram"]),
]


def changed(path, value):
    """Mutate one nested field of the declared input."""
    config = json.loads(RECIPE)
    *parents, key = path.split(".")
    node = config
    for name in parents:
        node = node[int(name) if name.isdigit() else name]
    node[key] = value
    return json.dumps(config)


def test_canonical_defaults(state, binding, tmp_path):
    """Defaults, filenames and object order are incidental."""
    resolved = resolve_simulation(RECIPE, aerosol=binding)
    assert (
        resolved.canonical_json
        == Path(__file__).with_name("resolved.json").read_text().strip()
    )
    assert (
        resolved.sha256
        == "6808e56f91568adec3e115a9ba85e34265e85ec4667322e874162e378f62d5e7"
    )
    assert (resolved.state_bytes, resolved.output_bytes) == (178, 11 * 12 * 8)
    config = json.loads(RECIPE)
    del config["integration"]["root_seed"]
    del (
        config["processes"][0]["sub_steps"],
        config["processes"][0]["algorithm_mode"],
    )
    save_aerosol(state, tmp_path / "copy")
    assert (
        resolve_simulation(
            json.dumps(config, sort_keys=True), aerosol=tmp_path / "copy"
        )
        == resolved
    )
    state.gas.name.reverse()
    save_aerosol(state, binding)
    assert resolve_simulation(RECIPE, aerosol=binding).sha256 != resolved.sha256


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("integration.time_step_s", 0.2),
        ("processes.0.algorithm_mode", "reference"),
        ("processes.0.sub_steps", 2),
        ("observations.every_steps", 20),
        (
            "observations.fields",
            json.loads(RECIPE)["observations"]["fields"][::-1],
        ),
    ],
)
def test_identity_changes(binding, path, value):
    """Solver settings and ordered fields are scientific inputs."""
    original = resolve_simulation(RECIPE, aerosol=binding)
    assert (
        resolve_simulation(changed(path, value), aerosol=binding).sha256
        != original.sha256
    )


@pytest.mark.parametrize(
    ("path", "literal"),
    [
        ("integration.steps", "100.0000000000000000001"),
        ("processes.0.sub_steps", "1.0000000000000001"),
        ("observations.every_steps", "10.0000000000000001"),
        ("integration.steps", "9.99999999999999999999e1"),
        ("processes.0.sub_steps", "1e-400"),
    ],
)
def test_fractional_controls_before_rounding(path, literal, binding):
    """Validate raw tokens before binary rounding can erase a fraction."""
    source = changed(path, "TOKEN").replace('"TOKEN"', literal)
    key = path.split(".")[-1]
    with pytest.raises(ValueError, match=key):
        resolve_simulation(source, aerosol=binding)


def test_exact_integer_forms_and_float64_timestep(binding):
    """Integral decimals and exponents retain the canonical identity."""
    source = (
        RECIPE.decode()
        .replace('"steps": 100', '"steps": 1.00e2')
        .replace('"sub_steps": 1', '"sub_steps": 1.0')
        .replace('"every_steps": 10', '"every_steps": 100e-1')
        .replace('"time_step_s": 0.1', '"time_step_s": 0.100000000000000001')
    )
    assert resolve_simulation(source, aerosol=binding) == resolve_simulation(
        RECIPE, aerosol=binding
    )


@pytest.mark.parametrize("field", ["temperature", "pressure"])
def test_brownian_transport_preflight(field, state, binding, tmp_path):
    """Reject positive inputs that cannot produce finite native transport."""
    getattr(state.environment, field)[0] = 5e-324
    save_aerosol(state, binding)
    output = tmp_path / "history"
    with patch.object(CoagulationFactory, "get_strategy") as build:
        with pytest.raises(ValueError, match=field):
            resolve_simulation(RECIPE, aerosol=binding)
        with pytest.raises(ValueError, match=field):
            run_simulation(RECIPE, aerosol=binding, output=output)
        build.assert_not_called()
    assert not output.exists()


@pytest.mark.parametrize(("path", "value"), INVALID)
def test_invalid_before_input_or_builder(tmp_path, path, value):
    """Reject unsupported requests before reading the absent binding."""
    with pytest.raises(ValueError, match=path.split(".")[-1]):
        run_simulation(
            changed(path, value),
            aerosol=tmp_path / "missing",
            output=tmp_path / "output",
        )


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (
            RECIPE.replace(b'"steps": 100', b'"steps": 1, "steps": 100'),
            "duplicate.*steps",
        ),
        (RECIPE.replace(b'"initial_state": "aerosol",', b""), "initial_state"),
        (RECIPE.replace(b"0.1", b"NaN"), "nonfinite"),
        (RECIPE.replace(b"0.1", b"1e999"), "time_step_s"),
        (RECIPE.replace(b"0.1", b"1e308"), "time_step_s"),
        (changed("integration.steps", 1000000), "record limit"),
    ],
)
def test_invalid_json_or_schedule(source, message, tmp_path):
    """Cover conditions outside JSON Schema's data model."""
    with pytest.raises(ValueError, match=message):
        resolve_simulation(source, aerosol=tmp_path / "missing")


def test_substep_underflow(binding):
    """The smallest positive timestep is representable until divided by two."""
    source = changed("integration.time_step_s", 5e-324)
    resolve_simulation(source, aerosol=binding)
    config = json.loads(source)
    config["processes"][0]["sub_steps"] = 2
    with pytest.raises(ValueError, match="integration.time_step_s"):
        resolve_simulation(json.dumps(config), aerosol=binding)


def test_catalog():
    """Offline discovery is detached and filtered to the requested mode."""
    assert operation_catalog("warp_prepared") == []
    entry, water = operation_catalog()
    assert water["operation"] == "condensation.isothermal"
    assert "gas_concentration" in water["fields"]
    assert "gas_concentration" not in entry["fields"]
    assert (entry["operation"], entry["version"]) == (
        "coagulation.brownian",
        "1",
    )
    assert entry["fields"]["particle_population"]["unit"] == "count"
    entry["initial_state"]["axes"].clear()
    assert operation_catalog()[0]["initial_state"]["axes"]["masses"] == [
        "box",
        "slot",
        "material",
    ]


def test_optional_schema_parity(binding):
    """Validate the same structural corpus with the optional draft validator."""
    validator = pytest.importorskip("jsonschema").Draft202012Validator
    schema = simulation_schema()
    validator.check_schema(schema)
    checker = validator(schema)
    for source in [
        RECIPE,
        changed("integration.steps", 1.0),
        changed("processes.0.algorithm_mode", "reference"),
    ]:
        checker.validate(json.loads(source))
        resolve_simulation(source, aerosol=binding)
    for path, value in INVALID:
        assert not checker.is_valid(json.loads(changed(path, value))), path


def test_factory_schedule_and_substeps(binding, tmp_path):
    """Resolve once through the factory and record a partial last interval."""
    config = json.loads(RECIPE)
    config["integration"]["steps"] = 5
    config["observations"] = {"every_steps": 2, "fields": ["number_density"]}
    config["processes"][0].update(algorithm_mode="reference", sub_steps=3)
    source = json.dumps(config)
    factory = CoagulationFactory()
    with (
        patch.object(
            CoagulationFactory, "get_strategy", wraps=factory.get_strategy
        ) as build,
        patch.object(
            Coagulation,
            "execute",
            autospec=True,
            side_effect=Coagulation.execute,
        ) as execute,
    ):
        result = run_simulation(
            source, aerosol=binding, output=tmp_path / "history"
        )
    build.assert_called_once_with("brownian", {"distribution_type": "discrete"})
    assert execute.call_count == 5
    for call in execute.call_args_list:
        assert call.args[0].algorithm_mode == "reference"
        assert call.kwargs == {"time_step": 0.1, "sub_steps": 3}
    assert set(result.arrays) == {"time", "number_density", "volume"}
    np.testing.assert_array_equal(result.arrays["time"], [0.0, 0.2, 0.4, 0.5])
    assert result.metadata["configuration"]["observations"]["times_s"] == [
        0.0,
        0.2,
        0.4,
        0.5,
    ]
    with pytest.raises(ValueError, match="output"):
        run_simulation(source, aerosol=binding, output=binding)


def test_offline_strategy_binding(binding):
    """Share Brownian rules without admitting standalone wall loss."""
    with (
        patch.object(CoagulationFactory, "get_builders") as builders,
        patch.object(CoagulationFactory, "get_strategy") as strategy,
        patch.object(Coagulation, "execute") as execute,
    ):
        process = simulation_schema("coagulation.brownian")["properties"][
            "processes"
        ]["items"]
        standalone = CoagulationFactory().schema("brownian")
        assert (
            process["properties"]["parameters"]
            == standalone["properties"]["parameters"]
        )
        resolve_simulation(RECIPE, aerosol=binding)
        duplicate = RECIPE.replace(
            b'"distribution_type":',
            b'"distribution_type": null, "distribution_type":',
        )
        for source, message in [
            (duplicate, "duplicate.*distribution_type"),
            (changed("processes.0.version", "2"), "version"),
            (
                changed("processes.0.operation", "wall_loss.spherical"),
                "operation",
            ),
            (
                changed(
                    "processes.0.parameters.distribution_type", "continuous_pdf"
                ),
                "distribution_type",
            ),
        ]:
            with pytest.raises(ValueError, match=message):
                resolve_simulation(source, aerosol=binding)
        builders.assert_not_called()
        strategy.assert_not_called()
        execute.assert_not_called()
