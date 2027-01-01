"""Offline factory descriptions, strict input and native numerical parity."""

import json
from types import MappingProxyType
from unittest.mock import patch
from weakref import WeakValueDictionary

import numpy as np
import pytest
from particula import dynamics, particles

DISCRETE = {"distribution_type": "discrete"}
BROWNIAN = {"type": "brownian", "parameters": DISCRETE}
SPHERE = {
    "type": "spherical",
    "parameters": {
        **DISCRETE,
        "chamber_radius": "0.5 m",
        "wall_eddy_diffusivity": "0.001 1/s",
    },
}
CASES = [
    (dynamics.CoagulationFactory, BROWNIAN),
    (dynamics.WallLossFactory, SPHERE),
]


@pytest.fixture
def offline(monkeypatch):
    """Make any builder lookup or strategy dispatch fail immediately."""

    def forbidden(*args, **kwargs):
        pytest.fail("offline request reached construction")

    for cls in (
        dynamics.CoagulationFactory,
        dynamics.WallLossFactory,
        dynamics.CondensationFactory,
    ):
        monkeypatch.setattr(cls, "get_builders", forbidden)
        monkeypatch.setattr(cls, "get_strategy", forbidden)


def test_default_empty(offline):
    """An existing native isothermal builder does not opt in automatically."""
    factory = dynamics.CondensationFactory()
    assert factory.available() == ()
    with pytest.raises(ValueError, match="type"):
        factory.schema("isothermal")
    with pytest.raises(ValueError, match="type"):
        factory.from_dict({**BROWNIAN, "type": "isothermal"})


@pytest.mark.parametrize(("cls", "config"), CASES)
def test_discovery_and_rejection(offline, cls, config):
    """Both input paths enforce the closed shape before construction."""
    factory = cls()
    name = config["type"]
    assert factory.available() == (name,)
    schema = factory.schema(name)
    assert schema["properties"]["version"] == {"const": "1", "default": "1"}
    schema["properties"].clear()
    assert factory.schema(name)["properties"]["type"] == {"const": name}
    factory.validate(json.dumps(config))
    factory.validate(json.dumps({**config, "version": "1"}).encode())
    with pytest.raises(ValueError):
        factory.schema("charged")

    params = config["parameters"]
    for invalid in [
        None,
        [],
        {},
        {"type": name},
        {"parameters": params},
        {**config, "parameters": []},
    ]:
        _reject(factory, invalid)
    for value in ["charged", name.upper(), [], None]:
        _reject(factory, {**config, "type": value})
    for version in ["2", 1, None, True, {}]:
        _reject(factory, {**config, "version": version})
    for field in params:
        missing = params.copy()
        del missing[field]
        _reject(factory, {**config, "parameters": missing})
    for distribution in ["continuous_pdf", True, [], None]:
        wrong = {**params, "distribution_type": distribution}
        _reject(factory, {**config, "parameters": wrong})
    for key, value in [
        ("algorithm_mode", "optimized"),
        ("sub_steps", 1),
        ("extra", None),
    ]:
        _reject(factory, {**config, key: value})
        _reject(factory, {**config, "parameters": {**params, key: value}})

    with pytest.raises(ValueError):
        factory.from_dict({**config, 1: False})
    with pytest.raises(ValueError):
        factory.from_json(config)
    with pytest.raises(ValueError):
        factory.from_dict(json.dumps(config))


def _reject(factory, invalid):
    source = json.dumps(invalid)
    for method, value in [
        (factory.validate, source),
        (factory.from_json, source.encode()),
        (factory.from_dict, invalid),
    ]:
        with pytest.raises(ValueError):
            method(value)


@pytest.mark.parametrize(("cls", "config"), CASES)
def test_strict_json(offline, cls, config):
    """Reject repeated keys even when the last value would be valid."""
    factory = cls()
    raw = json.dumps(config)
    for key in ("type", "distribution_type"):
        duplicate = raw.replace(f'"{key}":', f'"{key}": null, "{key}":')
        with pytest.raises(ValueError, match=f"duplicate.*{key}"):
            factory.from_json(duplicate)
    for token in ("NaN", "Infinity", "-Infinity"):
        with pytest.raises(ValueError, match="nonfinite"):
            factory.validate(raw.replace('"discrete"', token))


@pytest.mark.parametrize(
    ("key", "unit"), [("chamber_radius", "m"), ("wall_eddy_diffusivity", "1/s")]
)
def test_quantities(offline, key, unit):
    """No guessing units, nonpositive, nonfinite or unrepresentable values."""
    factory = dynamics.WallLossFactory()
    invalid = [1, False, [1], None, {}, "1", "1 kg", "1 " + unit + "\n"]
    invalid.extend([float("inf"), float("nan")])
    numbers = ["-1", "0", "0.0e5", "nan", "inf", "1e500", "1e-500", "1_0"]
    invalid.extend(f"{number} {unit}" for number in numbers)
    for value in invalid:
        _reject(
            factory,
            {**SPHERE, "parameters": {**SPHERE["parameters"], key: value}},
        )


def test_mapping_with_iterable_keys():
    """Nested mappings may return an iterator instead of a set-like view."""

    class Distribution(str):
        """Allow a weak reference to the distribution name."""

    distribution = Distribution("discrete")
    parameters = WeakValueDictionary(distribution_type=distribution)
    strategy = dynamics.CoagulationFactory().from_dict(
        {"type": "brownian", "parameters": parameters}
    )
    assert strategy.distribution_type == "discrete"


def test_wall_setter_override():
    """A subclass can still customize native builders after normalization."""
    factory = dynamics.WallLossFactory()
    builders = factory.get_builders()
    sphere = builders["spherical"]
    config = {
        **SPHERE,
        "parameters": {**SPHERE["parameters"], "chamber_radius": "7.5e-1 m"},
    }
    with (
        patch.object(factory, "get_builders", return_value=builders) as lookup,
        patch.object(
            sphere, "set_chamber_radius", wraps=sphere.set_chamber_radius
        ) as radius,
    ):
        wall = factory.from_dict(config)
    lookup.assert_called_once_with()
    radius.assert_called_once_with(0.75, "m")
    assert wall.chamber_radius == 0.75


@pytest.mark.parametrize(("cls", "config"), CASES)
def test_schema(offline, cls, config):
    """The optional validator can check standalone structure and SI units."""
    validator = pytest.importorskip("jsonschema").Draft202012Validator
    schema = cls().schema(config["type"])
    validator.check_schema(schema)
    check = validator(schema)
    check.validate(config)
    assert not check.is_valid({**config, "version": 1})
    assert not check.is_valid({**config, "sub_steps": 1})
    for key in config["parameters"]:
        wrong = {**config["parameters"], key: "1 kg"}
        assert not check.is_valid({**config, "parameters": wrong})


@pytest.mark.parametrize(("cls", "config"), CASES)
def test_native_parity(cls, config):
    """Compare JSON and read-only mappings with native setters and kernels."""
    particle = particles.create_particle_data_from_radii(
        radii=np.array([2e-8, 1e-7, 5e-7]),
        population=np.ones(3),
        distribution_type="discrete",
        density=1000.0,
        volume=0.25,
    )
    radius = particle.radii[0]
    if config is SPHERE:
        native = {
            **DISCRETE,
            "chamber_radius": 0.5,
            "chamber_radius_units": "m",
            "wall_eddy_diffusivity": 0.001,
            "wall_eddy_diffusivity_units": "1/s",
        }
        method = "loss_coefficient"
        expected = (
            dynamics.get_spherical_wall_loss_coefficient_via_system_state(
                0.001, radius, 1000.0, 298.15, 101325.0, 0.5
            )
        )
    else:
        native = DISCRETE
        method = "kernel"
        expected = dynamics.get_brownian_kernel_via_system_state(
            radius, particle.masses[0, :, 0], 298.15, 101325.0
        )
    factory = cls()
    raw = json.dumps(config)
    mapping = MappingProxyType(
        {
            **config,
            "version": "1",
            "parameters": MappingProxyType(config["parameters"]),
        }
    )
    direct = factory.get_strategy(config["type"], native)
    for build, source in [
        (factory.from_json, raw),
        (factory.from_json, raw.encode()),
        (factory.from_dict, mapping),
    ]:
        with patch.object(
            factory, "get_strategy", wraps=factory.get_strategy
        ) as dispatch:
            strategy = build(source)
        dispatch.assert_called_once_with(config["type"], native)
        assert type(strategy) is type(direct)
        assert strategy.distribution_type == "discrete"
        actual = getattr(strategy, method)(particle, 298.15, 101325.0)
        np.testing.assert_array_equal(
            actual, getattr(direct, method)(particle, 298.15, 101325.0)
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)
