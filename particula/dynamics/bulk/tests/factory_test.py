"""Offline discovery and round trips for the standalone bulk profile."""

import json
from dataclasses import FrozenInstanceError, asdict

import pytest

from particula.abc_builder import BuilderABC
from particula.abc_factory import StrategyFactoryABC
from particula.dynamics.bulk.factory import (
    BulkMicrophysicsFactory,
    KesslerBuilder,
)
from particula.dynamics.bulk.strategy import (
    BulkMicrophysicsStrategyABC,
    KesslerStrategy,
)

PROFILE = "kessler1969"
CONFIG = {"type": PROFILE, "parameters": {}}


@pytest.mark.parametrize("integration", ["wrf461", "forward_euler"])
def test_construction_round_trip(integration):
    """Direct, optional setter, native factory and JSON paths agree."""
    factory = BulkMicrophysicsFactory()
    assert isinstance(factory, StrategyFactoryABC)
    builder = factory.get_builders()[PROFILE]
    assert isinstance(builder, BuilderABC)
    strategy = KesslerStrategy(integration=integration)
    assert isinstance(strategy, BulkMicrophysicsStrategyABC)
    options = asdict(strategy)
    assert options == {"integration": integration}
    config = {**CONFIG, "version": "1", "parameters": options}
    encoded = json.dumps(config).encode()
    assert factory.validate(encoded) is None
    assert factory.from_json(encoded) == strategy
    assert factory.from_dict(config) == strategy
    assert factory.get_strategy(PROFILE, options) == strategy
    assert KesslerBuilder().set_integration(integration).build() == strategy
    assert (
        builder.set_parameters(options).set_parameters({}).build() == strategy
    )
    options.clear()
    builder.set_integration("wrf461")
    assert strategy.integration == integration
    with pytest.raises(FrozenInstanceError):
        strategy.integration = "other"
    assert factory.get_strategy(PROFILE) == KesslerStrategy("wrf461")
    assert factory.from_json(json.dumps(CONFIG)) == KesslerStrategy()


def test_offline_schema(monkeypatch):
    """Discovery, schema and strict validation require no builder lookup."""
    factory = BulkMicrophysicsFactory()

    def forbidden():
        pytest.fail("offline path reached a builder")

    monkeypatch.setattr(factory, "get_builders", forbidden)
    assert factory.available() == (PROFILE,)
    with pytest.raises(ValueError):
        factory.schema("sb2001")
    schema = factory.schema(PROFILE)
    rule = schema["properties"]["parameters"]["properties"]["integration"]
    assert rule["default"] == "wrf461"
    assert rule["enum"] == ["wrf461", "forward_euler"]
    rule["enum"].clear()
    assert factory.schema(PROFILE) != schema
    assert factory.validate(json.dumps(CONFIG)) is None
    validator = pytest.importorskip("jsonschema").Draft202012Validator
    schema = factory.schema(PROFILE)
    validator.check_schema(schema)
    check = validator(schema)
    check.validate(CONFIG)
    check.validate({**CONFIG, "parameters": {"integration": "forward_euler"}})
    for params in ({"integration": False}, {"integration": "rk4"}, {"dt": 2}):
        assert not check.is_valid({**CONFIG, "parameters": params})


@pytest.mark.parametrize(
    "bad", [None, 0, True, [], {}, "WRF461", "euler", "1 s"]
)
def test_invalid_integration(bad):
    """Reject invalid enum values without changing the last valid setting."""
    builder = KesslerBuilder().set_integration("forward_euler")
    with pytest.raises(ValueError, match="integration"):
        KesslerStrategy(bad)
    with pytest.raises(ValueError, match="integration"):
        builder.set_integration(bad)
    assert builder.build() == KesslerStrategy("forward_euler")
    _reject_options({"integration": bad})


def _reject_options(options):
    factory = BulkMicrophysicsFactory()
    with pytest.raises(ValueError):
        KesslerBuilder().set_parameters(options)
    with pytest.raises(ValueError):
        factory.get_strategy(PROFILE, options)
    _reject_config({**CONFIG, "parameters": options})


def _reject_config(config):
    factory = BulkMicrophysicsFactory()
    with pytest.raises(ValueError):
        factory.from_dict(config)
    for method in (factory.from_json, factory.validate):
        with pytest.raises(ValueError):
            method(json.dumps(config))


@pytest.mark.parametrize(
    "options",
    [
        [],
        False,
        "",
        {"threshold": "0 kg/kg"},
        {"time_step": "1 s"},
        {"integration_units": "s"},
        {"limiter": "clip"},
        {"backend": "cuda"},
        {"distribution_type": "discrete"},
        {"accretion": False},
    ],
)
def test_invalid_options(options):
    """No tacit defaults for malformed objects or unsupported controls."""
    _reject_options(options)


def test_invalid_envelope():
    """Reject unsupported profiles, versions, duplicate keys and extra fields."""
    factory = BulkMicrophysicsFactory()
    for name in ("sb2001", "bulk.kessler1969", None):
        with pytest.raises(ValueError):
            factory.get_strategy(name)
        _reject_config({**CONFIG, "type": name})
    for config in (
        {"type": PROFILE},
        {**CONFIG, "parameters": None},
        {**CONFIG, "version": 1},
        {**CONFIG, "version": "2"},
        {**CONFIG, "backend": "cpu"},
    ):
        _reject_config(config)
    for method in (factory.validate, factory.from_json):
        with pytest.raises(ValueError, match="duplicate"):
            method(
                '{"type":"kessler1969","parameters":'
                '{"integration":"forward_euler","integration":"wrf461"}}'
            )
        with pytest.raises(ValueError, match="nonfinite"):
            method('{"type":"kessler1969","parameters":{"integration":NaN}}')
