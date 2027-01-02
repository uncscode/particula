"""Construct standalone bulk strategies from native options or strict JSON."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Self

from particula._json import _keys
from particula.abc_builder import BuilderABC
from particula.abc_factory import StrategyFactoryABC
from particula.dynamics.bulk.strategy import (
    _INTEGRATIONS,
    KesslerStrategy,
    _validate_integration,
)


@dataclass(frozen=True, slots=True)
class BulkStrategyDescription:
    """Describe the integration choice for fixed-coefficient collection.

    Version 1 has one optional, unitless enum. Mixing ratios and elapsed
    seconds are runtime inputs. There are no tunable thresholds, process
    switches, limiter overrides or backend settings.
    """

    builder_key: str = KesslerStrategy.profile_id
    version: str = "1"

    def schema(self) -> dict:
        """Return a fresh standalone schema including the default rule."""
        return {
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object",
            "additionalProperties": False,
            "required": ["type", "parameters"],
            "properties": {
                "type": {"const": self.builder_key},
                "version": {"const": self.version, "default": self.version},
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {
                        "integration": {
                            "type": "string",
                            "enum": list(_INTEGRATIONS),
                            "default": _INTEGRATIONS[0],
                            "description": (
                                "WRF v4.6.1 finite map or forward Euler "
                                "on the continuous sensitivity law."
                            ),
                        }
                    },
                },
            },
        }

    def bind(self, parameters: Mapping[str, object]) -> dict:
        """Check optional fields without constructing a strategy."""
        _keys(parameters, "parameters", (), ("integration",))
        if "integration" in parameters:
            return {
                "integration": _validate_integration(parameters["integration"])
            }
        return {}


_KESSLER = BulkStrategyDescription()


class KesslerBuilder(BuilderABC):
    """Build an immutable Kessler mass-collection strategy."""

    def __init__(self) -> None:
        """Start with the pinned WRF update."""
        super().__init__()
        self.integration = _INTEGRATIONS[0]

    def set_integration(self, integration: str) -> Self:
        """Choose the WRF map or forward Euler for sensitivity work."""
        self.integration = _validate_integration(integration)
        return self

    def check_keys(self, parameters: dict) -> None:
        """Allow only the optional dimensionless integration rule."""
        _keys(parameters, "parameters", (), ("integration",))

    def set_parameters(self, parameters: dict) -> Self:
        """Apply supplied options and preserve omitted settings."""
        self.check_keys(parameters)
        if "integration" in parameters:
            self.set_integration(parameters["integration"])
        return self

    def build(self) -> KesslerStrategy:
        """Return a strategy independent of future builder changes."""
        return KesslerStrategy(integration=self.integration)


class BulkMicrophysicsFactory(
    StrategyFactoryABC[KesslerBuilder, KesslerStrategy]
):
    """Construct the kessler1969 profile independently of backend choice."""

    _descriptions = (_KESSLER,)

    def get_builders(self) -> dict[str, KesslerBuilder]:
        """Return a fresh builder for each supported profile."""
        return {_KESSLER.builder_key: KesslerBuilder()}

    def get_strategy(
        self, strategy_type: str, parameters: dict[str, Any] | None = None
    ) -> KesslerStrategy:
        """Reject malformed native arguments, including falsey non-mappings."""
        if not isinstance(strategy_type, str):
            raise ValueError("Expected a bulk strategy name")
        if parameters is not None and not isinstance(parameters, Mapping):
            raise ValueError("parameters must be an object")
        return super().get_strategy(strategy_type, parameters)
