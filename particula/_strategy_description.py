"""Offline descriptions for discrete strategies with scalar SI parameters."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation

from particula._json import _keys, _number


def _quantity_pattern(unit: str) -> str:
    # Require a nonzero mantissa. Range checks still need float64 conversion.
    return (
        r"^(?=[0-9.]*[1-9])(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
        rf"(?:[eE][+-]?[0-9]+)?[ \t]+{re.escape(unit)}(?![\s\S])"
    )


@dataclass(frozen=True)
class DiscreteStrategy:
    """Declare a versioned operation and its required positive SI quantities."""

    operation: str
    version: str
    quantities: tuple[tuple[str, str], ...] = ()

    @property
    def builder_key(self) -> str:
        """Return the local name within the declaring factory."""
        return self.operation.split(".")[1]

    def schema(self) -> dict:
        """Describe the standalone input, without runnable controls."""
        fields = {"distribution_type": {"type": "string", "const": "discrete"}}
        for name, unit in self.quantities:
            fields[name] = {
                "type": "string",
                "pattern": _quantity_pattern(unit),
                "description": f"Positive finite float64 value in {unit}.",
            }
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
                    "required": list(fields),
                    "properties": fields,
                },
            },
        }

    def bind(
        self, parameters: Mapping[str, object], *, path: str = "parameters"
    ) -> dict:
        """Return fresh native setter arguments without invoking a builder."""
        required = ["distribution_type", *(name for name, _ in self.quantities)]
        _keys(parameters, path, required)
        distribution = parameters["distribution_type"]
        if not isinstance(distribution, str) or distribution != "discrete":
            raise ValueError("parameters.distribution_type must be discrete")

        native: dict = {"distribution_type": distribution}
        for name, unit in self.quantities:
            value = parameters[name]
            if not isinstance(value, str) or not re.fullmatch(
                _quantity_pattern(unit), value
            ):
                raise ValueError(
                    f"parameters.{name} requires a positive value in {unit}"
                )
            try:
                magnitude = Decimal(value.split()[0])
            except InvalidOperation as error:
                raise ValueError(f"parameters.{name} out of range") from error
            native[name] = _number(magnitude, f"parameters.{name}")
            native[f"{name}_units"] = unit
        return native
