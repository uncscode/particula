"""Abstract base class for factories that use builders to create strategies."""

import logging
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, ClassVar, Dict, Generic, Optional, Protocol, TypeVar

from particula._json import _document, _keys

logger = logging.getLogger("particula")
_DEFAULT_VERSION = "1"

# Define a generic type variable for the strategy type, to get good type hints
BuilderT = TypeVar("BuilderT")
StrategyT = TypeVar("StrategyT")


class _StrategyDescription(Protocol):
    """Offline contract shared by descriptions with different field rules."""

    @property
    def builder_key(self) -> str: ...

    @property
    def version(self) -> str: ...

    def schema(self) -> dict: ...

    def bind(self, parameters: Mapping[str, object]) -> dict: ...


class StrategyFactoryABC(ABC, Generic[BuilderT, StrategyT]):
    """Abstract base class for strategy factories.

    This class provides a generic interface for creating strategy objects
    using builder objects. Standalone JSON is opt-in. Only strategies with
    an explicit description appear in available().

    Methods:
        - get_builders:
            Returns the mapping of strategy types to builder instances.
        - get_strategy:
            Gets the strategy instance for the specified strategy.

    Examples:
        ```py title="Simple Usage"
        my_factory = SomeSpecificFactory()
        strategy_instance = my_factory.get_strategy(
            "example_type", {"param": 123}
        )
        # strategy_instance is now built using "example_type"
        ```

    References:
    - "Factory Method Pattern,"
    [Wikipedia](https://en.wikipedia.org/wiki/Factory_method_pattern)
    """

    _descriptions: ClassVar[tuple[_StrategyDescription, ...]] = ()

    def available(self) -> tuple[str, ...]:
        """List local types that accept standalone JSON descriptions."""
        return tuple(item.builder_key for item in self._descriptions)

    def _description(
        self, strategy_type: str, version: str
    ) -> _StrategyDescription:
        if isinstance(strategy_type, str) and isinstance(version, str):
            for item in self._descriptions:
                if (
                    item.builder_key == strategy_type
                    and item.version == version
                ):
                    return item
        raise ValueError("unsupported strategy type or version")

    def schema(self, strategy_type: str) -> dict:
        """Return a detached JSON Schema for a supported local type.

        Version defaults to "1". Use validate for numerical range checks.
        Unknown types raise ValueError.
        """
        return self._description(strategy_type, _DEFAULT_VERSION).schema()

    def _resolve(self, config: Mapping[str, Any]) -> tuple[str, dict]:
        _keys(config, "strategy", ("type", "parameters"), ("version",))
        description = self._description(
            config["type"], config.get("version", _DEFAULT_VERSION)
        )
        return description.builder_key, description.bind(config["parameters"])

    def validate(self, config_json: str | bytes) -> None:
        """Check raw JSON without creating builders or strategies.

        Returns None on success. Invalid descriptions, including duplicate
        keys and unsupported versions, raise ValueError.
        """
        self._resolve(_document(config_json, "strategy"))

    def from_json(self, config_json: str | bytes) -> StrategyT:
        """Validate raw JSON text or bytes and build the described strategy.

        Duplicate keys, nonfinite constants and unsupported descriptions
        raise ValueError before dispatch to get_strategy.
        """
        return self.from_dict(_document(config_json, "strategy"))

    def from_dict(self, config: Mapping[str, Any]) -> StrategyT:
        """Build from a mapping with the same fields and units as the JSON.

        Invalid descriptions raise ValueError. Use from_json for raw input
        to detect duplicate keys and retain precision during parsing.
        """
        strategy_type, parameters = self._resolve(config)
        return self.get_strategy(strategy_type, parameters)

    @abstractmethod
    def get_builders(self) -> Dict[str, BuilderT]:
        """Retrieve a mapping of strategy types to builder instances.

        Returns:
            dict: A dictionary that maps strategy type names (str) to
            builder instances.

        Examples:
            ```py title="Coagulation Factory Example"
            from particula.dynamics import CoagulationFactory

            builders = CoagulationFactory().get_builders()
            # Example result:
            # {
            #     "brownian": BrownianCoagulationBuilder(),
            #     "charged": ChargedCoagulationBuilder(),
            #     "turbulent_shear": TurbulentShearCoagulationBuilder(),
            #     "turbulent_dns": TurbulentDNSCoagulationBuilder(),
            #     "combine": CombineCoagulationStrategyBuilder(),
            # }
            ```

        References:
            - "Factory Method Pattern,"
            [Wikipedia](https://en.wikipedia.org/wiki/Factory_method_pattern)
        ```
        """

    def get_strategy(
        self, strategy_type: str, parameters: Optional[Dict[str, Any]] = None
    ) -> StrategyT:
        """Create a strategy instance using its corresponding builder.

        Args:
            strategy_type (str): Name of the strategy to build.
            parameters (Dict[str, Any], optional): Dictionary of parameters
                to configure the chosen builder.

        Returns:
            StrategyT: The built strategy object corresponding to the
                specified type.

        Raises:
            ValueError: If the `strategy_type` is unknown, or if any required
                parameter is invalid/missing for the chosen builder.

        Examples:
            ```py title="Strategy Creation Example"
            my_factory = SomeStrategyFactory()
            my_strategy = my_factory.get_strategy(
                "desired_strategy", {"param_x": 42}
            )
            # my_strategy is now an instance configured with param_x=42
            ```

        References:
            - "Factory Method Pattern,"
            [Wikipedia](https://en.wikipedia.org/wiki/Factory_method_pattern)
        """
        builder_map = self.get_builders()
        builder = builder_map.get(strategy_type.lower())
        if builder is None:
            message = f"Unknown strategy type: {strategy_type}"
            logger.error(message)
            raise ValueError(message)

        if parameters and hasattr(builder, "set_parameters"):
            builder.set_parameters(parameters)  # type: ignore

        return builder.build()  # type: ignore
