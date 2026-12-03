"""Wall loss strategy factory.

Provides a factory for creating neutral or charged wall loss strategies by
name using registered builders.
"""

from typing import Any, Dict, Optional, Union

from particula.abc_factory import StrategyFactoryABC
from particula.dynamics.wall_loss.wall_loss_builders import (
    ChargedWallLossBuilder,
    CylindricalWallLossBuilder,
    RectangularWallLossBuilder,
    SphericalWallLossBuilder,
)

BuilderType = Union[
    SphericalWallLossBuilder,
    RectangularWallLossBuilder,
    ChargedWallLossBuilder,
    CylindricalWallLossBuilder,
]


class WallLossFactory(StrategyFactoryABC):
    """Factory for wall loss strategies.

    Builds wall loss strategies using registered builders and the
    :class:`StrategyFactoryABC` workflow.

    Supported strategy types:
        - "spherical": ``SphericalWallLossStrategy`` for spherical chambers.
        - "rectangular": ``RectangularWallLossStrategy`` for box chambers.
        - "cylindrical": ``CylindricalWallLossStrategy`` for upright cylinders.
        - "charged": ``ChargedWallLossStrategy`` with image-charge
          enhancement and optional electric-field drift; requires geometry
          and matching size parameters.
    """

    def get_builders(self) -> Dict[str, BuilderType]:
        """Return available wall loss builders keyed by strategy name.

        Returns:
            Dict[str, BuilderType]: Mapping of strategy type to builder.
        """
        return {
            "spherical": SphericalWallLossBuilder(),
            "rectangular": RectangularWallLossBuilder(),
            "charged": ChargedWallLossBuilder(),
            "cylindrical": CylindricalWallLossBuilder(),
        }

    def get_strategy(
        self, strategy_type: str, parameters: Optional[Dict[str, Any]] = None
    ):
        """Create a wall loss strategy using its corresponding builder.

        Args:
            strategy_type: Strategy name ("spherical", "rectangular",
                "cylindrical", or "charged").
            parameters: Optional parameter mapping for the builder. Include
                geometry keys for the chosen chamber
                plus optional ``wall_potential`` and ``wall_electric_field``
                entries, and ``distribution_type`` when needed.

        Returns:
            result (WallLossStrategy): Built wall loss strategy instance.

        Raises:
            ValueError: If ``strategy_type`` is unknown or parameters are
                invalid.
        """
        builder_map = self.get_builders()
        builder = builder_map.get(strategy_type.lower())
        if builder is None:
            raise ValueError(f"Unknown strategy type: {strategy_type}")

        parameter_copy = dict(parameters) if parameters else {}
        distribution_type = parameter_copy.pop("distribution_type", None)

        if parameter_copy:
            builder.set_parameters(parameter_copy)
        if distribution_type is not None:
            builder.set_distribution_type(distribution_type)

        return builder.build()
