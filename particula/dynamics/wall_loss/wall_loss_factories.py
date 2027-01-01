"""Wall loss strategy factory.

Provides a factory for creating neutral or charged wall loss strategies by
name using registered builders.
"""

from typing import Any, Dict, Optional, Union

from particula._strategy_description import DiscreteStrategy
from particula.abc_factory import StrategyFactoryABC
from particula.dynamics.wall_loss.wall_loss_builders import (
    ChargedWallLossBuilder,
    CoupledCylindricalWallLossBuilder,
    CoupledRectangularWallLossBuilder,
    CoupledSphericalWallLossBuilder,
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

SPHERICAL_V1 = DiscreteStrategy(
    "wall_loss.spherical",
    "1",
    (("chamber_radius", "m"), ("wall_eddy_diffusivity", "1/s")),
)


class WallLossFactory(StrategyFactoryABC):
    """Factory for wall loss strategies.

    Builds wall loss strategies using registered builders and the
    :class:`StrategyFactoryABC` workflow.

    Supported strategy types:
        - "spherical": ``SphericalWallLossStrategy`` for spherical chambers.
        - "rectangular": ``RectangularWallLossStrategy`` for box chambers.
        - "coupled_rectangular", "coupled_spherical", "coupled_cylindrical":
          absorbing films with a uniform horizontal electric field.
        - "cylindrical": ``CylindricalWallLossStrategy`` for upright cylinders.
        - "charged": ``ChargedWallLossStrategy`` with image-charge
          enhancement and optional electric-field drift; requires geometry
          and matching size parameters.
    """

    _descriptions = (SPHERICAL_V1,)

    def get_builders(self) -> Dict[str, BuilderType]:
        """Return available wall loss builders keyed by strategy name.

        Returns:
            Dict[str, BuilderType]: Mapping of strategy type to builder.
        """
        return {
            SPHERICAL_V1.builder_key: SphericalWallLossBuilder(),
            "rectangular": RectangularWallLossBuilder(),
            "charged": ChargedWallLossBuilder(),
            "coupled_cylindrical": CoupledCylindricalWallLossBuilder(),
            "coupled_rectangular": CoupledRectangularWallLossBuilder(),
            "coupled_spherical": CoupledSphericalWallLossBuilder(),
            "cylindrical": CylindricalWallLossBuilder(),
        }

    def get_strategy(
        self, strategy_type: str, parameters: Optional[Dict[str, Any]] = None
    ):
        """Create a wall loss strategy using its corresponding builder.

        Args:
            strategy_type: Strategy name ("spherical", "rectangular",
                "cylindrical", "charged", or a "coupled_" geometry).
            parameters: Builder settings for geometry, wall_eddy_diffusivity
                and optional distribution_type. Coupled strategies require
                field_axis and scalar wall_electric_field. Only "charged"
                accepts wall_potential and a rectangular field vector.

        Returns:
            result (WallLossStrategy): The configured wall loss strategy.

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
