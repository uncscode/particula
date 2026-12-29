"""Sedimentation Coagulation builder class."""

from typing import Self

from particula.dynamics._settling import SettlingBuilder
from particula.dynamics.coagulation.coagulation_builder import (
    coagulation_builder_mixin,
)

from ..coagulation_strategy.coagulation_strategy_abc import (
    CoagulationStrategyABC,
)
from ..coagulation_strategy.sedimentation_coagulation_strategy import (
    SedimentationCoagulationStrategy,
)
from ..sedimentation_kernel import (
    CollisionEfficiency,
    _normalize_efficiency,
    _validate_settling_model,
)


class SedimentationCoagulationBuilder(
    SettlingBuilder,
    coagulation_builder_mixin.BuilderDistributionTypeMixin,
):
    """Sedimentation Coagulation builder class.

    Creates a `SedimentationCoagulationStrategy` given a distribution type
    (e.g., "discrete", "continuous_pdf", or "particle_resolved"). Ensures
    the required parameters are set before building the strategy.

    Attributes:
        distribution_type: Representation of the particle
            size distribution.
        settling_model: "stokes" (default) or "drag" for finite Re.
        collision_efficiency: Optional constant or radius-pair function.

    Methods:
    - set_distribution_type : Set the distribution type.
    - set_shape_factor : Set the common or per-bin drag ratio.
    - set_settling_model : Select the settling law.
    - set_collision_efficiency : Set a constant or radius-pair function.
    - build : Validate parameters and return a
      SedimentationCoagulationStrategy instance.

    Examples:
        ```py title="Example of using SedimentationCoagulationBuilder"
        import particula as par
        builder = par.dynamics.SedimentationCoagulationBuilder()
        builder.set_distribution_type("discrete").set_settling_model("drag")
        strategy = builder.build()
        # strategy is now a SedimentationCoagulationStrategy instance
        ```
    """

    def __init__(self):
        """Initialize the Sedimentation coagulation builder.

        Sets up the builder with required parameters for creating a
        SedimentationCoagulationStrategy.
        """
        required_parameters = ["distribution_type"]
        SettlingBuilder.__init__(self, required_parameters)
        coagulation_builder_mixin.BuilderDistributionTypeMixin.__init__(self)
        self.settling_model = "stokes"
        self.collision_efficiency: CollisionEfficiency | None = None

    def set_collision_efficiency(
        self, collision_efficiency: CollisionEfficiency | None
    ) -> Self:
        """Set a nonnegative factor or a function of ordered radii [m].

        Pass None to restore geometric collisions.
        """
        self.collision_efficiency = _normalize_efficiency(collision_efficiency)
        return self

    def set_settling_model(self, settling_model: str) -> Self:
        """Choose the settling law for the next strategy.

        Args:
            settling_model: "stokes" (default) for slip-corrected Stokes
                settling or "drag" for finite Re on native CPU.

        Returns:
            This builder for method chaining.

        Raises:
            ValueError: If the settling model is unknown.
        """
        _validate_settling_model(settling_model)
        self.settling_model = settling_model
        return self

    def check_keys(self, parameters: dict) -> None:
        """Check distribution and optional sedimentation settings."""
        valid = {
            "distribution_type",
            "distribution_type_units",
            "settling_model",
            "collision_efficiency",
            "shape_factor",
        }
        if unknown := parameters.keys() - valid:
            raise ValueError(
                f"Unknown parameters {sorted(unknown)}. "
                f"Valid keys are {sorted(valid)}."
            )
        if "distribution_type" not in parameters:
            raise ValueError("Missing required parameter(s): distribution_type")

    def set_parameters(self, parameters: dict) -> Self:
        """Load the distribution and optional sedimentation settings."""
        model = parameters.get("settling_model", self.settling_model)
        _validate_settling_model(model)
        efficiency = _normalize_efficiency(
            parameters.get("collision_efficiency", self.collision_efficiency)
        )
        super().set_parameters(parameters)
        self.collision_efficiency = efficiency
        self.settling_model = model
        return self

    def build(self) -> CoagulationStrategyABC:
        """Validate and return SedimentationCoagulationStrategy object."""
        self.pre_build_check()
        return SedimentationCoagulationStrategy(
            distribution_type=self.distribution_type,
            settling_model=self.settling_model,
            shape_factor=self.shape_factor,
            collision_efficiency=self.collision_efficiency,
        )
