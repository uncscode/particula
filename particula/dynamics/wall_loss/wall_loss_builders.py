"""Wall loss strategy builders.

Provides builder classes for constructing wall loss strategies with validated
parameters and unit conversion support.
"""

from typing import Optional, Self

from particula.abc_builder import BuilderABC
from particula.builder_mixin import (
    BuilderChamberDimensionsMixin,
    BuilderChamberRadiusMixin,
    BuilderDistributionTypeMixin,
    BuilderWallEddyDiffusivityMixin,
    BuilderWallElectricFieldMixin,
    BuilderWallPotentialMixin,
)
from particula.dynamics._settling import SettlingBuilder
from particula.dynamics.mass_mobility import MassMobility, MobilityBuilder
from particula.dynamics.wall_loss import _native
from particula.dynamics.wall_loss.wall_loss_strategies import (
    ChargedWallLossStrategy,
    CoupledCylindricalWallLossStrategy,
    CoupledRectangularWallLossStrategy,
    CoupledSphericalWallLossStrategy,
    CylindricalWallLossStrategy,
    RectangularWallLossStrategy,
    SphericalWallLossStrategy,
)
from particula.util.convert_units import get_unit_conversion
from particula.util.validate_inputs import validate_inputs


class SphericalWallLossBuilder(
    MobilityBuilder,
    SettlingBuilder,
    BuilderWallEddyDiffusivityMixin,
    BuilderChamberRadiusMixin,
    BuilderDistributionTypeMixin,
):
    """Builder for spherical wall loss strategies.

    Validates wall eddy diffusivity, chamber radius, and distribution type
    before constructing :class:`SphericalWallLossStrategy`.

    Attributes:
        wall_eddy_diffusivity: Wall eddy diffusivity in 1/s.
        chamber_radius: Chamber radius in meters.
        distribution_type: Distribution type for the strategy output.
    """

    def __init__(self):
        """Initialize the spherical wall loss builder."""
        BuilderABC.__init__(
            self,
            required_parameters=["wall_eddy_diffusivity", "chamber_radius"],
        )
        BuilderWallEddyDiffusivityMixin.__init__(self)
        BuilderChamberRadiusMixin.__init__(self)
        BuilderDistributionTypeMixin.__init__(self)

    def build(self) -> SphericalWallLossStrategy:
        """Build and return the spherical wall loss strategy.

        Returns:
            SphericalWallLossStrategy: Configured wall loss strategy.

        Raises:
            ValueError: If required parameters are missing or invalid.
        """
        self.pre_build_check()
        wall_eddy_diffusivity = self.wall_eddy_diffusivity
        chamber_radius = self.chamber_radius
        if wall_eddy_diffusivity is None or chamber_radius is None:
            msg = "Required parameters not set."
            raise ValueError(msg)
        return SphericalWallLossStrategy(
            wall_eddy_diffusivity=wall_eddy_diffusivity,
            chamber_radius=chamber_radius,
            distribution_type=self.distribution_type,
            shape_factor=self.shape_factor,
            mobility_diameter=self.mobility_diameter,
        )


class RectangularWallLossBuilder(
    MobilityBuilder,
    SettlingBuilder,
    BuilderWallEddyDiffusivityMixin,
    BuilderChamberDimensionsMixin,
    BuilderDistributionTypeMixin,
):
    """Builder for rectangular wall loss strategies.

    Validates wall eddy diffusivity, chamber dimensions, and distribution type
    before constructing :class:`RectangularWallLossStrategy`.

    Attributes:
        wall_eddy_diffusivity: Wall eddy diffusivity in 1/s.
        chamber_dimensions: Tuple of (length, width, height) in meters.
        distribution_type: Distribution type for the strategy output.
    """

    def __init__(self):
        """Initialize the rectangular wall loss builder."""
        BuilderABC.__init__(
            self,
            required_parameters=[
                "wall_eddy_diffusivity",
                "chamber_dimensions",
            ],
        )
        BuilderWallEddyDiffusivityMixin.__init__(self)
        BuilderChamberDimensionsMixin.__init__(self)
        BuilderDistributionTypeMixin.__init__(self)

    def build(self) -> RectangularWallLossStrategy:
        """Build and return the rectangular wall loss strategy.

        Returns:
            RectangularWallLossStrategy: Configured wall loss strategy.

        Raises:
            ValueError: If required parameters are missing or invalid.
        """
        self.pre_build_check()
        wall_eddy_diffusivity = self.wall_eddy_diffusivity
        chamber_dimensions = self.chamber_dimensions
        if wall_eddy_diffusivity is None or chamber_dimensions is None:
            msg = "Required parameters not set."
            raise ValueError(msg)
        return RectangularWallLossStrategy(
            wall_eddy_diffusivity=wall_eddy_diffusivity,
            chamber_dimensions=chamber_dimensions,
            distribution_type=self.distribution_type,
            shape_factor=self.shape_factor,
            mobility_diameter=self.mobility_diameter,
        )


class ChargedWallLossBuilder(
    SettlingBuilder,
    BuilderWallEddyDiffusivityMixin,
    BuilderDistributionTypeMixin,
    BuilderChamberRadiusMixin,
    BuilderChamberDimensionsMixin,
    BuilderWallPotentialMixin,
    BuilderWallElectricFieldMixin,
):
    """Builder for charged wall loss strategies.

    Configures image-charge-enhanced wall loss with optional
    electric-field drift for spherical or rectangular chambers.
    Requires geometry plus the matching size parameter. Zero wall potential
    still allows charge-driven enhancement.
    """

    def __init__(self):
        """Initialize the charged wall loss builder."""
        BuilderABC.__init__(
            self,
            required_parameters=["wall_eddy_diffusivity", "chamber_geometry"],
        )
        BuilderWallEddyDiffusivityMixin.__init__(self)
        BuilderDistributionTypeMixin.__init__(self)
        BuilderChamberRadiusMixin.__init__(self)
        BuilderChamberDimensionsMixin.__init__(self)
        BuilderWallPotentialMixin.__init__(self)
        BuilderWallElectricFieldMixin.__init__(self)
        self.chamber_geometry: Optional[str] = None

    def set_chamber_geometry(self, chamber_geometry: str):
        """Set chamber geometry.

        Args:
            chamber_geometry: ``"spherical"`` or ``"rectangular"``.

        Returns:
            result (ChargedWallLossBuilder): This instance for method chaining.

        Raises:
            ValueError: If ``chamber_geometry`` is not supported.
        """
        normalized = chamber_geometry.lower()
        if normalized not in {"spherical", "rectangular"}:
            raise ValueError(
                "chamber_geometry must be 'spherical' or 'rectangular'."
            )
        self.chamber_geometry = normalized
        return self

    def check_keys(self, parameters: dict) -> None:
        """Check charged geometry, field and optional settling settings."""
        required = {"wall_eddy_diffusivity", "chamber_geometry"}
        optional = {
            "chamber_radius",
            "chamber_dimensions",
            "wall_potential",
            "wall_electric_field",
            "distribution_type",
        }
        valid = (
            required
            | optional
            | {"shape_factor"}
            | {f"{key}_units" for key in optional | required}
        )
        if missing := [key for key in required if key not in parameters]:
            raise ValueError(
                f"Missing required parameter(s): {', '.join(sorted(missing))}"
            )
        if invalid := [key for key in parameters if key not in valid]:
            raise ValueError(
                f"Trying to set an invalid parameter(s) '{invalid}'."
            )

    def set_parameters(self, parameters: dict):
        """Set required and optional parameters from mapping.

        Args:
            parameters: Mapping containing required ``wall_eddy_diffusivity``
                and ``chamber_geometry`` plus optional geometry size,
                ``wall_potential``, and ``wall_electric_field`` entries with
                optional ``*_units`` keys.

        Returns:
            result (ChargedWallLossBuilder): This instance for method chaining.

        Raises:
            ValueError: If required keys are missing or unexpected keys are
                provided.
        """
        self.check_keys(parameters)
        self.set_wall_eddy_diffusivity(
            parameters["wall_eddy_diffusivity"],
            parameters.get("wall_eddy_diffusivity_units", "1/s"),
        )
        self.set_chamber_geometry(parameters["chamber_geometry"])
        if "chamber_radius" in parameters:
            self.set_chamber_radius(
                parameters["chamber_radius"],
                parameters.get("chamber_radius_units", "m"),
            )
        if "chamber_dimensions" in parameters:
            self.set_chamber_dimensions(
                parameters["chamber_dimensions"],
                parameters.get("chamber_dimensions_units", "m"),
            )
        if "wall_potential" in parameters:
            self.set_wall_potential(
                parameters["wall_potential"],
                parameters.get("wall_potential_units", "V"),
            )
        if "wall_electric_field" in parameters:
            self.set_wall_electric_field(
                parameters["wall_electric_field"],
                parameters.get("wall_electric_field_units", "V/m"),
            )
        if "shape_factor" in parameters:
            self.set_shape_factor(parameters["shape_factor"])
        if "distribution_type" in parameters:
            self.set_distribution_type(parameters["distribution_type"])
        return self

    def build(self) -> ChargedWallLossStrategy:
        """Build and return a charged wall loss strategy.

        Returns:
            ChargedWallLossStrategy: Charged strategy with geometry-specific
                sizing and electrostatic settings.

        Raises:
            ValueError: If geometry is unset, matching size parameters are
                missing, or required values are not provided.
        """
        self.pre_build_check()
        if self.wall_eddy_diffusivity is None:
            raise ValueError("wall_eddy_diffusivity must be set before build")
        wall_eddy_diffusivity = float(self.wall_eddy_diffusivity)
        if self.chamber_geometry == "spherical":
            if self.chamber_radius is None:
                raise ValueError("chamber_radius must be set for spherical")
            return ChargedWallLossStrategy(
                wall_eddy_diffusivity=wall_eddy_diffusivity,
                chamber_geometry=self.chamber_geometry,
                chamber_radius=self.chamber_radius,
                wall_potential=self.wall_potential,
                wall_electric_field=self.wall_electric_field,
                distribution_type=self.distribution_type,
                shape_factor=self.shape_factor,
            )
        if self.chamber_geometry == "rectangular":
            if self.chamber_dimensions is None:
                raise ValueError(
                    "chamber_dimensions must be set for rectangular geometry"
                )
            return ChargedWallLossStrategy(
                wall_eddy_diffusivity=wall_eddy_diffusivity,
                chamber_geometry=self.chamber_geometry,
                chamber_dimensions=self.chamber_dimensions,
                wall_potential=self.wall_potential,
                wall_electric_field=self.wall_electric_field,
                distribution_type=self.distribution_type,
                shape_factor=self.shape_factor,
            )
        raise ValueError("chamber_geometry must be set before build()")


class CylindricalWallLossBuilder(
    MobilityBuilder,
    SettlingBuilder,
    BuilderWallEddyDiffusivityMixin,
    BuilderChamberRadiusMixin,
    BuilderDistributionTypeMixin,
):
    """Build an upright cylindrical wall-loss strategy using SI lengths."""

    def __init__(self) -> None:
        """Initialize the required wall-mixing and geometry inputs."""
        BuilderABC.__init__(
            self,
            required_parameters=[
                "wall_eddy_diffusivity",
                "chamber_radius",
                "chamber_height",
            ],
        )
        BuilderWallEddyDiffusivityMixin.__init__(self)
        BuilderChamberRadiusMixin.__init__(self)
        BuilderDistributionTypeMixin.__init__(self)
        self.chamber_height: float | None = None

    @validate_inputs({"chamber_height": "positive"})
    def set_chamber_height(
        self, chamber_height: float, chamber_height_units: str = "m"
    ) -> "CylindricalWallLossBuilder":
        """Set the vertical chamber height, stored in meters."""
        if chamber_height_units in {"cm", "centimeter", "centimeters"}:
            chamber_height *= 0.01
        elif chamber_height_units not in {"m", "meter", "meters"}:
            chamber_height = float(
                get_unit_conversion(chamber_height_units, "m", chamber_height)
            )
        self.chamber_height = chamber_height
        return self

    def build(self) -> CylindricalWallLossStrategy:
        """Return the configured neutral cylindrical strategy."""
        self.pre_build_check()
        if (
            self.wall_eddy_diffusivity is None
            or self.chamber_radius is None
            or self.chamber_height is None
        ):
            raise ValueError("Required parameters not set.")
        return CylindricalWallLossStrategy(
            self.wall_eddy_diffusivity,
            self.chamber_radius,
            self.chamber_height,
            self.distribution_type,
            shape_factor=self.shape_factor,
            mobility_diameter=self.mobility_diameter,
        )


class _CoupledFieldBuilder(BuilderABC):
    """Add a signed horizontal field to a geometry builder."""

    def __init__(self) -> None:
        """Require an explicit axis and field alongside chamber geometry."""
        super().__init__()
        self.required_parameters.extend(["field_axis", "wall_electric_field"])
        self.field_axis: str | None = None
        self.wall_electric_field: float | None = None

    def check_keys(self, parameters: dict) -> None:
        """Reject neutral mobility before any field or geometry setter runs."""
        if "mobility_diameter" in parameters:
            raise ValueError("coupled walls do not support mobility_diameter")
        super().check_keys(parameters)

    def set_mobility_diameter(
        self, mobility_diameter: MassMobility | None
    ) -> Self:
        """Reject a neutral transport law on an electric film."""
        raise ValueError("coupled walls do not support mobility_diameter")

    def set_field_axis(self, field_axis: str) -> Self:
        """Select the direction of the uniform field.

        Args:
            field_axis: "x" or "y", along length or width in a box.

        Returns:
            This builder with the horizontal axis set.

        Raises:
            ValueError: If the axis is unsupported.
        """
        if not isinstance(field_axis, str) or field_axis not in ("x", "y"):
            raise ValueError("field_axis must be 'x' or 'y'")
        self.field_axis = field_axis
        return self

    def set_wall_electric_field(
        self, wall_electric_field: float, wall_electric_field_units: str = "V/m"
    ) -> Self:
        """Store the signed field along the selected axis in V/m.

        Args:
            wall_electric_field: Finite scalar, positive along the chosen axis.
            wall_electric_field_units: Electric field units convertible to V/m.

        Returns:
            This builder with the converted field.

        Raises:
            ValueError: If the field is nonfinite or not a real scalar.
        """
        _native._scalar(wall_electric_field, "wall_electric_field")
        if wall_electric_field_units == "V/m":
            self.wall_electric_field = float(wall_electric_field)
        else:
            self.wall_electric_field = float(
                get_unit_conversion(
                    wall_electric_field_units, "V/m", wall_electric_field
                )
            )
        return self


class CoupledRectangularWallLossBuilder(
    _CoupledFieldBuilder, RectangularWallLossBuilder
):
    """Configure rectangular wall loss in a uniform horizontal field.

    Set length, width and height [m], the near-wall eddy
    coefficient [s⁻¹], a horizontal field axis and a signed field [V/m].
    """

    def build(self) -> CoupledRectangularWallLossStrategy:
        """Build the rectangular strategy with the configured field.

        Raises:
            ValueError: If a required setting is missing or invalid.
        """
        self.pre_build_check()
        if (
            self.wall_eddy_diffusivity is None
            or self.chamber_dimensions is None
            or self.field_axis is None
            or self.wall_electric_field is None
        ):
            raise ValueError("Required parameters not set.")
        return CoupledRectangularWallLossStrategy(
            self.wall_eddy_diffusivity,
            self.chamber_dimensions,
            field_axis=self.field_axis,
            wall_electric_field=self.wall_electric_field,
            distribution_type=self.distribution_type,
            shape_factor=self.shape_factor,
        )


class CoupledSphericalWallLossBuilder(
    _CoupledFieldBuilder, SphericalWallLossBuilder
):
    """Configure spherical wall loss in a uniform horizontal field.

    Set the chamber radius [m], the near-wall eddy
    coefficient [s⁻¹], a horizontal field axis and a signed field [V/m].
    """

    def build(self) -> CoupledSphericalWallLossStrategy:
        """Build the spherical strategy with the configured field.

        Raises:
            ValueError: If a required setting is missing or invalid.
        """
        self.pre_build_check()
        if (
            self.wall_eddy_diffusivity is None
            or self.chamber_radius is None
            or self.field_axis is None
            or self.wall_electric_field is None
        ):
            raise ValueError("Required parameters not set.")
        return CoupledSphericalWallLossStrategy(
            self.wall_eddy_diffusivity,
            self.chamber_radius,
            field_axis=self.field_axis,
            wall_electric_field=self.wall_electric_field,
            distribution_type=self.distribution_type,
            shape_factor=self.shape_factor,
        )


class CoupledCylindricalWallLossBuilder(
    _CoupledFieldBuilder, CylindricalWallLossBuilder
):
    """Configure cylindrical wall loss in a uniform horizontal field.

    Set the chamber radius and height [m], the near-wall eddy
    coefficient [s⁻¹], a horizontal field axis and a signed field [V/m].
    """

    def build(self) -> CoupledCylindricalWallLossStrategy:
        """Build the cylindrical strategy with the configured field.

        Raises:
            ValueError: If a required setting is missing or invalid.
        """
        self.pre_build_check()
        if (
            self.wall_eddy_diffusivity is None
            or self.chamber_radius is None
            or self.chamber_height is None
            or self.field_axis is None
            or self.wall_electric_field is None
        ):
            raise ValueError("Required parameters not set.")
        return CoupledCylindricalWallLossStrategy(
            self.wall_eddy_diffusivity,
            self.chamber_radius,
            self.chamber_height,
            field_axis=self.field_axis,
            wall_electric_field=self.wall_electric_field,
            distribution_type=self.distribution_type,
            shape_factor=self.shape_factor,
        )
