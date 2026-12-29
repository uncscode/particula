"""Mass–mobility relations for neutral wall loss and Brownian encounters."""

from dataclasses import dataclass
from numbers import Real
from typing import Self

import numpy as np
from numpy.typing import NDArray

from particula.abc_builder import BuilderABC


@dataclass(frozen=True)
class MassMobility:
    """Specify a power law for one population of aggregates.

    The relation m/m₀ = (Dₘ/D₀)ˣ uses total mass per particle, including
    coatings. Supply a calibration valid over the simulated mass range.
    A single measurement fixes the scale but cannot determine x.

    Attributes:
        reference_mass: Positive mass m₀ of one particle [kg].
        reference_diameter: Positive mobility diameter D₀ at m₀ [m].
        exponent: Positive mass–mobility exponent x [dimensionless].

    References:
        Song et al. (2022), Table 2, doi:10.5194/amt-15-3513-2022.
    """

    reference_mass: float
    reference_diameter: float
    exponent: float

    def __post_init__(self) -> None:
        """Store finite positive real scalars for reproducible CPU restart."""
        for name in ("reference_mass", "reference_diameter", "exponent"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Real)
                or not 0 < float(value) < np.inf
            ):
                raise ValueError(f"{name} must be a finite positive scalar")
            object.__setattr__(self, name, float(value))

    def radius(self, mass: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return mobility radii [m] for positive particle masses [kg].

        Args:
            mass: Total mass per material row, without count weighting.

        Raises:
            ValueError: If the mass or computed radius is invalid.
        """
        values = np.asarray(mass)
        if (
            values.dtype.kind not in "iuf"
            or np.ma.is_masked(mass)
            or not np.all(np.isfinite(values) & (values > 0))
        ):
            raise ValueError("particle mass must be finite and positive")
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            radius = (self.reference_diameter / 2) * np.power(
                np.asarray(values, dtype=np.float64) / self.reference_mass,
                1 / self.exponent,
            )
        if not np.all(np.isfinite(radius) & (radius > 0)):
            raise ValueError("mobility radius must be finite and positive")
        return radius


def _validate_relation(value: MassMobility | None) -> None:
    """Require an immutable, checkpointable calibration."""
    if value is not None and type(value) is not MassMobility:
        raise TypeError("mobility_diameter must be a MassMobility relation")


class MobilityStrategy:
    """Keep the optional relation out of legacy CPU checkpoint identities."""

    _mobility_diameter: MassMobility | None = None

    def _set_mobility(self, relation: MassMobility | None) -> None:
        _validate_relation(relation)
        if relation is not None:
            self._mobility_diameter = relation

    @property
    def mobility_diameter(self) -> MassMobility | None:
        """Return the calibration, or None for volume-equivalent spheres."""
        return self._mobility_diameter


class MobilityBuilder(BuilderABC):
    """Accept an optional mass–mobility relation alongside required keys."""

    mobility_diameter: MassMobility | None = None

    def set_mobility_diameter(
        self, mobility_diameter: MassMobility | None
    ) -> Self:
        """Set the calibration or restore volume-equivalent transport."""
        _validate_relation(mobility_diameter)
        self.mobility_diameter = mobility_diameter
        return self

    def check_keys(self, parameters: dict) -> None:
        """Allow the optional relation alongside required parameters."""
        settings = parameters.copy()
        settings.pop("mobility_diameter", None)
        super().check_keys(settings)

    def set_parameters(self, parameters: dict) -> Self:
        """Read the relation and required process parameters."""
        relation = parameters.get("mobility_diameter", self.mobility_diameter)
        _validate_relation(relation)
        super().set_parameters(parameters)
        return self.set_mobility_diameter(relation)
