"""Shared CPU process controls for settling at volume-equivalent radii."""

from copy import copy
from typing import Self

import numpy as np

from particula.abc_builder import BuilderABC
from particula.particles.properties.settling_velocity import (
    ShapeFactor,
    _shape_factor,
)


class SettlingShape:
    """Own a fixed drag ratio for each size bin, or one for all particles."""

    distribution_type: str

    def _validate_shape_mode(self) -> None:
        """Recheck mutable distribution controls even for empty populations."""
        if self.distribution_type == "particle_resolved" and isinstance(
            self._shape_factor, np.ndarray
        ):
            raise ValueError("particle_resolved requires a scalar shape_factor")

    @property
    def shape_factor(self) -> ShapeFactor:
        """Return the dimensionless settling drag multiplier."""
        self._validate_shape_mode()
        return self._shape_factor

    @shape_factor.setter
    def shape_factor(self, value: ShapeFactor) -> None:
        factor = _shape_factor(value)
        if getattr(self, "mobility_diameter", None) is not None and np.any(
            np.asarray(factor) != 1
        ):
            raise ValueError("mobility_diameter requires shape_factor=1")
        if isinstance(factor, np.ndarray):
            if self.distribution_type == "particle_resolved":
                raise ValueError(
                    "particle_resolved requires a scalar shape_factor"
                )
            factor = factor.copy()
            factor.flags.writeable = False
        self._shape_factor = factor

    def _select_bins(self, size: int, selected: np.ndarray) -> Self:
        """Apply the material mask to χ without changing process state."""
        factor = self.shape_factor
        if isinstance(factor, float):
            return self
        _shape_factor(factor, bins=size)
        if np.count_nonzero(selected) == size:
            return self
        subset = copy(self)
        subset.shape_factor = factor[selected]
        return subset


class SettlingBuilder(BuilderABC):
    """Accept an optional drag ratio alongside required process settings."""

    shape_factor: ShapeFactor = 1.0

    def set_shape_factor(self, shape_factor: ShapeFactor) -> Self:
        """Set common or per-bin drag relative to equal-volume spheres."""
        self.shape_factor = copy(_shape_factor(shape_factor))
        return self

    def check_keys(self, parameters: dict) -> None:
        """Allow the optional dimensionless setting alongside required keys."""
        settings = parameters.copy()
        settings.pop("shape_factor", None)
        super().check_keys(settings)

    def set_parameters(self, parameters: dict) -> Self:
        """Load the dimensionless shape factor and required settings."""
        factor = _shape_factor(
            parameters.get("shape_factor", self.shape_factor)
        )
        super().set_parameters(parameters)
        self.shape_factor = copy(factor)
        return self
