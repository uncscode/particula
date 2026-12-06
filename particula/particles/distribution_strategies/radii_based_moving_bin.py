"""Radii-based moving bin strategy."""

import logging
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from .base import DistributionStrategy

logger = logging.getLogger("particula")


class RadiiBasedMovingBin(DistributionStrategy):
    """Strategy for particles represented by their radius distribution.

    Calculates particle mass, radius, and total mass based on particle
    radius, number concentration, and density. This moving-bin approach
    recalculates radii when mass is added.

    Methods:
    - get_name : Return the type of the distribution strategy.
    - get_species_mass : Calculate the mass per species.
    - get_mass : Calculate the mass of the particles or bin.
    - get_total_mass : Calculate the total mass of particles.
    - get_radius : Calculate the radius of particles.
    - add_mass : Add mass to the particle distribution.
    - add_concentration : Add concentration to the distribution.
    """

    def get_species_mass(
        self, distribution: NDArray[np.float64], density: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Calculate the mass per species from radius and density.

        Returns:
            Mass per species array.
        """
        volumes = 4 / 3 * np.pi * distribution**3
        return volumes * density

    def get_radius(
        self, distribution: NDArray[np.float64], density: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Return particle radius from the distribution.

        Returns:
            Particle radius in meters.
        """
        return distribution

    def add_mass(
        self,
        distribution: NDArray[np.float64],
        concentration: NDArray[np.float64],
        density: NDArray[np.float64],
        added_mass: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Add mass to the particle distribution and update radii.

        Returns:
            Updated distribution (radii) and concentration arrays.
        """
        mass_per_particle = np.divide(
            added_mass,
            concentration,
            out=np.zeros_like(distribution, dtype=np.float64),
            where=concentration > 0,
        )
        initial_volumes = (4 / 3) * np.pi * np.power(distribution, 3)
        new_volumes = initial_volumes + mass_per_particle / density
        # Clamp volumes to a small positive floor so that
        # evaporation cannot produce negative volumes (and NaN
        # radii).  The floor is the volume of a 1-fm-radius
        # sphere, effectively zero for any physical particle.
        min_volume = (4 / 3) * np.pi * (1e-15) ** 3
        new_volumes = np.maximum(new_volumes, min_volume)
        new_radii = np.power(3 * new_volumes / (4 * np.pi), 1 / 3)
        return new_radii, concentration

    def add_concentration(
        self,
        distribution: NDArray[np.float64],
        concentration: NDArray[np.float64],
        added_distribution: NDArray[np.float64],
        added_concentration: NDArray[np.float64],
        charge: Optional[NDArray[np.float64]] = None,
        added_charge: Optional[NDArray[np.float64]] = None,
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        Optional[NDArray[np.float64]],
    ]:
        """Add concentration to the distribution with optional charge.

        Charge is updated using concentration-weighted averaging when both
        ``charge`` and ``added_charge`` are supplied. If ``charge`` is ``None``
        it is returned as ``None``. When ``added_charge`` is ``None`` the
        existing charge is preserved. Empty bins fall back to ``added_charge``
        to avoid divide-by-zero.

        Returns:
            Updated distribution, concentration, and charge arrays.
        """
        if (distribution.shape != added_distribution.shape) or (
            not np.allclose(distribution, added_distribution, rtol=1e-6)
        ):
            message = (
                "When adding concentration to RadiiBasedMovingBin, "
                "distribution and added distribution should match."
            )
            logger.error(message)
            raise ValueError(message)
        if concentration.shape != added_concentration.shape:
            message = (
                "When adding concentration to RadiiBasedMovingBin, the arrays "
                "should have the same shape."
            )
            logger.error(message)
            raise ValueError(message)

        original_concentration = concentration.copy()
        concentration += added_concentration

        if charge is None:
            return distribution, concentration, None

        # Handle scalar charge (e.g., charge=0) by converting to array
        if not isinstance(charge, np.ndarray):
            charge = np.full_like(
                original_concentration, charge, dtype=np.float64
            )

        if charge.shape != original_concentration.shape:
            message = (
                "When adding concentration with charge, charge must match "
                "concentration shape."
            )
            logger.error(message)
            raise ValueError(message)

        if added_charge is None:
            return distribution, concentration, charge

        if added_charge.shape != added_concentration.shape:
            message = (
                "When adding concentration with charge, added_charge must "
                "match added_concentration shape."
            )
            logger.error(message)
            raise ValueError(message)

        total_concentration = original_concentration + added_concentration
        numerator = (
            charge * original_concentration + added_charge * added_concentration
        )
        # Weighted average with zero-bin fallback to added_charge to avoid NaN.
        updated_charge = np.divide(
            numerator,
            total_concentration,
            out=np.zeros_like(total_concentration, dtype=np.float64),
            where=total_concentration != 0,
        )
        updated_charge = np.where(
            total_concentration == 0, added_charge, updated_charge
        )
        return distribution, concentration, updated_charge

    def collide_pairs(  # pylint: disable=too-many-positional-arguments
        self,
        distribution: NDArray[np.float64],
        concentration: NDArray[np.float64],
        density: NDArray[np.float64],
        indices: NDArray[np.int64],
        charge: Optional[NDArray[np.float64]] = None,
    ) -> tuple[
        NDArray[np.float64], NDArray[np.float64], Optional[NDArray[np.float64]]
    ]:
        """Collide particle pairs (not implemented for this strategy).

        This method is not implemented for RadiiBasedMovingBin because particle
        pair collisions are not physically valid for bin-based strategies
        where particles are represented by fixed radius bins with
        concentrations.

        Args:
            distribution: The radius distribution array.
            concentration: The concentration array.
            density: The density array.
            indices: Collision pair indices array of shape (K, 2).
            charge: Optional charge array (unused in this strategy).

        Raises:
            NotImplementedError: Always raised as method is not applicable.
        """
        message = "Colliding pairs in RadiiBasedMovingBin not physically valid"
        logger.warning(message)
        raise NotImplementedError(message)
