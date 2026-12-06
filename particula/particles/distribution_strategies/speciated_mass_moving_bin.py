"""Speciated mass moving bin strategy."""

import logging
from typing import Optional

import numpy as np
from numpy.typing import NDArray

from .base import DistributionStrategy

logger = logging.getLogger("particula")


class SpeciatedMassMovingBin(DistributionStrategy):
    """Strategy for particles with speciated mass distribution.

    Each particle may contain multiple species, each with a unique
    density. This strategy calculates mass, radius, and total mass from
    the species-level masses and overall particle concentrations.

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
        """Calculate the mass per species for each bin.

        Returns:
            Mass per species array.
        """
        return distribution

    def get_radius(
        self, distribution: NDArray[np.float64], density: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Calculate particle radius from multi-species mass and density.

        Returns:
            Particle radius in meters.
        """
        # Handle both 1D (multiple bins with single species) and 2D (multiple
        # bins with multiple species) distributions
        if distribution.ndim == 1:
            # Multiple bins with single species - each element is a separate bin
            volumes = np.asarray(distribution / density)
        else:
            # Multiple bins with multiple species - sum across species (axis=1)
            volumes = np.sum(distribution / density, axis=1)
        return (3 * volumes / (4 * np.pi)) ** (1 / 3)

    def add_mass(
        self,
        distribution: NDArray[np.float64],
        concentration: NDArray[np.float64],
        density: NDArray[np.float64],
        added_mass: NDArray[np.float64],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Add mass to the particle distribution per species.

        Returns:
            Updated distribution and concentration arrays.
        """
        if distribution.ndim == 2:
            concentration_expand = concentration[:, np.newaxis]
        else:
            concentration_expand = concentration
        mass_per_particle = np.divide(
            added_mass,
            concentration_expand,
            out=np.zeros_like(distribution, dtype=np.float64),
            where=concentration_expand > 0,
        )
        new_distribution = np.maximum(distribution + mass_per_particle, 0)
        return new_distribution, concentration

    def add_concentration(  # pylint: disable=R0801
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
        to avoid divide-by-zero. Distribution mismatches on shape or value
        raise ``ValueError`` to mirror sibling strategies.

        Returns:
            Updated distribution, concentration, and charge arrays.
        """
        if (distribution.shape != added_distribution.shape) or (
            not np.allclose(distribution, added_distribution, rtol=1e-6)
        ):
            message = (
                "When adding concentration to SpeciatedMassMovingBin, "
                "distribution and added distribution should match."
            )
            logger.error(message)
            raise ValueError(message)
        if concentration.shape != added_concentration.shape:
            message = (
                "When adding concentration to SpeciatedMassMovingBin, "
                "arrays should have the same shape."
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

        This method is not implemented for SpeciatedMassMovingBin because
        particle pair collisions are not physically valid for bin-based
        strategies where particles are represented by fixed mass bins with
        concentrations.

        Args:
            distribution: The speciated mass distribution array.
            concentration: The concentration array.
            density: The density array.
            indices: Collision pair indices array of shape (K, 2).
            charge: Optional charge array (unused in this strategy).

        Raises:
            NotImplementedError: Always raised as method is not applicable.
        """
        message = (
            "Colliding pairs in SpeciatedMassMovingBin not physically valid"
        )
        logger.warning(message)
        raise NotImplementedError(message)
