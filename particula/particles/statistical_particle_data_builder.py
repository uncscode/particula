"""Build a native statistical population from independently fitted boxes."""

from collections.abc import Sequence
from typing import Self

import numpy as np

from particula.particles.statistical_particle_data import (
    StatisticalParticleBox,
    StatisticalParticleData,
)
from particula.util.convert_units import get_unit_conversion


class StatisticalParticleDataBuilder:
    """Assemble fitted boxes with a common dry-material registry."""

    def __init__(self) -> None:
        """Start with 512 core and 384 buffer rows per box."""
        self._boxes: tuple[StatisticalParticleBox, ...] = ()
        self._species: tuple[str, ...] = ()
        self._volume: np.ndarray | None = None
        self._capacity = 512
        self._buffer_capacity = 384

    def set_boxes(self, boxes: Sequence[StatisticalParticleBox]) -> Self:
        """Retain fitted box objects in physical box order.

        Args:
            boxes: Sequence of fitted boxes sharing ordered materials and
                densities.

        Returns:
            This builder for chaining.
        """
        self._boxes = tuple(boxes)
        return self

    def set_species(self, species: Sequence[str]) -> Self:
        """Bind names to the dry material columns of every box.

        Args:
            species: Dry material names in fitted column order; water is stored
                separately.

        Returns:
            This builder for chaining.
        """
        self._species = tuple(species)
        return self

    def set_volume(self, volume, units: str = "m^3") -> Self:
        """Convert the represented air volume to cubic metres.

        Args:
            volume: Scalar or per-box represented air volume in the supplied
                units.
            units: Volume unit recognized by the unit converter; defaults to
                m³.

        Returns:
            This builder for chaining. Scalar volume is broadcast when
            building.

        Raises:
            ImportError: A unit other than ``m^3`` requires optional Pint.
        """
        values = np.array(volume, dtype=float, copy=True)
        if units != "m^3":
            values *= get_unit_conversion(units, "m^3")
        self._volume = values
        return self

    def set_capacity(self, core: int, buffer: int = 384) -> Self:
        """Set separate row budgets for the core population and the buffer.

        Args:
            core: Maximum number of core statistical rows per box.
            buffer: Maximum number of buffered rows per box.

        Returns:
            This builder for chaining.
        """
        self._capacity = core
        self._buffer_capacity = buffer
        return self

    def build(self) -> StatisticalParticleData:
        """Assemble and validate the CPU statistical population.

        Returns:
            Population retaining the supplied boxes by identity and owning its
            volume array.

        Raises:
            ValueError: Volume is missing or the constructed representation
                fails validation.
        """
        if self._volume is None:
            raise ValueError("provide represented air volume")
        volume = self._volume
        if volume.ndim == 0:
            volume = np.full(len(self._boxes), volume)
        return StatisticalParticleData(
            self._boxes,
            self._species,
            volume.copy(),
            self._capacity,
            self._buffer_capacity,
        )
