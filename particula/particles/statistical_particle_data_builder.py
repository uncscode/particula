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
        """Retain fitted box states in the supplied physical box order."""
        self._boxes = tuple(boxes)
        return self

    def set_species(self, species: Sequence[str]) -> Self:
        """Set the ordered dry material names shared by all boxes."""
        self._species = tuple(species)
        return self

    def set_volume(self, volume, units: str = "m^3") -> Self:
        """Set represented air volume, scalar or one value per box."""
        self._volume = np.asarray(volume, dtype=float) * get_unit_conversion(
            units, "m^3"
        )
        return self

    def set_capacity(self, core: int, buffer: int = 384) -> Self:
        """Set the available core and buffer row counts per box."""
        self._capacity = core
        self._buffer_capacity = buffer
        return self

    def build(self) -> StatisticalParticleData:
        """Validate and bind the supplied boxes and own a copy of volume."""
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
