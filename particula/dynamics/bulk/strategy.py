"""Detached CPU tendencies and finite transfers for warm-cloud moments.

The collection law and pinned WRF v4.6.1 map follow module_mp_kessler.F,
lines 205–212. See particula.dynamics.bulk.kessler for equations, source
revision and precision limits. Forward Euler is a sensitivity calculation.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
from numpy.typing import NDArray

from particula.citations._collection import attempt
from particula.dynamics.bulk.kessler import (
    _time_step_seconds,
    get_kessler_collection_rates,
    get_wrf_kessler_transfer,
)
from particula.particles.bulk_particle_data import BulkLayout, BulkParticleData

_Field = tuple[str, str]
_Vector = NDArray[np.float64]
_Changes = dict[_Field, _Vector]
_CLOUD = ("mass", "cloud")
_RAIN = ("mass", "rain")
_INTEGRATIONS = ("wrf461", "forward_euler")


class BulkMicrophysicsStrategyABC(ABC):
    """Describe a bulk process independently of the owner that applies it.

    The profile identifies the storage layout. Required fields are input
    keys, and writes are the keys of the signed changes a caller can add
    to the state. Active processes name enabled physics even in dry boxes.
    """

    __slots__ = ()
    profile_id: ClassVar[str]
    required_fields: ClassVar[tuple[_Field, ...]]
    writes: ClassVar[tuple[_Field, ...]]
    active_processes: ClassVar[tuple[str, ...]]

    @abstractmethod
    def rate(self, particles: BulkParticleData) -> _Changes:
        """Return detached per-box tendencies in each field's units per s."""

    @abstractmethod
    def transfer(
        self, particles: BulkParticleData, time_step: float
    ) -> _Changes:
        """Return detached increments in field units over time_step seconds."""


def _validate_integration(value: object) -> str:
    if type(value) is not str or value not in _INTEGRATIONS:
        raise ValueError(f"integration must be one of {_INTEGRATIONS}")
    return value


def _collection_rate(qc: _Vector, qr: _Vector) -> _Vector:
    conversion, accretion = get_kessler_collection_rates(qc, qr)
    return conversion + accretion


def _euler_transfer(qc: _Vector, qr: _Vector, time_step: float) -> _Vector:
    """Advance the continuous law once, rejecting an excessive interval."""
    dt = _time_step_seconds(time_step)
    if dt == 0:
        return np.zeros_like(qc)
    # Commit the law's citation only if every box can advance.
    with attempt() as accept, np.errstate(over="raise", under="ignore"):
        rain = _collection_rate(qc, qr) * dt
        if np.any(rain > qc):
            raise ValueError("Euler transfer exceeds available cloud water")
        np.add(qr, rain)  # Require a representable rain update.
        accept()
    return rain


@dataclass(frozen=True, slots=True)
class KesslerStrategy(BulkMicrophysicsStrategyABC):
    """Collect cloud water into rain in independent closed boxes.

    Args:
        integration: "wrf461" (default) for the WRF v4.6.1 finite map or
            "forward_euler" for one explicit step of the continuous law.
            Both reject an overdrawn cloud donor. Coefficients are fixed.

    Supply a kessler1969 BulkParticleData. Each call validates the complete
    state, including geometry, and leaves it unchanged. No number, vapor,
    sedimentation or thermal terms are predicted.
    """

    integration: str = _INTEGRATIONS[0]
    profile_id: ClassVar[str] = "kessler1969"
    required_fields: ClassVar[tuple[_Field, ...]] = (_CLOUD, _RAIN)
    writes: ClassVar[tuple[_Field, ...]] = required_fields
    active_processes: ClassVar[tuple[str, ...]] = (
        "autoconversion",
        "accretion",
    )

    def __post_init__(self) -> None:
        """Reject unsupported or dimensioned integration choices."""
        _validate_integration(self.integration)

    def _water(self, particles: BulkParticleData) -> tuple[_Vector, _Vector]:
        if type(particles) is not BulkParticleData:
            raise TypeError("Expected BulkParticleData")
        if particles.layout != BulkLayout.for_profile(self.profile_id):
            raise ValueError("Expected the kessler1969 layout")
        particles.validate_representation()
        return particles.values[_CLOUD], particles.values[_RAIN]

    def rate(self, particles: BulkParticleData) -> _Changes:
        """Return continuous cloud and rain tendencies in kg/kg dry air/s.

        Both integration choices use the instantaneous law. Each output is
        a new float64 vector of shape (n_boxes,). Overflow raises
        FloatingPointError.
        """
        qc, qr = self._water(particles)
        with attempt() as accept, np.errstate(over="raise"):
            rate = _collection_rate(qc, qr)
            accept()
        return {_CLOUD: -rate, _RAIN: rate}

    def transfer(
        self, particles: BulkParticleData, time_step: float
    ) -> _Changes:
        """Return signed changes in kg/kg dry air, one vector per mass key.

        Use finite nonnegative seconds for all boxes. Zero returns zeros.
        WRF rejects autoconversion above available cloud. Forward Euler
        rejects the full rate times the interval above available cloud.
        Either violation raises ValueError. Overflow raises FloatingPointError.
        """
        qc, qr = self._water(particles)
        if self.integration == "wrf461":
            rain = get_wrf_kessler_transfer(qc, qr, time_step)
        else:
            rain = _euler_transfer(qc, qr, time_step)
        return {_CLOUD: -rain, _RAIN: rain}
