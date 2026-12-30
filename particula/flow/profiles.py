"""Hydrostatic air in the VOCALS kinematic cloud benchmark.

Constants reproduce libcloudph++ revision 37967bce, including its molar
masses. See Arabas et al. (2015), https://doi.org/10.5194/gmd-8-1677-2015.
"""

from dataclasses import dataclass

import numpy as np

from particula.flow._citations import observe, vocals_profile

# The reference implements its own CODATA-2010 and moist-air constants.
_RD = 8.3144621 / 0.02897
_RV = 8.3144621 / 0.018
_CP_D = 1005.0
_G = 9.81
_P_REF = 100_000.0


@dataclass(frozen=True)
class VocalsProfile:
    """Hydrostatic atmosphere at constant standard potential temperature.

    Attributes:
        potential_temperature: Standard potential temperature (K).
        surface_pressure: Total pressure at z=0 (Pa).
        vapor_mixing_ratio: Water vapor mass per kg dry air (kg/kg).
    """

    potential_temperature: float = 289.0
    surface_pressure: float = 101_500.0
    vapor_mixing_ratio: float = 0.0075

    def __post_init__(self):
        """Validate reference temperature, pressure, and vapor mixing ratio."""
        if (
            not np.isfinite(
                (
                    self.potential_temperature,
                    self.surface_pressure,
                    self.vapor_mixing_ratio,
                )
            ).all()
            or min(self.potential_temperature, self.surface_pressure) <= 0
            or self.vapor_mixing_ratio < 0
        ):
            raise ValueError("invalid hydrostatic reference atmosphere")

    @property
    def _surface_temperature(self):
        return self.potential_temperature * (
            self.surface_pressure / _P_REF
        ) ** (_RD / _CP_D)

    @property
    def _lapse(self):
        # Standard theta uses total pressure but the dry Exner exponent.
        vapor = self.vapor_mixing_ratio
        return _G * (_RD / _CP_D) * (1 + vapor) / (_RD + vapor * _RV)

    def _temperature(self, z):
        z = np.asarray(z, dtype=np.float64)
        temperature = self._surface_temperature - self._lapse * z
        if not np.isfinite(z).all() or (temperature <= 0).any():
            raise ValueError("require finite heights with positive temperature")
        return temperature

    @observe(vocals_profile)
    def sample(self, z):
        """Return T (K), total p (Pa), and vapor (kg/kg dry air) at z (m).

        Outputs have the shape of the supplied geometric height. Heights
        must be finite and give positive absolute temperature.
        """
        temperature = self._temperature(z)
        pressure = _P_REF * (temperature / self.potential_temperature) ** (
            _CP_D / _RD
        )
        return (
            temperature,
            pressure,
            np.full_like(temperature, self.vapor_mixing_ratio),
        )

    @observe(vocals_profile)
    def density(self, z):
        """Return reference dry-air density (kg/m³) at heights z (m)."""
        temperature, pressure, vapor = self.sample(z)
        return pressure / ((_RD + _RV * vapor) * temperature)

    @observe(vocals_profile)
    def column_mass(self, bottom, top):
        """Return integrated dry-air mass per area (kg/m²) between heights (m).

        Bottom and top broadcast to the result shape. Hydrostatic pressure
        difference gives the total air mass, divided by one plus vapor mixing
        ratio to recover dry mass. Coincident bounds have zero mass.
        """
        bottom, top = np.broadcast_arrays(
            np.asarray(bottom, dtype=np.float64),
            np.asarray(top, dtype=np.float64),
        )
        if (top < bottom).any():
            raise ValueError("column top must be at or above bottom")
        t0, p0, _ = self.sample(bottom)
        self._temperature(top)
        # Use expm1 so that a thin cell retains pressure-difference accuracy.
        log_ratio = (_CP_D / _RD) * np.log1p(-self._lapse * (top - bottom) / t0)
        return -p0 * np.expm1(log_ratio) / (_G * (1 + self.vapor_mixing_ratio))
