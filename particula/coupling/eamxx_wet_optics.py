"""Band-integrated wet spherical aerosol optics on the periodic fixture."""

from pathlib import Path

import numpy as np

from particula.coupling.eamxx import BandOptics
from particula.optics.state import mix_refractive_index


class WetBandOptics(BandOptics):
    """Interpolate cross sections in radius and liquid volume fraction."""

    def __init__(self, input_dir):
        """Load the tabulated water index once per exchange instance."""
        super().__init__(input_dir)
        self.cache = {}
        self.water = np.loadtxt(
            Path(__file__).with_name("data") / "segelstein-nk.txt"
        ).T

    def material(self, wavelength, fraction):
        """Interpolate Segelstein n and k at vacuum wavelengths in metres."""
        microns = wavelength * 1e6
        wave, n, k = self.water
        if np.any((microns < wave[0]) | (microns > wave[-1])):
            raise ValueError("wavelength outside liquid-water measurements")
        water = np.interp(microns, wave, n) + 1j * np.interp(microns, wave, k)
        indices = np.stack((np.full_like(water, 1.5 + 0.02j), water), axis=-1)
        return mix_refractive_index(indices, [1 - fraction, fraction])

    def fraction_tables(self, index):
        """One of 21 liquid volume fractions, from zero to pure water."""
        if index == 0:
            return self.tables
        if index not in self.cache:
            self.cache[index] = self.band_tables(
                lambda wave: self.material(wave, index / 20)
            )
        return self.cache[index]

    def wet_properties(self, radius, column_number, fraction):
        """Return SW extinction, albedo, asymmetry and LW absorption."""
        if np.any((fraction < 0) | (fraction > 1)) or np.any(
            (radius < self.radius[0]) | (radius > self.radius[-1])
        ):
            raise ValueError("wet state outside optical table")
        level = np.minimum((20 * fraction).astype(int), 19)
        wr = np.clip(
            np.searchsorted(self.radius, radius), 1, len(self.radius) - 1
        )
        fr = (radius - self.radius[wr - 1]) / (
            self.radius[wr] - self.radius[wr - 1]
        )
        arrays = [np.zeros((len(radius), n)) for n in (14, 14, 14, 16)]
        for delta in (0, 1):
            wf = abs(1 - delta - (20 * fraction - level))
            for index in np.unique(level[wf > 0] + delta):
                mask = (level + delta == index) & (wf > 0)
                j = wr[mask]
                for out, tbl in zip(
                    arrays, self.fraction_tables(int(index)), strict=True
                ):
                    cross = tbl[j - 1] + (tbl[j] - tbl[j - 1]) * fr[mask, None]
                    out[mask] += (
                        cross * (wf[mask] * column_number[mask])[:, None]
                    )
        ext, sca, first, absorb = arrays
        asym = np.divide(first, sca, out=np.zeros_like(first), where=sca > 0)
        ssa = np.divide(sca, ext, out=np.ones_like(sca), where=ext > 0)
        return [x[..., None] for x in (ext, ssa, asym, absorb)]
