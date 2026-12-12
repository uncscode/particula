---
description: Retrieve an ACTRIS mobility-size distribution from EBAS, verify the Birkenes II diameter channels and flags, and estimate particle number over the measured diameter range.
---

# Retrieve a mobility-size spectrum from EBAS

At Birkenes II in southern Norway, the largest hourly mean number density in the first hour of 2016 occurred at a mobility diameter of 43 nm. To compare that spectrum with a particle model, keep its dry sampling conditions, diameter grid and concentration convention. Here the differential mobility particle sizer (DMPS) sampled air through a PM10 inlet at ambient humidity. A Nafion dryer then brought the sample below 40% relative humidity. The archive reports particle concentrations per cubic centimeter at 273.15 K and 1013.25 hPa. [Fiebig and Lunder, Birkenes II dataset](https://doi.org/10.48597/55XV-K3VB)

## Find the instrument and verify its original file

Search the ACTRIS catalog with the Birkenes II facility identifier (`9cxe`), instrument name and UTC interval. The public EBAS service delivers the entire matching NetCDF file. A one-hour search can therefore select a multiyear download. Select the intended release by DOI and pin its SHA-256 to require the exact bytes used here. From a Particula development checkout, run `python -m pip install -e ".[ebas]"` to install the optional NetCDF reader. [ACTRIS data services](https://data.actris.eu/services) · [EBAS THREDDS downloads](https://ebas.nilu.no/data-access/otheraccess/thredds/)

```python
from datetime import UTC, datetime

from particula.data.sources import (
    download_ebas, read_ebas_spectrum, search_ebas, verify_download,
)

start = datetime(2016, 1, 1, 0, tzinfo=UTC)
end = datetime(2016, 1, 1, 1, tzinfo=UTC)
records = search_ebas(start, end, facility="9cxe", instrument="NILU_DMPSmodel2_BIR")
doi = "https://doi.org/10.48597/55XV-K3VB"
record, = [item for item in records if item.doi == doi]
digest = "1ee1dad147c71e1125a597174b316b3ac37d00608af1187ea83da1f7b17673b4"
path = download_ebas(record, "data/ebas", expected_sha256=digest)
assert verify_download(path)["sha256"] == digest
```

The download contains 112,303,505 bytes and covers January 2014 through August 2023. Keep the file and its adjacent `.particula-provenance/` directory together for offline verification. Cite the data release by Fiebig, Lunder and colleagues (2024), hosted by EBAS at NILU and licensed under CC BY 4.0. [Original NetCDF](https://thredds.nilu.no/thredds/fileServer/ebas_doi/55/XV/K3/55XV-K3VB.nc) · [Dataset citation](https://doi.org/10.48597/55XV-K3VB)

## Check one hourly spectrum against the NetCDF

Select 00:30 UTC on January 1. It lies inside the first hour’s averaging interval. The 25 channels report the arithmetic mean of the number distribution per unit of base-10 log diameter, written $dN/d\log_{10}D_p$. The NetCDF unit is `1/cm3`. A channel value is a density in log-diameter space, so multiplying by the corresponding log-width gives a concentration for that size interval. [EBAS mobility-sizer submission template](https://ebas-submit.nilu.no/templates/Differential-Scanning-Mobility-Particle-Sizer/lev2) · [ACTRIS distribution convention](https://www.actris.eu/sites/default/files/Documents/ACTRIS-2/Deliverables/WP3_D3.4_M15.pdf)

```python
import numpy as np
from netCDF4 import Dataset, date2num

at = datetime(2016, 1, 1, 0, 30, tzinfo=UTC)
spectrum = read_ebas_spectrum(path, at)
assert (spectrum.start, spectrum.end) == (start, end)

with Dataset(path) as source:
    timestamp = date2num(at, source["time"].units)
    bounds = source["time_bnds"][:]
    row = np.flatnonzero((bounds[:, 0] <= timestamp) & (timestamp < bounds[:, 1])).item()
    name = "particle_number_size_distribution_amean"
    np.testing.assert_array_equal(spectrum.diameter_nm, source["d_D"][:])
    np.testing.assert_array_equal(spectrum.dndlog10, source["v_" + name][:, row])
    flags = source["qc_" + name]
    flags.set_auto_mask(False)  # retain zero in the archive’s empty flag slots
    np.testing.assert_array_equal(spectrum.flags, flags[:, :, row])
```

At 10, 43 and 800 nm the archived values are 18.58, 1,144.86 and 6.18 cm⁻³ per unit of log₁₀ diameter, respectively. All 25 channels have finite values and empty flag slots. The peak at 43 nm identifies where the hourly spectrum is highest per unit of log diameter.

## Estimate number over a stated diameter range

For files that report lower and upper bin diameters, `spectrum.integrated_number()` weights each value by $\log_{10}(D_\mathrm{upper}/D_\mathrm{lower})$. It requires valid bounds and complete, unflagged values. This Birkenes file supplies centers only. To estimate number between its first and last centers, assume the density varies linearly with log₁₀ diameter between successive measurements. The trapezoid rule then uses the spacing measured from the actual channel centers.

```python
assert spectrum.diameter_bounds_nm is None
assert np.isfinite(spectrum.dndlog10).all() and not spectrum.flags.any()
estimate = np.trapezoid(spectrum.dndlog10, x=np.log10(spectrum.diameter_nm))
print(f"10–800 nm center-to-center estimate: {estimate:.2f} cm⁻³")
```

This gives 1,088.31 cm⁻³ between 10 and 800 nm. The estimate excludes particles outside that range and does not extend the outer channels to assumed bin edges.

### Match the reference air volume before comparing concentrations

The 1,088.31 cm⁻³ estimate uses a cubic centimetre of air at the archive’s reference temperature and pressure. If the model reports number per cubic centimetre of air at local conditions, first express both values on the same volume basis. For a fixed particle count in an ideal-gas air sample, multiply the reference concentration by the local-to-reference absolute pressure ratio and the reference-to-local absolute temperature ratio.

For example, a hypothetical model box at 900 hPa and 293.15 K would have an equivalent concentration of `1088.31 * (900 / 1013.25) * (273.15 / 293.15)`, or 900.72 cm⁻³. The same particles occupy more air volume under these conditions. Use the actual conditions for the interval you compare and apply the conversion only once. This correction changes the concentration while retaining the measured 10–800 nm dry mobility-diameter range. Select a comparable size range in the model.

## Keep flags and changing grids with the measurements

The archive distinguishes a finite value with limited sampling from a missing measurement. On January 16, the 03:00–04:00 UTC interval reports finite values in all 25 bins with flag 390. EBAS classifies these measurements as valid and records that less than 50% of the hourly data were available. Particula’s conservative integration rule excludes any nonzero flag, including 390. In the following hour all 25 bins are missing and carry flag 999. Keep the flags even when the concentration is finite. [EBAS flag definitions](https://ebas-submit.nilu.no/templates/comments/fl_flag)

```python
for hour in (3, 4):
    sample = read_ebas_spectrum(path, datetime(2016, 1, 16, hour, 30, tzinfo=UTC))
    print(sample.start, np.isfinite(sample.dndlog10).sum(),
          np.unique(sample.flags[sample.flags != 0]))
```

A channel number can refer to a different diameter after an instrument change. Read the grid for each measurement interval. This source retains the same 25 centers across its 11 metadata intervals. For a series assembled from other releases, group spectra by their center diameters **and** bin limits before comparing channels. The following grouping keeps measurements on a changed grid separate even when the number of channels stays the same.

```python
groups = {}
for at in (start, datetime(2017, 1, 1, tzinfo=UTC)):
    sample = read_ebas_spectrum(path, at)
    limits = sample.diameter_bounds_nm
    grid = (tuple(sample.diameter_nm), None if limits is None else tuple(map(tuple, limits)))
    groups.setdefault(grid, []).append(sample)
print("Distinct grids:", len(groups))
```

Both selected hours use the same grid. For different grids with reported bin limits, choose a common interval with endpoints on both grids’ bin edges. If a cutoff falls inside a bin, specify how you apportion its population, for example by assuming constant density per unit of log diameter within that bin. For center-only spectra such as Birkenes, interpolate in log diameter only within the overlap of the two sets of centers and state that interpolation assumption with the estimate.
