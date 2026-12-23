---
description: Retrieve AERONET Version 3 spectral optical depth and spectral deconvolution data for a site or region, verify the archived response, and interpret its channels and timestamps.
---

# Retrieve AERONET spectral optical depth

To compare a modeled aerosol column with a sun photometer, select a shared wavelength and observation time. NASA's AERONET service reports dimensionless aerosol optical depth (AOD) at multiple wavelengths. Its spectral deconvolution algorithm (SDA) estimates how much fine and coarse aerosol contribute to AOD at 500 nm. This guide follows NASA's example for `Cart_Site` in Oklahoma from June 1 through June 14, 2000. [AERONET V3 service and examples](https://aeronet.gsfc.nasa.gov/print_web_data_help_v3.html)

## Retrieve the solar observations

Preview the request using the exact archive site name and both dates. The defaults select solar AOD, quality-assured Level 2.0 and individual observations. For a region, replace `--site Cart_Site` with bounds in longitude–latitude order, for example `--bbox -97.6 36.5 -97.4 36.7`.

```bash
particula-data aeronet-preview --site Cart_Site --start 2000-06-01 --end 2000-06-14
```

Save the original response and verify it offline. The SHA-256 below identifies the 206,959-byte response retrieved on December 5, 2026. Passing the digest makes an archive revision detectable when repeating this example. Keep the adjacent `.particula-provenance/` folder with the file. The header credits site principal investigators Rick Wagener and Lynn Ma. Consult the AERONET data-use guidance when publishing station observations. [NASA data-use policy](https://aeronet.gsfc.nasa.gov/new_web/data_usage.html)

```bash
particula-data aeronet-download data/cart-aod.csv --site Cart_Site \
  --start 2000-06-01 --end 2000-06-14 \
  --sha256 cc54d0954f3eed0955d5a25442812fd712f77a60b196f8ccf94ba85146e29d69
particula-data verify data/cart-aod.csv
```

## Match the wavelength and time

The archive returned 187 observations. At 13:28:29 UTC on June 1, the nominal 500 nm channel reported an AOD of **0.160403**, with an exact instrument wavelength of **0.500600 µm**. The same row carries a missing-value sentinel in the nominal 1640 nm channel. Use the row's numeric accessor when working with missing channels. A missing measurement conveys no information about extinction at that wavelength.

```python
from particula.data.sources import read_aeronet

first = next(iter(read_aeronet("data/cart-aod.csv")))
print(first.site, first.timestamp_utc)
print(first.numeric("AOD_500nm"), first.numeric("Exact_Wavelengths_of_AOD(um)_500nm"))
print(first.numeric("AOD_1640nm"))
```

For a model comparison at the observed wavelength, 0.500600 µm corresponds
to 500.6 nm. For a model that supplies only 550 nm AOD, estimate the station
value between two channels measured at the same time. A local Ångström
power law assumes that log AOD varies linearly with log wavelength over
that interval. Use positive, finite AODs and actual channel wavelengths
that bracket 0.550 µm. See [how AOD and its Ångström exponent follow from
the measured voltage](../../theory/measurements/sun-photometers.md#theory-10.26.1).
A row with a missing channel can still be used at
its other measured wavelengths.

```python
from math import isfinite, log

aod_lo = first.numeric("AOD_500nm")
aod_hi = first.numeric("AOD_675nm")
lo = first.numeric("Exact_Wavelengths_of_AOD(um)_500nm")
hi = first.numeric("Exact_Wavelengths_of_AOD(um)_675nm")
if all(isfinite(v) and v > 0 for v in (aod_lo, aod_hi, lo, hi)) and lo < 0.550 < hi:
    alpha = log(aod_lo / aod_hi) / log(hi / lo)
    aod_550 = aod_lo * (0.550 / lo) ** (-alpha)
    print(f"Estimated AOD at 550 nm: {aod_550:.4f}")
```

The first Cart_Site observation gives **0.1416** at 550 nm from its 500.6
and 674.5 nm channels. Keep the estimate with the station’s coordinates
and UTC timestamp when matching a grid cell and analysis time.
[Select a CAMS grid point](../data-model/copernicus.md#select-a-grid-point-for-a-site)

### Compare a model profile with the column observation

If your model supplies layer-mean aerosol extinction, convert each layer to its contribution to vertical optical depth before comparing with the station. Use extinction at the comparison wavelength, the layer thickness in metres and the column above the station. For example, at 550 nm a 500 m layer with extinction of 100 Mm⁻¹ contributes 0.050 to AOD; a 1,500 m layer at 60 Mm⁻¹ adds 0.090. The factor of 10⁻⁶ converts inverse megametres to inverse metres.

These illustrative layers give a dimensionless total of 0.140. If the profile ends at 2 km above the station, that value is only the modeled contribution up to 2 km. To interpret a difference from the station’s estimated 0.1416, check how much aerosol lies above the model top and whether both columns represent the same time. [Population extinction and path geometry](../optics/population-extinction.md)

### Compare the fine and coarse contributions

For fine- and coarse-mode estimates, change the product to SDA while keeping the site, dates and quality level fixed. Read the fields by their original archive names. At the first timestamp the retrieved total AOD is 0.155373, comprising 0.083284 fine-mode and 0.072089 coarse-mode AOD. The SDA total is a spectral fit and can differ from the direct AOD measurement at the nominal 500 nm wavelength.

```python
from particula.data.sources import AeronetQuery, download_aeronet

query = AeronetQuery(site="Cart_Site", start="2000-06-01", end="2000-06-14", product="SDA")
path = download_aeronet(query, "data/cart-sda.csv")
row = next(iter(read_aeronet(path)))
print(row.numeric("Fine_Mode_AOD_500nm[tau_f]"), row.numeric("Coarse_Mode_AOD_500nm[tau_c]"))
```

## Distinguish daily means and provisional observations

Select `--averaging daily` for the provider's daily means. For the same site and date request, NASA returned 12 daily rows stamped at noon, including May 31 and June 15. Preserve the original response and apply the intended inclusive date limits to the returned UTC timestamps during analysis. Ten daily rows fall inside this example's interval.

```python
from datetime import date

daily = AeronetQuery(site="Cart_Site", start="2000-06-01", end="2000-06-14", averaging="daily")
daily_path = download_aeronet(daily, "data/cart-daily.csv")
days = [
    row for row in read_aeronet(daily_path)
    if date(2000, 6, 1) <= row.timestamp_utc.date() <= date(2000, 6, 14)
]
```

Level 1.5 is an explicit alternative for cloud-screened observations whose calibration can still change. Select it with `--level 1.5`. Use `--illumination lunar --product AOD` for the provisional lunar observations and keep these separate from the solar series. A site and interval can have no matching data even when the same site has observations under another selection. [AERONET service parameters](https://aeronet.gsfc.nasa.gov/print_web_data_help_v3.html)
