---
description: Retrieve selected NOAA HRRR wind and temperature fields, distinguish a forecast from a same-time analysis, and verify the selections against the full GRIB2 file.
---

# Retrieve HRRR wind and temperature for a transport case

Near Phoenix, the one-hour High-Resolution Rapid Refresh (HRRR) forecast and the analysis give different winds for the same time on July 11, 2021. At the grid point nearest downtown, the 10 m forecast wind speed was 4.20 m/s at 01:00 UTC. The analysis initialized at 01:00 UTC gave 5.40 m/s at that point. To reproduce either input in a transport case, keep the model initialization time and forecast lead alongside the valid time. [NOAA HRRR model](https://rapidrefresh.noaa.gov/hrrr/)

## Select a cycle, lead and field

Use the original contiguous-US surface product (`conus`, `wrfsfc`) for both runs. The archive is public and requires no account. Each GRIB2 message carries one field over the entire grid. The sidecar inventory lists the byte offset of each message, so you can preview the three fields before transferring them. From a Particula development checkout, run `python -m pip install -e ".[hrrr]"` to install the acquisition API and ecCodes reader together. [NOAA HRRR on AWS](https://registry.opendata.aws/noaa-hrrr-pds/) · [ecCodes Python installation](https://github.com/ecmwf/eccodes-python#installation)

```python
from particula.data.sources import download_hrrr, preview_hrrr, verify_download

cycles = {
    "forecast": ("2021-07-11T00:00:00Z", 1),
    "analysis": ("2021-07-11T01:00:00Z", 0),
}
levels = {"UGRD": "10 m above ground", "VGRD": "10 m above ground", "TMP": "2 m above ground"}
selections = {}
for run, (cycle, lead) in cycles.items():
    for variable, level in levels.items():
        message = preview_hrrr(
            domain="conus", product="wrfsfc", cycle=cycle, lead=lead,
            variable=variable, level=level,
        )
        selections[run, variable] = message
        print(run, variable, message.valid_time, message.key, message.start, message.stop)
```

For the 00:00 UTC forecast, the three selections total 5,996,951 bytes from a 152,747,784-byte object. The stop offset in this table is exclusive. The 01:00 UTC analysis has a different archive key and inventory, even though both runs are valid at 01:00 UTC. [Forecast inventory](https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.20210711/conus/hrrr.t00z.wrfsfcf01.grib2.idx) · [Analysis inventory](https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.20210711/conus/hrrr.t01z.wrfsfcf00.grib2.idx)

| Forecast field | Start byte | Stop byte | Bytes |
| --- | ---: | ---: | ---: |
| UGRD, 10 m | 51,303,460 | 53,685,075 | 2,381,615 |
| VGRD, 10 m | 53,685,075 | 56,066,690 | 2,381,615 |
| TMP, 2 m | 43,945,399 | 45,179,120 | 1,233,721 |

Download each original message and keep its neighboring `.particula-provenance/` directory. The receipt records the parent key, size and ETag, the inventory SHA-256, the byte range, cycle and lead. It also preserves the decoded grid, units, wind orientation and valid time. To require a byte-for-byte replay later, pass the corresponding receipt’s SHA-256 as `expected_sha256` to `download_hrrr`.

```python
paths = {}
for selection, message in selections.items():
    path = download_hrrr(message, "data/hrrr")
    receipt = verify_download(path)
    paths[selection] = path
    print(selection, path.name, receipt["sha256"])
```

## Compare the same grid point at the same valid time

Use ecCodes to locate the grid point nearest 33.45° N, 112.07° W. Decode the GRIB metadata alongside the field values. Both files use a 1,799 × 1,059 Lambert conformal grid at 3 km spacing. For the wind fields the GRIB flag `uvRelativeToGrid=1` places U and V along the projected grid axes. Their magnitude gives wind speed directly. Rotate the pair into geographic east and north before using it to advance a trajectory in longitude and latitude.

```python
from math import hypot

import eccodes as ec

values = {}
for (run, variable), path in paths.items():
    with path.open("rb") as stream:
        field = ec.codes_grib_new_from_file(stream)
        try:
            point, = ec.codes_grib_find_nearest(field, 33.45, -112.07)
            values[run, variable] = point["value"]
            print(run, variable, point["lat"], point["lon"], ec.codes_get(field, "units"))
            if variable in ("UGRD", "VGRD"):
                assert ec.codes_get(field, "uvRelativeToGrid") == 1
        finally:
            ec.codes_release(field)

for run in cycles:
    speed = hypot(values[run, "UGRD"], values[run, "VGRD"])
    print(run, f"{speed:.2f} m/s", f'{values[run, "TMP"]:.2f} K')
```

All six messages select the cell centered at 33.44035° N, 112.05962° W, about 1.44 km from the requested point. The values represent model fields at that cell. An assessment of accuracy would require an observation at a comparable time, height and location.

| Model input valid at 01:00 UTC | Grid U (m/s) | Grid V (m/s) | Wind speed (m/s) | Air temperature (K) |
| --- | ---: | ---: | ---: | ---: |
| 00:00 UTC forecast, lead 1 h | 4.1055 | 0.9048 | 4.20 | 316.74 |
| 01:00 UTC analysis, lead 0 h | 5.0781 | 1.8309 | 5.40 | 316.35 |

### Estimate how the wind difference affects short transport

For a parcel displacement, compare the two wind vectors at the common cell. Subtracting wind speeds alone discards the change in direction. Using the tabulated components, the analysis minus forecast difference is (0.9726, 0.9261) m/s along the two grid axes. Its length is 1.34 m/s, whereas the difference between the speed magnitudes is about 1.19 m/s using the unrounded speeds.

As a sensitivity check, hold each vector constant for ten minutes and release both parcels at the same point. Multiplying each component difference by 600 s gives separations of about 584 m and 556 m along the local grid axes, or 806 m horizontally. This calculation isolates the choice of wind field at one point. A trajectory through changing winds requires sampling the fields along its path and accounting for grid orientation.

## Verify the selections against the complete forecast

For an independent check, download the complete 00:00 UTC forecast once. The following comparison reads each GRIB2 message in file order and selects fields by decoded names and vertical coordinate. It does not use the byte offsets from the inventory.

```bash
curl -fL -o hrrr.t00z.wrfsfcf01.grib2 \
  https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.20210711/conus/hrrr.t00z.wrfsfcf01.grib2
```

Check the full file’s SHA-256, then compare each matching field with the downloaded message, first as original bytes and then as a decoded array. This tests every grid point, including those far from Phoenix.

```python
from hashlib import file_digest
from pathlib import Path

import numpy as np

parent = Path("hrrr.t00z.wrfsfcf01.grib2")
with parent.open("rb") as stream:
    assert file_digest(stream, "sha256").hexdigest() == (
        "4144ba826669d0e2cd7d24e09acba36e4e08db80b90abbc88beccbabaf6e058c"
    )

variables = {"10u": "UGRD", "10v": "VGRD", "2t": "TMP"}
matched = []
with parent.open("rb") as stream:
    while (field := ec.codes_grib_new_from_file(stream)) is not None:
        try:
            name = ec.codes_get(field, "shortName")
            if name not in variables or ec.codes_get(field, "typeOfLevel") != "heightAboveGround":
                continue
            path = paths["forecast", variables[name]]
            assert ec.codes_get_message(field) == path.read_bytes()
            with path.open("rb") as subset:
                selected = ec.codes_grib_new_from_file(subset)
                try:
                    np.testing.assert_array_equal(ec.codes_get_values(field), ec.codes_get_values(selected))
                finally:
                    ec.codes_release(selected)
            matched.append(name)
        finally:
            ec.codes_release(field)
assert sorted(matched) == sorted(variables)
```

The complete forecast contained 170 messages. Each selected field matched its parent message byte for byte, and all 1,905,141 grid values per field matched after decoding.
