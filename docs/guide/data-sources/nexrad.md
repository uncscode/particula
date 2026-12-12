---
description: Select archived NOAA NEXRAD Level II volumes across midnight, verify the radar and scan start, and inspect measurement availability by sweep.
---

# Retrieve NEXRAD radar volumes across midnight

A radar completes a volume by scanning several elevation angles in sequence. For a dust-transport study, changes in reflectivity can help locate a boundary, and Doppler velocity measures motion of scatterers along the radar beam. To compare its passage with a surface instrument, use the time the beam sampled that location. This guide locates two volumes from the Phoenix-area radar KIWA and identifies which sweeps contain velocity. Confirming that an echo contains dust requires additional evidence such as surface visibility or particulate measurements. [NOAA Level II measurements](https://www.roc.noaa.gov/level-two-data-types.php)

## Select scans by their UTC start time

Search from 23:55 UTC on July 10, 2021 up to, but excluding, 00:05 UTC on July 11. The public archive needs no credentials. Each result gives the original provider key, the start time recorded in its filename and its size before download. A volume that began before the window can contain rays observed within it. If those rays matter, extend the search back to the preceding volume and use individual ray times in the analysis. [NOAA NEXRAD archive](https://www.ncei.noaa.gov/products/radar/next-generation-weather-radar) · [Public Level II bucket](https://registry.opendata.aws/noaa-nexrad/)

```python
from datetime import UTC, datetime, timedelta

from particula.data.sources import download_nexrad, search_nexrad, verify_download

start = datetime(2021, 7, 10, 23, 55, tzinfo=UTC)
end = datetime(2021, 7, 11, 0, 5, tzinfo=UTC)
volumes = search_nexrad("KIWA", start, end)
for volume in volumes:
    print(volume.key, volume.scan_time, volume.size_bytes)
```

The two original filenames are `KIWA20210710_235800_V06` and `KIWA20210711_000139_V06`. A search limited to 23:55–23:56 finds no volume start. Report that outcome explicitly. The previous scan had started at 23:53:58, so an empty result for this minute alone cannot establish a radar outage.

```python
if not search_nexrad("KIWA", start, start + timedelta(minutes=1)):
    print("No KIWA volume began in the requested minute.")
```

## Download the originals and check their identity

For an exact replay, check that both expected filenames are present, then pin their SHA-256 digests during transfer. Save each file with its adjacent `.particula-provenance/` directory. The receipt preserves the archive key and the station and time decoded from the Archive II volume header. Later, `verify_download` can check the local file offline.

```python
digests = {
    "KIWA20210710_235800_V06": "d76700b764a9ebfd8dad8a5c8158aa437b8248db955d219b25071b023d961a27",
    "KIWA20210711_000139_V06": "df53e82109431ba2b210f63a8067c65176f3bf60a87e61979ef0817c4c141041",
}
available = {volume.filename: volume for volume in volumes}
missing = sorted(digests.keys() - available.keys())
if missing:
    raise ValueError(f"Missing expected KIWA volume(s): {missing}")

paths = []
for name, digest in digests.items():
    path = download_nexrad(available[name], "data/nexrad", expected_sha256=digest)
    receipt = verify_download(path)
    print(path.name, receipt["header_station"], receipt["header_time"])
    paths.append(path)
```

Both headers identify KIWA. The filename resolves the start to one second, while the header and individual rays retain milliseconds. The first volume spans midnight, and the second extends past the 00:05 search boundary. [First archive volume](https://unidata-nexrad-level2.s3.amazonaws.com/2021/07/10/KIWA/KIWA20210710_235800_V06) · [Second archive volume](https://unidata-nexrad-level2.s3.amazonaws.com/2021/07/11/KIWA/KIWA20210711_000139_V06)

| Volume | Header start (UTC) | Last ray (UTC) | Original bytes |
| --- | --- | --- | ---: |
| First | July 10 23:58:00.504 | July 11 00:01:31.838 | 7,797,002 |
| Second | July 11 00:01:39.108 | July 11 00:05:32.394 | 7,839,179 |

For older `ARCHIVE2` files, inspect `header_time_matches_key` before using the archive key as the observation time. A receipt with `header_station` set to `None` means the header omitted the identifier and the archive key supplies the station label.

## Check each sweep for the measurement you need

Install the optional reader with `python -m pip install metpy==1.7.1`. The following code independently checks the volume header against the receipt, counts moment names across all rays in each sweep and prints the UTC time of the final ray. A moment is a measured radar field. For example, `REF` is reflectivity, `VEL` is radial velocity and `SW` is spectrum width. A missing velocity field cannot supply a calm-wind observation. [MetPy Level II reader](https://unidata.github.io/MetPy/latest/api/generated/metpy.io.Level2File.html)

```python
from collections import Counter

from metpy.io import Level2File
from metpy.io.nexrad import nexrad_to_datetime

for path in paths:
    receipt = verify_download(path)
    radar = Level2File(path)
    assert radar.stid.decode("ascii") == receipt["header_station"]
    assert radar.dt.replace(tzinfo=UTC) == datetime.fromisoformat(receipt["header_time"])
    print(path.name, len(radar.sweeps), "sweeps")
    for number, sweep in enumerate(radar.sweeps, start=1):
        counts = Counter(name.decode("ascii") for ray in sweep for name in ray.moments)
        print(number, len(sweep), "rays", sorted(counts.items()))
        if counts["VEL"] < len(sweep):
            print("Rays with no velocity field:", len(sweep) - counts["VEL"])
    last = radar.sweeps[-1][-1].header
    print("Last ray (UTC):", nexrad_to_datetime(last.date, last.time_ms))
```

Both volumes contain 14 sweeps with the same pattern of recorded fields. Reflectivity is present in every sweep, but radial velocity is absent from three of the first six. The counts below refer to rays carrying a field. Individual range gates within those rays can still lack a valid measurement.

| Sweep numbers | Rays per sweep | Moment names present on every ray |
| --- | ---: | --- |
| 1, 3, 5 | 720 | CFP, PHI, REF, RHO, ZDR |
| 2, 4, 6 | 720 | REF, SW, VEL |
| 7–14 | 360 | CFP, PHI, REF, RHO, SW, VEL, ZDR |

To pair a velocity sample with a ground observation, choose a sweep carrying `VEL`, locate the ray and range gate above the site, and check the beam height above the surface instrument. Compare the ray’s UTC time with the instrument timestamp.

## Project a station wind onto a radar ray

A station reports the direction the wind comes **from**, clockwise from true north. A ray’s azimuth points **from the radar toward the gate**. Positive NEXRAD radial velocity means motion away from the radar. For horizontal wind speed $S$, wind-from direction $D$, beam azimuth $A$ and local beam elevation $E$, the expected radial component is $-S\cos(D-A)\cos(E)$. Convert degrees to radians before evaluating the cosines. [NOAA wind direction convention](https://www.ndbc.noaa.gov/obsdes.shtml) · [NWS radial velocity sign and geometry](https://training.weather.gov/wdtd/courses/rac/documentation/rac21-velocity.pdf#page=15)

Use a level eastward beam ($A=90°$, $E=0°$) to check the signs before using the measured geometry:

| Station wind at 10 m/s | Motion relative to the eastward beam | Predicted radial velocity |
| --- | --- | ---: |
| From west (270°) | Away from radar | +10 m/s |
| From east (90°) | Toward radar | −10 m/s |
| From north (0°) | Across the beam | 0 m/s |

The projection assumes the surface wind also describes the horizontal air motion at the gate. Shear between the mast and beam, vertical motion and falling precipitation can all change the measured radial velocity. Use the projected value as a comparison at the ray time and record the height separation with it. A near-zero return on a crosswind ray is consistent with a strong horizontal wind.
