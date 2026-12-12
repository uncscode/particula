---
description: Select one ACLOUD flight across three PANGAEA records, download the original files, and inspect each instrument on its own sampling grid.
---

# Retrieve an ACLOUD flight from PANGAEA

A five-minute segment of Polar 5's flight on 25 May 2017 contains 300 aircraft meteorology observations, 224 radar profiles and 60 lidar records. To reproduce that selection, use the flight event `P5_206_ACLOUD_2017_1705250701` across the three deposits. The radar team labels the flight RF05, while the meteorology filename includes `07`. Each deposit describes a different measurement on the same aircraft. [Meteorology](https://doi.org/10.1594/PANGAEA.902849) · [MiRAC radar](https://doi.org/10.1594/PANGAEA.965027) · [Lidar cloud tops](https://doi.org/10.1594/PANGAEA.899939)

## Identify the three originals

The meteorology and radar DOIs identify inventories. PANGAEA hosts the compressed aircraft measurements and the radar NetCDF as linked flight files. The lidar series groups its tabular observations under separate flight DOIs. All three deposits allow downloads without an account and are licensed under CC BY 4.0. Retain the dataset citations when reusing them. [Lidar series](https://doi.org/10.1594/PANGAEA.899962) · [PANGAEA data access](https://wiki.pangaea.de/wiki/Data_Access_and_Reuse)

Particula includes the event identifier, UTC interval, dataset DOIs, filenames and SHA-256 digests together in a small JSON file. Load the selection and check that the lidar child belongs to the campaign series. To check the largest transfer before downloading it, preview its exact filename. The archive may omit its byte count, in which case `size_bytes` is `None`.

```python
import json
from importlib.resources import files

manifest = files("particula.data.sources").joinpath("acloud-polar5-20170525.json")
flight = json.loads(manifest.read_text(encoding="utf-8"))
instruments = flight["instruments"]
print(flight["event"], flight["start_utc"], flight["stop_utc"])

```

If the originals are already on disk, continue to [reopen the cached flight](#reopen-the-cached-flight) after loading the manifest above. For a new download, use a network connection to inspect the series and the linked radar file.

```python
from particula.data.sources import download_pangaea, preview_pangaea, verify_download

lidar_table = instruments["lidar"]
series = preview_pangaea(lidar_table["parent_doi"])
assert lidar_table["doi"] in series.children
radar_file = instruments["radar"]
record = preview_pangaea(radar_file["doi"], filename=radar_file["filename"])
print(record.citation, record.assets[0].size_bytes)
```

Use each digest to require the exact file that produced the sampling check below. Each download keeps its original filename. The adjacent `.particula-provenance/` directory holds the citation, file identity and access conditions, and lets you recheck local bytes offline. PANGAEA includes metadata in the lidar table, so an edit to the citation can change the file's digest even when its observations stay the same. Investigate a mismatch before choosing a newer file for analysis.

```python
paths = {}
for instrument, entry in instruments.items():
    path = download_pangaea(
        entry["doi"], "data", filename=entry["filename"],
        expected_sha256=entry["sha256"],
    )
    paths[instrument] = path
    receipt = verify_download(path)
    print(instrument, path.name, receipt["size_bytes"], receipt["sha256"])
```

The aircraft file contains 460,425 bytes, the radar file 148,548,946 bytes and the lidar table 151,643 bytes. You can run the rest of the guide offline with these files.

## Reopen the cached flight

In a fresh session, run the manifest-loading block above to recover the pinned filenames, digests and UTC interval. Set the root below to the directory used for the downloads. The numeric suffix of each instrument DOI names its local subdirectory. Check both the adjacent receipt and the flight manifest before using the cached paths.

```python
from pathlib import Path

from particula.data.sources import verify_download

paths = {}
for instrument, entry in instruments.items():
    dataset_id = entry["doi"].rsplit(".", 1)[1]
    path = Path("data") / dataset_id / entry["filename"]
    receipt = verify_download(path)
    assert receipt["sha256"] == entry["sha256"], instrument
    paths[instrument] = path
```

## Check the native time and height coordinates

Select 08:45:00 UTC up to, but excluding, 08:50:00 UTC on 25 May. The meteorology file records seconds since midnight. The lidar reports ISO timestamps, with one row per observation even when the cloud-top height is missing. Use each file's own timestamps to retain those rows.

```python
import csv
import gzip
from datetime import UTC, datetime

start = datetime.fromisoformat(flight["start_utc"])
stop = datetime.fromisoformat(flight["stop_utc"])
midnight = start.replace(hour=0, minute=0)
lo, hi = [(t - midnight).total_seconds() for t in (start, stop)]
with gzip.open(paths["meteorology"], "rt") as stream:
    next(stream)  # column names
    met_rows = [r for r in map(str.split, stream) if lo <= int(r[0]) < hi]

with paths["lidar"].open(encoding="utf-8") as stream:
    for line in stream:
        if line.strip() == "*/":  # end of the PANGAEA metadata
            break
    lidar_rows = [
        r for r in csv.DictReader(stream, delimiter="\t")
        if start <= datetime.fromisoformat(r["Date/Time"]).replace(tzinfo=UTC) < stop
    ]
print(len(met_rows), len(lidar_rows), sum(bool(r["CTH [m]"]) for r in lidar_rows))
```

Install the optional `h5py` reader to inspect this NetCDF4 file. The radar records reflectivity (`Ze`) on a two-dimensional time and height grid. Read the instrument's time units and retain all reported heights when selecting profiles.

```python
import h5py
import numpy as np

with h5py.File(paths["radar"]) as dataset:
    time = dataset["time"]
    assert time.attrs["units"] == b"seconds since 2017-01-01"
    epoch = datetime(2017, 1, 1, tzinfo=UTC)
    lower, upper = [(t - epoch).total_seconds() for t in (start, stop)]
    seconds = time[:]
    selected = (seconds >= lower) & (seconds < upper)
    profile_times = seconds[selected]
    heights = dataset["height"][:]
    reflectivity = dataset["Ze"][selected, :]
    print(reflectivity.shape, heights[[0, -1]], np.unique(np.diff(profile_times)))
```

| Measurement | Rows or profiles in five minutes | Native sampling in this interval |
| --- | ---: | --- |
| Aircraft meteorology | 300 | One flight-track sample each second |
| Radar reflectivity | 224 | Profiles separated by 1, 2 or 4 seconds, each with 1,400 heights from −1,000 to 5,995 m in 5 m steps |
| Lidar cloud-top height | 60 | One record every 5 seconds, with a reported height in 8 records |

A lidar row with an empty cloud-top height still contributes its observation time and aircraft position. Joining these three arrays by row number would pair measurements from different times. Any later comparison should specify its time tolerance, its vertical reference and how it treats missing retrievals.

## Pair lidar records with the aircraft track

For this segment every lidar timestamp falls on a recorded aircraft second. Use the timestamp as the key and retain the lidar rows with missing heights. The following check uses the selected rows above and raises an error for a duplicate aircraft second or a missing match.

```python
from datetime import timedelta

track = {midnight + timedelta(seconds=int(row[0])): row for row in met_rows}
if len(track) != len(met_rows):
    raise ValueError("Repeated aircraft timestamp in selected segment")
paired = []
for lidar in lidar_rows:
    time = datetime.fromisoformat(lidar["Date/Time"]).replace(tzinfo=UTC)
    paired.append((track[time], lidar))
with_height = [pair for pair in paired if pair[1]["CTH [m]"].strip()]
print(len(paired), len(with_height))
```

All 60 records have a simultaneous flight-track sample, and eight also have a retrieved cloud-top height. Use the eight pairs for comparisons that require a height. Retain all 60 to describe retrieval coverage; the 52 missing values give no height and cannot establish clear sky. For another flight, examine unmatched times before choosing any nearest-neighbor tolerance.
