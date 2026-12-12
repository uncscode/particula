---
description: Recover original files from a public Zenodo record by version DOI and verify their bytes offline using the King Sejong Station measurements.
---

# Retrieve files from a versioned Zenodo record

To reproduce the Antarctic cloud condensation nuclei (CCN) comparison, start with the same counter measurements that Xu and colleagues archived for King Sejong Station. Their Zenodo record also holds dry-size distributions, hygroscopic-growth measurements and a README. You can preview the archive and download just the instrument files your analysis uses, without an account. [Version used in the Antarctic study](https://doi.org/10.5281/zenodo.22008294)

## Choose a version and inspect its files

Zenodo gives a dataset a **concept DOI** that follows its latest published version. Use this DOI when looking for updates. The **version DOI** and numeric record ID in the preview identify one particular publication. Save that ID with your exact filenames to repeat the selection later. The preview lists the authors, license, filenames, byte counts and provider checksums before you transfer any data.

```bash
particula-data zenodo-preview 10.5281/zenodo.19103877
```

For an exact replay, preview the version printed in the study before choosing files. The concept DOI above can resolve to a newer inventory. This command lets you check that the cited edition contains the counter CSV before downloading it:

```bash
particula-data zenodo-preview 10.5281/zenodo.22008294
```

## Retrieve and verify the counter measurements

The Antarctic study used record `22008294`. Supply that version and the exact counter filename, including spaces. The first command checks the bytes against the archived size and MD5 and saves the CSV under `data/22008294/`. The second verifies the local SHA-256 against its receipt offline.

```bash
particula-data zenodo-download 10.5281/zenodo.22008294 data "KSJ CCN clean 20260731.csv"
particula-data verify "data/22008294/KSJ CCN clean 20260731.csv"
```

For this version the counter file is **1,881,275 bytes** and its SHA-256 is `b8e97cd9e9f1a8a15aa2fd48ea9237d53bfd3eaff945b178a72c6b31e17b5912`. Keep the adjacent `.particula-provenance/` directory with the originals when moving them. Each receipt records the source, version DOI, creators, license, provider MD5 and local SHA-256. A checksum mismatch stops the transfer before it replaces an existing file.

## Select several instruments from Python

Fetch the counter, size and growth measurements together to rebuild the study's hourly input. The returned paths follow the order of the requested filenames. Each has its own receipt, so you can check a file independently of the rest of the collection.

```python
from particula.data.sources import (
    download_zenodo_files,
    preview_zenodo,
    verify_download,
)

record = preview_zenodo("10.5281/zenodo.22008294")
names = [
    "KSJ CCN clean 20260731.csv",
    "KSJ SMPS clean 20260319.csv",
    "KSJ HTDMA clean 20260319.csv",
]
for path in download_zenodo_files(record.record_id, names, "data"):
    receipt = verify_download(path)
    print(path.name, receipt["size_bytes"], receipt["sha256"])
```

Particula checks that every selected name exists in the archive and names a distinct file on the destination drive before transferring data. If two names differ only in capitalization and the drive treats them as identical, choose a case-sensitive destination to retain both originals. On drives that normalize accented filenames, keep the receipt so a retry can identify the original archive spelling. If a later transfer fails, files already verified remain available. Retry with the same record ID and the outstanding filenames.

## Recover the hours shared by the three instruments

With the three CSVs under `data/22008294/`, run the study preparer from the Particula repository root in a Python environment with NumPy and pandas. It checks the original MD5 values and matches observations by timestamp. This produces one row per shared hour so counter and size measurements can be compared for the same air sample period.

```bash
python -m scripts.antarctic_ccn.prepare data/22008294 data/ksj-prepared
```

Check the resulting time coverage and channel count before interpreting the measured CCN spectra. The pinned record gives 373 common hours across 104 local dates, with five supersaturation settings per hour. Use the stored `sc` values to identify the columns of `measured`.

```python
import numpy as np

with np.load("data/ksj-prepared/inputs.npz") as hourly:
    dates = hourly["dates"]
    print(len(dates), len(np.unique(dates.astype("datetime64[D]"))))
    print(hourly["measured"].shape, hourly["sc"])
```

## Decide how much weight each sampling day gets

The published 0.4% mean describes the shared **hours**. Dates with more matched observations contribute more to this mean. To describe a typical sampled **date**, first average within each date, then give the dates equal weight. Run both reductions on the same rows to see how much the sampling schedule matters.

```python
with np.load("data/ksj-prepared/inputs.npz") as hourly:
    day = hourly["dates"].astype("datetime64[D]")
    channel = np.flatnonzero(np.isclose(hourly["sc"], 0.4)).item()
    ccn = hourly["measured"][:, channel]
days, counts = np.unique(day, return_counts=True)
daily_means = np.array([ccn[day == date].mean() for date in days])
print(counts.min(), counts.max(), ccn.mean(), daily_means.mean())
```

The selected dates contribute between 1 and 19 hours each. At 0.4% supersaturation the mean over all 373 hours is 107.51 CCN/cm³, while the mean of the 104 daily means is 91.75 CCN/cm³. Both describe periods with shared instrument coverage. Estimating a full-season mean would also require accounting for periods with no matched measurements.

The [source-to-figure instructions](../../../scripts/antarctic_ccn/README.md) connect these hourly arrays to the [Antarctic CCN comparison](../../studies/literature/antarctic-ccn/index.md).
