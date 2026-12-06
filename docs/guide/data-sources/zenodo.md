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

For King Sejong Station, aligning the three original CSVs by observation time recovers 373 common hours across 104 dates. Follow the source-to-figure instructions to repeat the retrieval and prepare the matched arrays. [Study reproduction instructions](../../../scripts/antarctic_ccn/README.md) · [Antarctic CCN comparison](../../studies/literature/antarctic-ccn/index.md)
