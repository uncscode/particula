---
description: Find paired ESA EarthCARE ATLID extinction and target classification profiles, verify their coordinates, and select a region along the satellite track.
---

# Match EarthCARE extinction to ATLID target classes

Does a peak in particle extinction occur in an aerosol layer or a cloud? EarthCARE’s atmospheric lidar (ATLID) reports extinction at 355 nm in A-EBD (`ATL_EBD_2A`) and assigns target classes in A-TC (`ATL_TC__2A`). Compare cells at the same time, location, height and horizontal resolution. The classification draws on the optical retrieval, so it cannot independently validate the aerosol type. [Irbah et al., ATLID target classification](https://amt.copernicus.org/articles/16/2795/2023/)

Choose [ESA MAAP](#download-through-esa-maap) for a Particula download with receipts or see the unverified [JAXA G-Portal SFTP route](#download-through-jaxa-g-portal-over-sftp). The examples use different frames. Run either example before the extinction analysis.

## Find the two original products

Install the HDF5 and desktop credential extras with `python -m pip install "particula[earthcare,auth]>=0.6.0"`. From a source checkout, use `python -m pip install -e ".[earthcare,auth]"` instead. Catalog discovery alone uses the base installation. Save the public search result to pin both ESA IDs before downloading.

```sh
particula-data earthcare-search 2025-10-30T21:30:00Z 2025-10-30T21:41:00Z --bbox -110 36 -100 46 > pairs.json
```

The search window selects a frame crossing the western United States. The public catalog returned orbit 8090, frame D, baseline BB, covering 21:29:56–21:41:43 UTC on October 30, 2025. The two HDF5 files total 81,164,587 bytes. [Extinction record](https://catalog.maap.eo.esa.int/catalogue/collections/EarthCAREL2Validated_MAAP/items/ECA_EXBB_ATL_EBD_2A_20251030T212956Z_20251030T231535Z_08090D) · [Classification record](https://catalog.maap.eo.esa.int/catalogue/collections/EarthCAREL2Validated_MAAP/items/ECA_EXBB_ATL_TC__2A_20251030T212956Z_20251030T231535Z_08090D)

A-EBD and A-TC must share the same orbit, frame, baseline and sensing interval. Particula compares both endpoints in UTC, so `21:29:56Z` and `21:29:56.000Z` match. The search omits a frame if either product is missing or the intervals differ, even when they overlap.

## Download through ESA MAAP

1. [Generate a 90-day MAAP offline token](https://portal.maap.eo.esa.int/ini/services/auth/token/90dToken.php). Choose **Login with ESA Account**. If linking a NASA Earthdata account fails, return to the generator and use your ESA EO account.
2. If you need access, [join the EarthCARE Collaborative Environment](https://portal.maap.eo.esa.int/earthcare/join-collaborative-environment/) and complete the [Service Authorisation Request](https://portal.maap.eo.esa.int/ini/kb/books/step-in-to-esa-maap/page/how-to-register-for-an-eo-account-and-joining-a-collaborative-environment). Describe your intended work and include an ESA contract or Cal/Val proposal number if applicable. Wait for admission, then return to the generator with the same account.
3. Paste only the offline token at the hidden `--offline` prompt below. Particula checks it with ESA before replacing the entry in your [OS credential store](../data-model/measurements.md#authenticate-once-and-download-archive-files). It exchanges the saved token for a fresh access token each time you download a pair. Repeat login when the offline token expires.

For batch jobs, set `PARTICULA_EARTHCARE_TOKEN` through your secret store with the short-lived `access_token` from [ESA’s token exchange](https://catalog.maap.eo.esa.int/doc/examples/ESAMAAP_ecdataaccess.html#token). This overrides the keyring. Desktop users with a short-lived access token can omit `--offline`. Never use the offline token as an access token.

Select the pair by its full extinction product ID. The download command checks the fixed HDF5 product ID before recording each receipt and prints both local paths. `status` identifies the credential source without checking expiry. If the access token expires during transfer, retry the pair to exchange the saved offline token again.

```sh
particula-data login earthcare --offline
particula-data status earthcare
particula-data earthcare-download pairs.json ECA_EXBB_ATL_EBD_2A_20251030T212956Z_20251030T231535Z_08090D originals
```

For orbit 8090, frame D, baseline BB, the downloaded files matched both product IDs and catalog sizes. The two products shared all 5,145 profile times and locations and all 242 heights per profile. The box selected 911 profiles (source indices 2489–3399). The high, medium and low resolution reads each matched the original classification, extinction and quality fields after masking invalid bins.

Keep the originals with their adjacent `.particula-provenance/` directory. The following check restores the saved selection and verifies both SHA-256 receipts. For both ESA and JAXA files, the reader compares `HeaderData/FixedProductHeader/File_Name` with the saved product ID. If either file lacks that field or identifies a different processing revision, the reader stops.

The time window selects frames. Within each frame, the reader checks alignment across the full track before selecting profile centers inside the geographic bounds.

```python
import json
from pathlib import Path

import numpy as np
from particula.data import sources

records = json.loads(Path("pairs.json").read_text(encoding="utf-8"))
pair, = (
    sources.EarthcarePair.from_dict(record)
    for record in records
    if (record["orbit"], record["frame"], record["baseline"]) == (8090, "D", "BB")
)
root = Path("originals")
for asset in (pair.extinction, pair.classification):
    receipt = sources.verify_download(root / asset.filename)
    assert receipt["product_id"] == asset.product_id
    print(asset.filename, receipt["sha256"])

profiles = sources.read_earthcare_profiles(pair, root, resolution="high")
assert profiles.indices.size > 0
assert profiles.extinction.shape == profiles.classification.shape == profiles.height.shape
assert np.all((-110 <= profiles.longitude) & (profiles.longitude <= -100))
assert np.all((36 <= profiles.latitude) & (profiles.latitude <= 46))
print(profiles.indices.size, profiles.time_units, profiles.resolution)
print(profiles.extinction_flags.keys(), profiles.classification_flags.keys())
```

## Download through JAXA G-Portal over SFTP

**Live SFTP retrieval remains unverified.** The reader rejects a G-Portal file if its fixed header or size differs from the saved ESA product. We tested alternate filenames on fixtures. Use the ESA route above for a verified example.

JAXA limits SFTP access to eligible accounts. This route uses OpenSSH and a [JAXA G-Portal account](https://www.gportal.jaxa.jp/user/regist?mode=regist&lang=en). You can search ESA’s public catalog and read the files without MAAP membership or a token. Install the `earthcare` extra for HDF5.

1. In G-Portal’s **Account service**, register your public SSH key or download a private key generated by the portal. Keep the private key local. On Linux or macOS, restrict a downloaded key to your account with `chmod 600 ~/.ssh/gportal`, substituting its actual path. Allow up to an hour after registration for SFTP access. [JAXA account and host keys](https://www.gportal.jaxa.jp/information/support?lang=en) · [SFTP manual](https://img.gportal.jaxa.jp/upload/COMMON/GPortalUserManual_en.pdf#page=17)
2. Check that G-Portal lists **both** products for the frame. The [JAXA catalog query](https://csw.gportal.jaxa.jp/csw?service=CSW&version=3.0.0&request=GetRecords&outputFormat=application/json&datasetId=16012003,16012004&startTime=2026-10-01T01:01:00Z&endTime=2026-10-01T01:14:00Z) includes orbit 13305, frame C on October 1, 2026. Both archives list processing time 02:58:30 UTC and sizes of 58,926,696 bytes for A-EBD and 21,938,440 bytes for A-TC. The earlier orbit 8090 pair was absent from the JAXA search.
3. Save the ESA selection for frame C. Replace `ACCOUNT` and the key path with your G-Portal details. Check the server host key against JAXA’s support page before accepting it.

```sh
particula-data earthcare-search 2026-10-01T01:03:00Z 2026-10-01T01:12:00Z --bbox -160 67 0 85 > frame-c.json
mkdir gportal
sftp -P 22 -i ~/.ssh/gportal ACCOUNT@sftp.gportal.jaxa.jp
```

At the SFTP prompt, use `ls` to locate the standard products directory for your account. The commands follow the directory tree in JAXA’s manual. If only `provide` appears, check provisioning and access with JAXA.

```text
ls
lcd gportal
cd product/Standard/EarthCARE/ATLID
get 2A.ATL_EBD/vB/2026/10/01/ECA_E_ATL_EBD_2AS_20261001T0102_20261001T0113_13305C_vBd.h5
get 2A.ATL_TC/vB/2026/10/01/ECA_E_ATL_TC__2AS_20261001T0102_20261001T0113_13305C_vBd.h5
bye
```

Keep the two original names and record local checksums with `sha256sum gportal/*.h5 > frame-c.sha256`. Run `sha256sum -c frame-c.sha256` to check for later changes. SFTP transfers have no Particula download receipts.

Pass the A-EBD name first. The reader checks the fixed header in each file against the full ESA processing ID and compares advertised sizes before checking the grids. Stop if either check fails.

```python
import json
from pathlib import Path

import numpy as np
from particula.data import sources

records = json.loads(Path("frame-c.json").read_text(encoding="utf-8"))
pair, = (
    sources.EarthcarePair.from_dict(record)
    for record in records
    if (record["orbit"], record["frame"], record["baseline"]) == (13305, "C", "BD")
)
profiles = sources.read_earthcare_profiles(
    pair, "gportal",
    filenames=(
        "ECA_E_ATL_EBD_2AS_20261001T0102_20261001T0113_13305C_vBd.h5",
        "ECA_E_ATL_TC__2AS_20261001T0102_20261001T0113_13305C_vBd.h5",
    ),
)
print(profiles.indices.size, profiles.resolution)
```

## Locate extinction peaks along the track

The native grid gives a height for each cell. For each profile with a positive retrieval, find the largest finite extinction and inspect its target code. This gives a screening table for locating cloud and aerosol features. This screen applies no quality threshold. Check the quality fields of both products before interpreting any peak. Choose `medium` or `low` in the same reader call to repeat the comparison with the corresponding smoothed fields in both products.

```python
for row, source_index in enumerate(profiles.indices):
    extinction = profiles.extinction[row]
    if not np.any(extinction > 0):
        continue
    level = np.nanargmax(extinction)
    print(
        source_index, profiles.time[row], profiles.latitude[row],
        profiles.longitude[row], profiles.height[row, level],
        extinction[level], profiles.classification[row, level],
    )
```

The final three columns give native height in metres, extinction in m⁻¹ and the coincident target code. Codes 1–3 indicate cloud, while codes 10–15 identify tropospheric aerosol classes such as dust (10) and smoke (13). Profiles retain their original vertical order. [ATLID target code legend](https://github.com/TROPOS-RSD/earthcarekit/blob/main/earthcarekit/colormap/atl_tc.py)

In the A-TC `classification` field, negative codes indicate missing data (−3), surface or below (−2) and noise in both channels (−1). These bins and fill values yield NaN extinction. The reader also masks extinction where A-EBD reports −1 in both `mie_detection_status` and `rayleigh_detection_status`. Joint attenuation can occur even when A-TC reports clear sky and the retrieved extinction is zero. The target code remains available. A fully attenuated return leaves the aerosol burden below it unknown. To describe height above ground, subtract local surface elevation in the same vertical reference.

Retain both product IDs and cite the DOIs in your saved pair alongside the resolution and region. For orbit 8090, see [A-EBD](https://doi.org/10.57780/eca-e7e0502) and [A-TC](https://doi.org/10.57780/eca-bb53b79). Review the [ESA Earth Observation terms](https://earth.esa.int/eogateway/documents/20142/1564626/Terms-and-Conditions-for-the-use-of-ESA-Data.pdf).
