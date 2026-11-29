# Download NASA Earthdata aerosol optical depth

Retrieve one MODIS Terra+Aqua MAIAC aerosol optical depth file over New
Mexico for January 1, 2025. NASA calls each downloadable unit a *granule*.
Discovery through the Common Metadata Repository (CMR) is public. Downloading
this granule requires an Earthdata Login token.

## Set up Earthdata Login in Brave

1. Open Earthdata Login. New users can choose **Register**, complete the
   profile and activate it through the email link. Then sign in.
   [Earthdata Login](https://urs.earthdata.nasa.gov/) · [Registration guide](https://urs.earthdata.nasa.gov/documentation/for_users/how_to_register)
2. From your profile, select **Generate Token**, generate a user token, then
   select **Show Token** and copy it. NASA user tokens expire after 60 days.
   [NASA token instructions](https://urs.earthdata.nasa.gov/documentation/for_users/user_token)
3. Follow the [Particula installation steps](measurements.md#authenticate-once-and-download-archive-files).
   In your activated terminal, save the token at the hidden prompt and check
   which credential source Particula will use.

```bash
particula-data login earthdata
particula-data status earthdata
```

In a Linux terminal such as Alacritty, use **Ctrl+Shift+V** to paste at
the access-token prompt, then press **Enter**. The prompt stays blank even
after a successful paste. If you see `Supply a nonempty provider access
token.`, copy just the token value again and rerun
`particula-data login earthdata`. When the standard CLI prints
`Saved earthdata credential.`, you can close the window. The saved token
is available to later processes in the same desktop account.

## Find the science file and verify the download

Search the public catalog from the terminal. Preserve the leading zero in
product version `061`. The bounding box is in west, south, east, north order.
The query returned two intersecting tiles for this day. Each output line
identifies one science file, including its granule ID and collection ID.
[MAIAC Collection 6.1](https://doi.org/10.5067/MODIS/MCD19A2.061)

```bash
particula-data earthdata-search --short-name MCD19A2 --version 061 \
  --start 2025-01-01T00:00:00Z --end 2025-01-01T23:59:59Z \
  --bbox -109.1 31.3 -103 37
particula-data earthdata-download G3357593965-LPCLOUD data/earthdata/maiac.hdf
particula-data verify data/earthdata/maiac.hdf
```

The download command takes a granule ID when it resolves to one science
file. You can also pass a NASA-hosted science-file URL. To preserve the
original search in the receipt, select the matching asset in Python. The
iterator fetches additional pages as needed. For a different collection,
use its version-specific `collection_id` or a short name and version.

```python
from particula.data.sources import download_earthdata, search_earthdata

files = search_earthdata(
    short_name="MCD19A2", version="061",
    start="2025-01-01T00:00:00Z", end="2025-01-01T23:59:59Z",
    bounding_box=(-109.1, 31.3, -103, 37),
)
asset = next(f for f in files if f.granule_id == "G3357593965-LPCLOUD")
path = download_earthdata(asset, "data/earthdata/maiac.hdf")
```

Confirm that the returned path contains an HDF4 file. This identifies the
container format. Interpreting aerosol optical depth also requires the
product's fill, scale and QA metadata.

```python
with path.open("rb") as stream:
    assert stream.read(4) == bytes.fromhex("0e031301")
print(path, path.stat().st_size, "bytes")
```

## Check the downloaded granule

On November 28, 2026, a fresh Particula process used a saved desktop token to
download this granule. The HDF4 file was **9,621,859 bytes**, matching NASA's
reported granule size. Its locally computed SHA-256 was
`1cc64dcd5386ede1bf23289f5ee6aa18f98fe36c85160366b4eb918dd093489b`.
Use that digest to compare another copy of this specific file.
[NASA granule metadata](https://cmr.earthdata.nasa.gov/search/granules.umm_json?concept_id=G3357593965-LPCLOUD)

The file contains four overpasses. Both `Optical_Depth_055` and `AOD_QA`
have shape `(4, 1200, 1200)`, with orbit first. The geographic search box
selected the intersecting tile. Apply a spatial mask if you need values
only within New Mexico. To inspect HDF4 in Python, install the optional
reader with `python -m pip install pyhdf`.

The following check uses the first overpass across the full tile. It selects
clear land pixels with best-quality aerosol retrievals and applies the
scale factor once. The QA flags are packed bits in an unsigned integer.
[NASA MAIAC user guide, section 4.4](https://www.earthdata.nasa.gov/s3fs-public/2025-04/MCD19_User_Guide_V6.pdf)

```python
import numpy as np
from pyhdf.SD import SD, SDC

dataset = SD(str(path), SDC.READ)
aod = dataset.select("Optical_Depth_055")
quality = dataset.select("AOD_QA")
raw = aod[0]
qa = quality[0]
attrs = aod.attributes()
low, high = attrs["valid_range"]
keep = (
    (raw != attrs["_FillValue"]) & (raw >= low) & (raw <= high)
    & ((qa & 7) == 1)           # bits 0–2: clear sky
    & (((qa >> 3) & 3) == 0)    # bits 3–4: land
    & (((qa >> 8) & 15) == 0)   # bits 8–11: best AOD quality
)
values = (raw[keep].astype(float) - attrs["add_offset"]) * attrs["scale_factor"]
print(values.size, np.median(values))
aod.endaccess()
quality.endaccess()
dataset.end()
```

For this file, the check retained **334,185 pixels** from the first overpass
and gave a median 550 nm column optical depth of **0.102**.

## If NASA asks for authorization

Open the science-file link in Brave while signed into Earthdata Login.
Review the archive application's authorization prompt if one appears, then
retry the Python request. If the token has expired, generate a replacement
and run `particula-data login earthdata` again. An HTTP 403 can also mean
that your account lacks access to the selected product.
[NASA application authorization](https://urs.earthdata.nasa.gov/documentation/for_users/what_is_app_auth)
