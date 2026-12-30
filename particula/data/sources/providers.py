"""Retrieve original science files using provider REST services."""

import math
import re
import time
from pathlib import Path
from urllib.parse import urlencode, urljoin, urlsplit

from particula.citations._collection import _current, mark
from particula.data.sources import _http
from particula.data.sources.auth import _credential
from particula.data.sources.earthdata import EarthdataFile, granule_file

_ARM = "https://adc.arm.gov/armlive/data"
_ADS = "https://ads.atmosphere.copernicus.eu/api/retrieve/v1"


def _identifier(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][\w.-]*", value, flags=re.ASCII):
        raise ValueError("Expected a provider filename or identifier.")
    return value


def _arm_url(route: str, **selection: str) -> str:
    cred = _credential("arm")
    query = urlencode({"user": f"{cred.username}:{cred.token}", **selection})
    return f"{_ARM}/{route}?{query}"


def list_arm_files(datastream: str, start: str, end: str) -> list[str]:
    """List ARM Live filenames for a datastream and provider date range."""
    url = _arm_url("query", ds=datastream, start=start, end=end, wt="json")
    record = _http.json_response(url)
    files = record.get("files")
    if record.get("status") != "success" or not isinstance(files, list):
        raise _http.DownloadError(
            "ARM query failed. Check credentials and selection."
        )
    return [_identifier(name) for name in files]


def download_arm(filename: str, target: str | Path) -> Path:
    """Download one ARM Live archive filename to the supplied local path."""
    url = _arm_url("saveData", file=_identifier(filename))
    match = re.fullmatch(r"(.+\.[a-z]\d)\.(\d{8})\.(\d{6})\..+", filename)
    stream = match[1] if match else None
    stamp = (
        time.strftime(
            "%Y-%m-%dT%H:%M:%SZ",
            time.strptime(match[2] + match[3], "%Y%m%d%H%M%S"),
        )
        if match
        else None
    )
    source = {
        "provider": "arm",
        "source_id": filename,
        "product": stream,
        "version": None,
        "processing_level": stream.split(".")[-1] if stream else None,
        "selection": {"file_start_utc": stamp},
        "citation": "https://adc.arm.gov/discovery/"
        + ("#/results/datastream::" + stream if stream else ""),
    }
    return _http.download(url, Path(target), source=source)


# CMR concept IDs pin an edition even for a granule lookup with no
# version in its query. Only reviewed IDs can become public scope names.
_LAADS_CODES = {"6.1": "061", "2.1": "021", "1": "001"}
_COLLECTIONS = {
    "C2324689816-LPCLOUD": ("MCD19A2", "061"),
    "C1443533440-LAADS": ("MOD04_L2", "6.1"),
    "C1443533683-LAADS": ("MYD04_L2", "6.1"),
    "C1443420430-LAADS": ("MOD04_3K", "6.1"),
    "C2854336973-LARC_CLOUD": ("MIL2ASAE", "003"),
    "C3387017630-LARC_CLOUD": ("MIL3DAE", "4"),
    "C4217896394-LAADS": ("AERDB_L2_VIIRS_SNPP", "2.1"),
    "C3352432008-LAADS": ("AERDB_L2_ABI_G16", "1"),
    "C3352415929-LAADS": ("AERDB_L2_AHI_H08", "1"),
    "C3348072630-LAADS": ("AERDB_D3_GEOLEO_Merged", "1"),
    "C3185856256-GES_DISC": ("OMAERUV", "004"),
    "C3454342619-GES_DISC": ("OMAERO", "004"),
    "C3620139465-OB_CLOUD": ("PACE_OCI_L2_AER_UAA", "3.1"),
    "C4126554461-OB_CLOUD": ("PACE_SPEXONE_L2_AER_RTAPLAND", "4.0"),
    "C4126554526-OB_CLOUD": ("PACE_SPEXONE_L2_AER_RTAPOCEAN", "4.0"),
    "C3551627908-LARC_CLOUD": ("CAL_LID_L2_05kmAPro-Standard-V5-00", "V5-00"),
    "C3463063987-LARC_CLOUD": ("CAL_LID_L2_05kmALay-Standard-V5-00", "V5-00"),
    "C3964849274-LARC_CLOUD": (
        "CAL_LID_L3_Tropospheric_APro_AllSky-Standard-V5-00",
        "V5-00",
    ),
    "C3964849308-LARC_CLOUD": (
        "CAL_LID_L3_Stratospheric_APro-Standard-V2-00",
        "V2-00",
    ),
    "C3623516487-GES_DISC": ("OMPS_NPP_LP_L2_AER_DAILY", "2.5"),
    "C3880608138-LARC_CLOUD": (
        "FIREXAQ_AerosolCloud_AircraftRemoteSensing_ER2_CPL_Data",
        "1",
    ),
    "C2788355135-ORNL_CLOUD": ("AERONET_aerosol_706", "1"),
    "C3012767955-ORNL_CLOUD": ("ATom_AMP_Instrument_Data_1671", "1"),
    "C2676881465-ORNL_CLOUD": ("ATom_SP2_Instrument_Data_1672", "1"),
    "C2704946432-ORNL_CLOUD": ("ATom_PALMS_Instrument_Data_1733", "1"),
    "C2698465642-ORNL_CLOUD": ("ATom_Aerosol_Properties_V2_2111", "2.2"),
    "C2704953786-ORNL_CLOUD": ("ATom_Aerosols_Meteorology_1684", "1"),
    "C3880544188-LARC_CLOUD": (
        "ACTIVATE_Aerosol_AircraftInSitu_Falcon_Data",
        "1",
    ),
    "C3880608070-LARC_CLOUD": ("FIREXAQ_Aerosol_AircraftInSitu_DC8_Data", "1"),
    "C3880790404-LARC_CLOUD": ("ORACLES_Aerosol_AircraftInSitu_Data", "1"),
    "C3880547436-LARC_CLOUD": ("CAMP2Ex_Aerosol_AircraftInSitu_P3_Data", "1"),
    "C3880705660-LARC_CLOUD": ("KORUSAQ_Aerosol_AircraftInSitu_DC8_Data", "1"),
    "C1276812830-GES_DISC": ("M2T1NXAER", "5.12.4"),
    "C1276812866-GES_DISC": ("M2TMNXAER", "5.12.4"),
    "C1276812882-GES_DISC": ("M2I3NVAER", "5.12.4"),
    "C1276812829-GES_DISC": ("M2T1NXADG", "5.12.4"),
    "C2763353619-ORNL_CLOUD": ("fire_emissions_v4_R1_1293", "4.1"),
    "C3540908987-ESDIS": ("CIESIN_SEDAC_SDEI_GWRPM25_MMSVAOD_5GL04", "5.04"),
    "C3540908161-ESDIS": ("CIESIN_SEDAC_AQDH_PM25COM_US_1KM", "1.00"),
    "C2343116130-LPCLOUD": ("MCD43A1", "061"),
    "C2343116525-LPCLOUD": ("MCD43A2", "061"),
}


def _matches_path(
    path: str, collection_id: str, name: str, version: str
) -> bool:
    """Reject sidecars and recognizable conflicts with a CMR edition."""
    if path.lower().endswith((".sha256", ".sha1", ".md5")):
        return False
    # ORNL collection names append the archive record number to the
    # dataset directory. Instrument files and syntheses can share a campaign.
    if path.startswith(("/protected/", "/public/")):
        ornl = re.match(r"/(?:protected|public)/.+?/([^/]+)/data/", path)
        if (
            not collection_id.endswith("-ORNL_CLOUD")
            or ornl is None
            or ornl[1] != name.rsplit("_", 1)[0]
        ):
            return False
    # Use recognizable archive metadata only to veto conflicting evidence.
    # The product path alone never selects a work.
    code = version
    if collection_id.endswith("-LAADS"):
        code = _LAADS_CODES.get(version, version)
    elif name == "MIL3DAE":
        code = "004"
    directory = re.search(r"/([A-Za-z][\w-]*)\.(\d+(?:\.\d+)*)/", path)
    if directory and (
        directory[1] != name or directory[2] not in (version, code)
    ):
        return False
    # LAADS places the edition in the filename, e.g. MOD04_L2.A...0005.061.
    archive = re.search(r"/prod-lads/([^/]+)/", path)
    if archive and archive[1] != name:
        return False
    granule = re.search(
        r"/([\w-]+)\.A\d{7}\.(?:(?:\d{4}|h\d{2}v\d{2})\.)?(\d{3})\.[^/]+$",
        path,
    )
    if granule and (granule[1] != name or granule[2] != code):
        return False
    return True


def _cite_collection(asset: EarthdataFile, path: str) -> None:
    """Credit a selected CMR edition only when its identifiers agree."""
    if _current() is None or type(asset.collection_id) is not str:
        return
    edition = _COLLECTIONS.get(asset.collection_id)
    if edition is None or not isinstance(asset.query, dict):
        return
    name, version = edition
    if (
        asset.version in (None, version)
        and asset.query.get("short_name", name) == name
        and asset.query.get("version", version) == version
        and asset.query.get("collection_concept_id", asset.collection_id)
        == asset.collection_id
        and _matches_path(path, asset.collection_id, name, version)
    ):
        mark(f"data.earthdata.{asset.collection_id}")


def download_earthdata(url: str | EarthdataFile, target: str | Path) -> Path:
    """Download by NASA URL, CMR search asset or single-asset granule ID."""
    if isinstance(url, str) and re.fullmatch(r"G[0-9]+-[A-Za-z0-9_]+", url):
        url = granule_file(url)
    asset = url if isinstance(url, EarthdataFile) else None
    location = url.url if isinstance(url, EarthdataFile) else url
    host = _http.https_host(location)
    if not host.endswith(".nasa.gov"):
        raise ValueError("Choose a science-file URL on a NASA host.")
    path = urlsplit(location).path
    product = re.search(r"/([A-Za-z0-9_-]+)\.(\d{3})/", path)
    filename = path.rsplit("/", 1)[-1]
    source = {
        "provider": "earthdata",
        "source_id": asset.granule_id if asset else filename,
        "source_filename": filename,
        "product": asset.collection_id
        if asset
        else (product[1] if product else None),
        "version": (asset.version if asset else None)
        or (product[2] if product else None),
        "selection": {
            "start_utc": asset.start,
            "end_utc": asset.end,
            "query": asset.query,
        }
        if asset
        else {},
        "citation": asset.citation
        if asset
        else "https://search.earthdata.nasa.gov/search?"
        + urlencode({"q": filename}),
    }
    token = _credential("earthdata").token
    result = _http.download(
        location,
        Path(target),
        source=source,
        headers={"Authorization": f"Bearer {token}"},
    )
    if asset is not None:
        _cite_collection(asset, path)
    return result


def _ads_headers() -> dict[str, str]:
    return {"PRIVATE-TOKEN": _credential("copernicus").token}


def submit_copernicus(collection: str, inputs: dict) -> str:
    """Submit one ADS selection and return its resumable job identifier."""
    url = f"{_ADS}/processes/{_identifier(collection)}/execution"
    record = _http.json_response(
        url, headers=_ads_headers(), payload={"inputs": inputs}
    )
    job_id = record.get("jobID")
    if not isinstance(job_id, str):
        raise _http.DownloadError("ADS response lacked a job identifier.")
    return _identifier(job_id)


def download_copernicus(
    job_id: str, target: str | Path, *, wait_seconds: float = 3600
) -> Path:
    """Wait up to wait_seconds for an ADS job to become ready, then download.

    Reuse the job identifier after an interruption or timeout. A zero wait
    checks once and downloads immediately if the asset is ready.
    """
    if not math.isfinite(wait_seconds) or wait_seconds < 0:
        raise ValueError("wait_seconds must be finite and nonnegative.")
    url = f"{_ADS}/jobs/{_identifier(job_id)}"
    headers = _ads_headers()
    deadline = time.monotonic() + wait_seconds
    while True:
        job = _http.json_response(url + "?request=true", headers=headers)
        status = job.get("status")
        if status == "successful":
            break
        if status not in ("accepted", "running", "queued"):
            raise _http.DownloadError(
                f"ADS job {job_id} did not succeed. Check the ADS portal."
            )
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError(
                f"ADS job {job_id} is pending. Resume with this ID."
            )
        time.sleep(min(10, remaining))
    results_url = f"{url}/results"
    results = _http.json_response(results_url, headers=headers)
    try:
        asset = results["asset"]["value"]
        asset_url = urljoin(results_url, asset["href"])
        size = int(asset["file:size"])
    except (TypeError, KeyError, ValueError):
        raise _http.DownloadError(
            "ADS returned incomplete asset metadata."
        ) from None
    # Signed object-storage URLs carry their own access grant.
    asset_headers = (
        headers
        if _http.https_host(asset_url) == _http.https_host(_ADS)
        else None
    )
    collection = job.get("processID")
    request = (job.get("metadata") or {}).get("request") or {}
    inputs = request.get("ids", request.get("inputs", request))
    selection = _ads_selection(inputs)
    citation = "https://ads.atmosphere.copernicus.eu/datasets"
    if collection:
        citation += "/" + _identifier(collection)
    source = {
        "provider": "copernicus",
        "source_id": job_id,
        "product": collection,
        "version": selection.get("version"),
        "selection": selection,
        "citation": citation,
    }
    return _http.download(
        asset_url, Path(target), headers=asset_headers, size=size, source=source
    )


def _ads_selection(inputs: dict) -> dict:
    # A job may also contain provider links or user-specific metadata.
    selection = {}
    for key in (
        "variable",
        "date",
        "year",
        "month",
        "day",
        "time",
        "area",
        "version",
        "data_format",
        "format",
        "pressure_level",
        "model_level",
        "type",
        "leadtime_hour",
        "product_type",
    ):
        if key in inputs:
            value = inputs[key]
            items = value if isinstance(value, list) else [value]
            if all(
                isinstance(item, (int, float, str))
                and re.fullmatch(r"[a-zA-Z0-9_.:+/-]+", str(item))
                and "://" not in str(item)
                for item in items
            ):
                selection[key] = value
    return selection
