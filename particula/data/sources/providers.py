"""Retrieve original science files using provider REST services."""

import math
import re
import time
from pathlib import Path
from urllib.parse import urlencode, urljoin, urlsplit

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
    return _http.download(
        location,
        Path(target),
        source=source,
        headers={"Authorization": f"Bearer {token}"},
    )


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
