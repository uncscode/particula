"""Anonymous ListObjectsV2 discovery for public science archives."""

from urllib.parse import urlencode
from xml.etree import ElementTree as ET

from particula.data.sources import _http

NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"


def list_objects(bucket: str, prefix: str):
    """Yield the Contents entries from every page of a public S3 prefix."""
    params = {"list-type": "2", "prefix": prefix}
    seen = set()
    while True:
        with _http.response(f"{bucket}/?{urlencode(params)}") as response:
            try:
                page = ET.parse(response).getroot()  # noqa: S314
            except ET.ParseError as exc:
                raise _http.DownloadError("Invalid S3 listing.") from exc
        if (
            page.tag != NS + "ListBucketResult"
            or page.findtext(NS + "Prefix") != prefix
        ):
            raise _http.DownloadError("Unexpected S3 listing.")
        yield from page.findall(NS + "Contents")
        truncated = page.findtext(NS + "IsTruncated")
        if truncated == "false":
            return
        token = page.findtext(NS + "NextContinuationToken")
        if truncated != "true" or not token or token in seen:
            raise _http.DownloadError("Incomplete S3 listing.")
        seen.add(token)
        params["continuation-token"] = token
