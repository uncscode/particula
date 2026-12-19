"""Pair validated EarthCARE ATLID observations in ESA MAAP's STAC catalog.

See https://catalog.maap.eo.esa.int/doc/examples/ESAMAAP_ecdataaccess.html
for public discovery and EO Sign In access to the original HDF5 assets.
"""

import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import urlencode

import numpy as np

from particula.data.sources import _http, auth
from particula.data.sources.nexrad import _utc
from particula.data.sources.usgs_3dep import _bounds

_CATALOG = "https://catalog.maap.eo.esa.int"
_COLLECTION = "EarthCAREL2Validated_MAAP"
_TERMS = (
    "https://earth.esa.int/eogateway/documents/20142/1564626/"
    "Terms-and-Conditions-for-the-use-of-ESA-Data.pdf"
)
_EBD = "ATL_EBD_2A"
_TC = "ATL_TC__2A"
_ID = re.compile(
    r"ECA_EX([A-Z]{2})_(ATL_EBD_2A|ATL_TC__2A)_(\d{8}T\d{6}Z)_"
    r"\d{8}T\d{6}Z_(\d{5})([A-H])",
    re.ASCII,
)


@dataclass(frozen=True)
class EarthcareAsset:
    """One original HDF5 product identified by its full ESA processing ID.

    Attributes:
        product_id: ESA identifier including baseline, sensing and processing
            timestamps, orbit and frame.
        size_bytes: Advertised file length, if supplied.
        doi: ESA product DOI for citation.
        checksum: Optional STAC file checksum in hexadecimal multihash form.
    """

    product_id: str
    size_bytes: int | None
    doi: str
    checksum: str | None = None

    def __post_init__(self) -> None:
        """Reject unsafe filenames, invalid lengths and unsupported digests."""
        if not _ID.fullmatch(self.product_id):
            raise ValueError("Expected an EarthCARE ATLID Level 2A product ID.")
        if self.size_bytes is not None and (
            type(self.size_bytes) is not int or self.size_bytes <= 0
        ):
            raise ValueError("Invalid EarthCARE HDF5 size.")
        if self.checksum is not None and not re.fullmatch(
            r"1220[0-9a-fA-F]{64}|d50110[0-9a-fA-F]{32}", self.checksum
        ):
            raise ValueError("Unsupported EarthCARE file checksum.")

    @property
    def filename(self) -> str:
        """Return the provider's original HDF5 basename."""
        return self.product_id + ".h5"

    @property
    def url(self) -> str:
        """Reconstruct the verified ESA data URL from the product ID."""
        name = self.product_id
        baseline, kind, sensing, _, _ = _ID.findall(name)[0]
        return (
            f"{_CATALOG}/data/earthcare-pdgs-01/EarthCARE/{kind}/"
            f"{baseline}/{sensing[:4]}/{sensing[4:6]}/{sensing[6:8]}/"
            f"{name}/{name}/{self.filename}"
        )


@dataclass(frozen=True)
class EarthcarePair:
    """Two matched ATLID products and their shared observation metadata.

    Attributes:
        extinction: Extinction, backscatter and depolarization product.
        classification: Target classification product.
        orbit: Absolute orbit number.
        frame: One orbital segment, A through H.
        baseline: Common two-letter ESA processing baseline.
        start: Frame sensing start in ISO UTC.
        end: Frame sensing end in ISO UTC.
        bbox: Requested west, south, east and north bounds in degrees.
        terms: ESA terms for reuse of the two products.
    """

    extinction: EarthcareAsset
    classification: EarthcareAsset
    orbit: int
    frame: str
    baseline: str
    start: str
    end: str
    bbox: tuple[float, float, float, float]
    terms: str = _TERMS

    def __post_init__(self) -> None:
        """Check both product IDs against the selection, including replay."""
        start = _utc(self.start)
        if start >= _utc(self.end) or self.terms != _TERMS:
            raise ValueError("Invalid EarthCARE coverage or terms.")
        object.__setattr__(self, "bbox", _bounds(self.bbox))
        for asset, kind in (
            (self.extinction, _EBD),
            (self.classification, _TC),
        ):
            match = _ID.fullmatch(asset.product_id)
            if not match or match.groups() != (
                self.baseline,
                kind,
                start.strftime("%Y%m%dT%H%M%SZ"),
                f"{self.orbit:05d}",
                self.frame,
            ):
                raise ValueError("EarthCARE product does not match this frame.")

    @classmethod
    def from_dict(cls, record: dict) -> "EarthcarePair":
        """Restore a saved search result without repeating the catalog query."""
        try:
            fields = dict(record)
            for key in ("extinction", "classification"):
                fields[key] = EarthcareAsset(**fields[key])
            return cls(**fields)
        except (KeyError, TypeError) as exc:
            raise ValueError("Invalid saved EarthCARE pair.") from exc


def _items(first, stop, bounds):
    query = urlencode(
        {
            "collections": _COLLECTION,
            "datetime": f"{first.isoformat()}/{stop.isoformat()}".replace(
                "+00:00", "Z"
            ),
            "bbox": ",".join(map(str, bounds)),
            "limit": 100,
        },
        safe=",:/",
    )
    url = f"{_CATALOG}/catalogue/search?{query}"
    seen = set()
    while url:
        if url in seen or not url.startswith(f"{_CATALOG}/catalogue/search?"):
            raise _http.DownloadError("Invalid EarthCARE pagination link.")
        seen.add(url)
        page = _http.json_response(url)
        features = page.get("features")
        if not isinstance(features, list):
            raise _http.DownloadError("Expected an EarthCARE feature list.")
        yield from features
        url = next(
            (link["href"] for link in page["links"] if link["rel"] == "next"),
            None,
        )


def _sensing_time(instant: datetime) -> str:
    """Keep MAAP's millisecond format unless finer precision is needed."""
    precision = "microseconds" if instant.microsecond % 1000 else "milliseconds"
    return instant.isoformat(timespec=precision).replace("+00:00", "Z")


def search_earthcare(
    start: str | datetime, end: str | datetime, *, bbox: Sequence[float]
) -> list[EarthcarePair]:
    """Discover validated ATLID pairs intersecting a region and time interval.

    Args:
        start: Inclusive timezone-aware instant or ISO timestamp.
        end: Exclusive timezone-aware instant or ISO timestamp.
        bbox: West, south, east, north in degrees. Split at the dateline.

    Returns:
        Complete pairs ordered by sensing time, orbit, frame and baseline.
        A single product or a baseline mismatch cannot form a pair. Catalog
        footprints select frames. The reader filters individual profiles.

    Raises:
        ValueError: Invalid interval, bounds or inconsistent product metadata.
        DownloadError: Incomplete response or ambiguous processing revisions.
    """
    first, stop = _utc(start), _utc(end)
    if first >= stop:
        raise ValueError("Supply an increasing EarthCARE interval.")
    bounds = _bounds(bbox)
    groups: dict[tuple, dict[str, EarthcareAsset]] = {}
    try:
        for item in _items(first, stop, bounds):
            props = item["properties"]
            kind = props.get("product:type")
            if kind is None and _ID.fullmatch(item["id"]):
                raise _http.DownloadError(
                    "Incomplete EarthCARE catalog record."
                )
            if kind not in (_EBD, _TC):
                continue
            begin = _utc(props["start_datetime"])
            finish = _utc(props["end_datetime"])
            if begin >= stop or finish <= first:
                continue
            orbit = props["sat:absolute_orbit"]
            frame = props["grid:code"].split("-")[-1]
            baseline = props["version"]
            data = item["assets"]["enclosure_h5"]
            asset = EarthcareAsset(
                item["id"],
                data.get("file:size"),
                props["sci:doi"],
                data.get("file:checksum"),
            )
            if (
                item["collection"] != _COLLECTION
                or props["grid:code"] != f"WRS-{orbit}-{frame}"
                or data["file:local_path"] != asset.filename
                or data["href"] != asset.url
            ):
                raise ValueError("Unexpected EarthCARE science asset.")
            group = groups.setdefault(
                (begin, finish, orbit, frame, baseline), {}
            )
            if group.setdefault(kind, asset) != asset:
                raise _http.DownloadError(
                    "Ambiguous EarthCARE processing revision."
                )
    except (KeyError, TypeError, AttributeError) as exc:
        raise _http.DownloadError(
            "Incomplete EarthCARE catalog record."
        ) from exc
    return [
        EarthcarePair(
            group[_EBD],
            group[_TC],
            orbit,
            frame,
            baseline,
            _sensing_time(begin),
            _sensing_time(finish),
            bounds,
        )
        for (begin, finish, orbit, frame, baseline), group in sorted(
            groups.items()
        )
        if _EBD in group and _TC in group
    ]


def _hdf5():
    try:
        import h5py
    except ImportError:
        raise ValueError(
            "Install the reader with particula[earthcare]."
        ) from None
    return h5py


def _check_identity(handle, asset, *, check_size):
    # Only the fixed header identifies this product. Other header entries
    # can describe files used to produce it.
    path = "HeaderData/FixedProductHeader/File_Name"
    if path not in handle:
        raise ValueError("Missing EarthCARE product name in HDF5 header.")
    parts = np.asarray(handle[path][...]).astype(str).ravel()
    value = "".join(parts).strip().removesuffix(".h5")
    if value != asset.product_id:
        raise ValueError("EarthCARE header differs from selected product.")
    if (
        check_size
        and asset.size_bytes is not None
        and Path(handle.filename).stat().st_size != asset.size_bytes
    ):
        raise ValueError("EarthCARE file size differs from catalog.")


def download_earthcare(
    pair: EarthcarePair, directory: str | Path
) -> tuple[Path, Path]:
    """Retrieve the two ESA originals with an EO Sign In MAAP access token.

    Args:
        pair: Selected catalog pair, optionally restored from saved JSON.
        directory: Destination for original filenames and SHA-256 receipts.

    Returns:
        Extinction and classification paths, in that order. Each verified
        original has its own receipt, even if the second transfer fails.
        One access token covers both transfers. Retry the pair if it expires.

    Raises:
        ValueError: The optional HDF5 reader is missing.
        CredentialError: Missing MAAP access token.
        DownloadError: Archive access, content, size or digest check failed.
    """
    h5py = _hdf5()
    token = auth._credential("earthcare").token

    def fetch(asset: EarthcareAsset) -> Path:
        def inspect(path: Path, _digest: str) -> dict:
            try:
                with h5py.File(path, "r") as handle:
                    _check_identity(handle, asset, check_size=False)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise _http.DownloadError(
                    "Invalid EarthCARE HDF5 file or product identity."
                ) from exc
            return {}

        checksum = (asset.checksum or "").lower()
        return _http.download(
            asset.url,
            Path(directory) / asset.filename,
            headers={"Authorization": f"Bearer {token}"},
            size=asset.size_bytes,
            expected_sha256=checksum[4:]
            if checksum.startswith("1220")
            else None,
            expected_md5=checksum[6:]
            if checksum.startswith("d50110")
            else None,
            record_etag=True,
            inspect_file=inspect,
            source={
                "provider": "earthcare",
                "collection": _COLLECTION,
                "product_id": asset.product_id,
                "url": asset.url,
                "pair": asdict(pair),
            },
        )

    return fetch(pair.extinction), fetch(pair.classification)
