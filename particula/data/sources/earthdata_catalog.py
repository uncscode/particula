"""Version-pinned NASA aerosol collections for the public CMR granule search."""

import csv
from dataclasses import dataclass
from functools import cache
from importlib.resources import files


@dataclass(frozen=True)
class EarthdataAerosolProduct:
    """One collection with its primary geometry, science target and sample.

    The sample identifies one published granule and one of its data assets.
    A multi-instrument collection can contain additional geometries or fields.
    Use collection_id with search_earthdata for unambiguous discovery.
    """

    short_name: str
    version: str
    collection_id: str
    instrument: str
    geometry: str
    target: str
    research_use: str
    sample_granule: str
    sample_start: str
    sample_asset: str


@cache
def aerosol_products() -> tuple[EarthdataAerosolProduct, ...]:
    """List the version-pinned aerosol collections bundled with Particula.

    Returns:
        Cached tuple of catalog entries in file order. Each entry supplies
        a collection ID for discovery and a sample granule ID for download.
        Reading the catalog requires no credentials or network connection.
    """
    path = files(__package__).joinpath("earthdata_aerosol.csv")
    with path.open("r", encoding="utf-8") as stream:
        return tuple(
            EarthdataAerosolProduct(**row) for row in csv.DictReader(stream)
        )
