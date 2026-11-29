"""Check the packaged catalog and its version-specific CMR identifiers."""

import re

from particula.data.sources.earthdata_catalog import aerosol_products


def test_aerosol_products():
    """Keep each version and sample traceable to one collection."""
    products = aerosol_products()
    assert len({p.collection_id for p in products}) == len(products) == 40
    assert len({(p.short_name, p.version) for p in products}) == len(products)
    for p in products:
        assert re.fullmatch(r"C\d+-[A-Z0-9_]+", p.collection_id)
        assert re.fullmatch(r"G\d+-[A-Z0-9_]+", p.sample_granule)
        assert p.sample_granule.split("-")[1] == p.collection_id.split("-")[1]
        assert p.sample_start and p.sample_asset and p.target and p.geometry
    maiac = next(p for p in products if p.short_name == "MCD19A2")
    assert maiac.version == "061"
