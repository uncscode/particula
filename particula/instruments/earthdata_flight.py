"""Process local ICARTT observations from NASA aerosol flight campaigns."""

import re
from pathlib import Path

import numpy as np
import polars as pl

from particula.citations._collection import mark
from particula.data.measurement import Measurement
from particula.data.profile import digest
from particula.data.sources.earthdata_catalog import aerosol_products
from particula.instruments._icartt import read_flight_table

# Match the internal mission declaration and a distinctive science channel.
_STREAMS = {
    "ATom": (
        ("BC_mass_90_550_nm", "sp2", "ATom_SP2_Instrument_Data_1672"),
        *(
            (field, "palms", "ATom_PALMS_Instrument_Data_1733")
            for field in (
                "OrgMass_PALMS",
                "SulfOrgNitFrac_PALMS",
                "SulfOrgNitMass_PALMS",
            )
        ),
    ),
    "ACTIVATE": tuple(
        (field, instrument, "ACTIVATE_Aerosol_AircraftInSitu_Falcon_Data")
        for field, instrument in (
            ("Sodium", "pils"),
            ("Org_Ave_IsoK_STP", "ams"),
            ("N_CCN_stdPT", "ccn"),
            ("CNgt3nm", "cpc"),
            ("Sc550_total", "nephelometer_psap"),
            ("LAS_Bin01", "las"),
            ("SMPS_Bin01", "smps"),
        )
    ),
    "FIREX-AQ": (
        ("ext_dry_532", "crd_pas", "FIREXAQ_Aerosol_AircraftInSitu_DC8_Data"),
        (
            "dNdlogDp_UHSAS_1_TD",
            "uhsas",
            "FIREXAQ_Aerosol_AircraftInSitu_DC8_Data",
        ),
    ),
    "CAMP2Ex": (
        ("APS_Bin01", "aps", "CAMP2Ex_Aerosol_AircraftInSitu_P3_Data"),
    ),
    "KORUS-AQ": (
        ("APS_bin01_stdPT", "aps", "KORUSAQ_Aerosol_AircraftInSitu_DC8_Data"),
    ),
    "ORACLES": (
        ("SPP200_CH1", "pcasp", "ORACLES_Aerosol_AircraftInSitu_Data"),
    ),
}

_MEASUREMENTS = {
    "cpc": "instrument.cpc",
    "ccn": "instrument.ccn",
    "aps": "instrument.aps",
    "smps": "instrument.smps",
    "pcasp": "instrument.pcasp",
    "uhsas": "instrument.uhsas",
    "las": "instrument.las",
    "sp2": "instrument.atom.sp2",
    "palms": "instrument.atom.palms",
}
_BIN_PATTERNS = {
    "aps": r"APS_[Bb]in(\d+)(?:_stdPT)?",
    "las": r"LAS_Bin(\d+)",
    "smps": r"SMPS_Bin(\d+)",
    "uhsas": r"dNdlogDp_UHSAS_(\d+)_TD",
    "pcasp": r"SPP200_CH(\d+)",
}
_UNITS = {
    "ng std m-3": ("kg/m^3", 1e-12),
    "ug stdm-3": ("kg/m^3", 1e-9),
    "microgram_per_standard_cubic_meter": ("kg/m^3", 1e-9),
    "Mm-1": ("m^-1", 1e-6),
    "#/cm^3": ("m^-3", 1e6),
    "#/cm3": ("m^-3", 1e6),
    "cm-3": ("m^-3", 1e6),
    "um2/cm3": ("m^2/m^3", 1e-6),
    "um3/cm3": ("m^3/m^3", 1e-12),
    "um": ("m", 1e-6),
    "L/min": ("m^3/s", 1e-3 / 60),
}


def _profile(table):
    """Identify the campaign and instrument from headers and channels."""
    for mission, streams in _STREAMS.items():
        if mission.casefold() in table.manifest["campaign"].casefold():
            for anchor, instrument, name in streams:
                if anchor in table.names:
                    product = next(
                        p for p in aerosol_products() if p.short_name == name
                    )
                    return instrument, product
    raise ValueError(
        "Unsupported Earthdata flight campaign or instrument channels"
    )


def _centers(descriptions):
    """Extract the reported bin-center diameters in nanometres."""
    centers = []
    for text in descriptions:
        match = re.search(r"bin center\s*(?:EQ\s*)?([\d.]+)\s*nm", text, re.I)
        if not match:
            raise ValueError("Missing instrument bin-center diameter in nm")
        centers.append(float(match[1]))
    return np.asarray(centers)


def _grid(table, instrument, indices):
    """Build the diameter grid and record its bin-width convention."""
    descriptions = [table.descriptions[i] for i in indices]
    notes = "\n".join(table.manifest["source_comments"])
    basis = {"aps": "aerodynamic", "smps": "electrical_mobility"}.get(
        instrument, "optical"
    )
    axis = {
        "name": "diameter",
        "basis": basis,
        "output_unit": "m",
        "source_unit": "um" if instrument == "pcasp" else "nm",
    }
    grid = {"axes": [axis]}
    if instrument in {"las", "smps"}:

        def declared(key):
            """Convert header diameters from nanometres to metres."""
            items = table.comments[key].split(",")
            return np.array([float(x) for x in items]) * 1e-9

        centers = declared("Mid points")
        bounds = np.column_stack(
            (declared("Lower Bounds"), declared("Upper Bounds"))
        )
        grid["bounds_m"] = bounds.tolist()
    elif instrument == "pcasp":
        pairs = []
        for description in descriptions:
            limits = re.search(r"range ([\d.]+) um to ([\d.]+) um", description)
            if not limits:
                raise ValueError("Missing PCASP optical bin bounds")
            pairs.append([float(limits[1]), float(limits[2])])
        bounds = np.asarray(pairs) * 1e-6
        centers = np.sqrt(bounds[:, 0] * bounds[:, 1])
        grid["bounds_m"] = bounds.tolist()
    else:
        centers_nm = _centers(descriptions)
        centers = centers_nm * 1e-9
        if instrument == "aps":
            if not all(v in notes for v in ("1000 nm", "0.05", "0.1")):
                raise ValueError("Missing APS logarithmic bin-width definition")
            grid["log10_bin_width"] = np.where(
                centers_nm < 1000, 0.05, 0.1
            ).tolist()
            grid["edge_convention"] = (
                "archive widths below and above 1 micrometre"
            )
        else:
            if "DlogDp varies" not in notes:
                raise ValueError("Missing UHSAS bin-width convention")
            logd = np.log10(centers)
            edges = np.r_[
                logd[0] - (logd[1] - logd[0]) / 2,
                (logd[:-1] + logd[1:]) / 2,
                logd[-1] + (logd[-1] - logd[-2]) / 2,
            ]
            grid["log10_bin_width"] = np.diff(edges).tolist()
            grid["edge_convention"] = (
                "geometric midpoint edges with extrapolated ends"
            )
    if len(centers) != len(indices):
        raise ValueError("Channel count differs from instrument diameter grid")
    grid["coordinates"] = {"diameter": centers.tolist()}
    return grid


def _spectrum(table, instrument, indices):
    """Normalize spectral channels to number per m³ per decade of diameter."""
    grid = _grid(table, instrument, indices)
    units = [table.descriptions[i].split(",")[1].strip() for i in indices]
    if not all(u.startswith(("#/cm3", "#/cm^3")) for u in units):
        raise ValueError("Unexpected spectrum concentration units")
    grid_id = digest(grid)
    values = table.values[:, indices] * 1e6
    if instrument == "pcasp":
        bounds = np.asarray(grid["bounds_m"])
        values /= np.log10(bounds[:, 1] / bounds[:, 0])
    spec = {
        "name": "dNdlogDp",
        "quantity": "number_per_log10_diameter",
        "axis": grid["axes"][0],
        "source_quantity": "number_per_bin"
        if instrument == "pcasp"
        else "number_per_log10_diameter",
        "source_unit": units[0],
        "output_unit": "m^-3",
        "qc_variable": "qc_spectrum",
        "qc_per_bin": True,
        "source_channels": [table.names[i] for i in indices],
    }
    columns = [
        pl.Series("dNdlogDp", values.ravel(), nan_to_null=True).reshape(
            values.shape
        ),
        pl.Series(
            "qc_spectrum", table.flags[:, indices].ravel(), dtype=pl.Int64
        ).reshape(values.shape),
        pl.lit(grid_id).alias("grid_id"),
    ]
    return spec, {grid_id: grid}, columns


def read_earthdata_flight(path: str | Path) -> Measurement:
    """Load an instrument time series or size spectrum from a NASA campaign.

    Args:
        path: Local ICARTT file from a supported campaign instrument.

    Returns:
        A measurement with UTC scan times, source-named scalar columns and
        field-level QC. Size spectra use the instrument's diameter basis
        and m⁻³ per decade of diameter. The profile records output units
        and original descriptions. Inlet and reference conditions follow
        the source file.

    Raises:
        ValueError: The campaign, instrument channels or grid are unsupported.
    """
    table = read_flight_table(path)
    instrument, product = _profile(table)
    fields: list[dict] = []
    columns = []
    grids = {}
    profile = {"id": instrument, "fields": fields}
    indices: list[int] = []
    pattern = _BIN_PATTERNS.get(instrument)
    for i, (name, description) in enumerate(
        zip(table.names, table.descriptions, strict=True)
    ):
        if pattern and (match := re.fullmatch(pattern, name)):
            if int(match[1]) != len(indices) + 1:
                raise ValueError(
                    "Unordered or missing flight spectrum channels"
                )
            indices.append(i)
            continue
        unit = description.split(",")[1].strip()
        if unit.endswith("_micrograms_per_standard_cubic_meter"):
            out, factor = "kg/m^3", 1e-9
        else:
            out, factor = _UNITS.get(unit, (unit, 1.0))
        qc = "qc_" + name
        fields.append(
            {
                "name": name,
                "quantity": name,
                "source_unit": unit,
                "output_unit": out,
                "source_description": description,
                "qc_variable": qc,
                "dtype": "float64",
            }
        )
        columns.extend(
            [
                pl.Series(name, table.values[:, i] * factor, nan_to_null=True),
                pl.Series(qc, table.flags[:, i], dtype=pl.Int64),
            ]
        )
    if indices:
        spec, grids, spectral_columns = _spectrum(table, instrument, indices)
        profile["spectrum"] = spec
        columns.extend(spectral_columns)
    result = table.product(
        profile,
        grids,
        columns,
        parser_version="earthdata-flight-1",
        collection_id=product.collection_id,
        version=product.version,
        citation=f"https://cmr.earthdata.nasa.gov/search/concepts/{product.collection_id}.html",
    )
    if instrument in _MEASUREMENTS:
        mark(_MEASUREMENTS[instrument])
    if indices:
        if spec["source_quantity"] == "number_per_bin":
            mark("instrument.normalize")
        else:
            mark("instrument.per_decade")
        if instrument == "uhsas":
            mark("instrument.uhsas.widths")
    return result
