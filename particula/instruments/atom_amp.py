"""Decode ATom AMP flight products (https://doi.org/10.3334/ORNLDAAC/1671)."""

import re
from pathlib import Path

import polars as pl

from particula.citations._collection import mark
from particula.data.measurement import Measurement
from particula.data.profile import digest
from particula.instruments._icartt import read_flight_table

# SI conversions at the archive's reference air volume.
_QUANTITIES = {
    "N": ("number_concentration", "cm^-3", "m^-3", 1e6),
    "S": ("surface_area_concentration", "um^2/cm^3", "m^2/m^3", 1e-6),
    "V": ("volume_concentration", "um^3/cm^3", "m^3/m^3", 1e-12),
    "calc_ext": ("calculated_extinction", "Mm^-1", "m^-1", 1e-6),
    "asymmetry": ("calculated_asymmetry_parameter", "1", "1", 1.0),
}
_MODES = {
    "nucl": (2.7, 12),
    "aitken": (12, 60),
    "accum": (60, 500),
    "coarse": (500, 4800),
    "fine": (2.7, 500),
}


def _spectrum(names, descriptions, comments, values, flags):
    """Decode the 66 dry optical bins and their per-channel detection flags."""
    expected = [f"dNdlogDp_dry_{i}_AMP" for i in range(1, 67)]
    width = re.search(
        r"dlogDp is a constant (\d+\.\d+)\b", comments.get("OTHER_COMMENTS", "")
    )
    if (
        names != expected
        or width is None
        or float(width[1]) != 0.05
        or "273.15K and 1013 hPa" not in comments["DATA_INFO"]
    ):
        raise ValueError("Unsupported AMP spectrum grid or reference volume")
    centers = []
    for text in descriptions:
        match = re.search(
            r"amm_sulf_equivalent_optical_diameter_at_([\d.]+)nm_AMP$", text
        )
        if not match or "#/cm3" not in text or "per_dlog10Dp" not in text:
            raise ValueError("Invalid AMP channel units or optical diameter")
        centers.append(float(match[1]) * 1e-9)
    axis = {
        "name": "diameter",
        "basis": "optical",
        "source_unit": "nm",
        "output_unit": "m",
    }
    grid = {
        "axes": [axis],
        "coordinates": {"diameter": centers},
        "log10_bin_width": 0.05,
        "channels_per_decade": 20,
        "edge_convention": "reported log10 width with rounded centers",
    }
    spec = {
        "name": "dNdlogDp_dry",
        "quantity": "number_per_log10_diameter",
        "source_unit": "cm^-3",
        "output_unit": "m^-3",
        "axis": axis,
        "qc_variable": "qc_spectrum",
        "qc_per_bin": True,
        "dtype": "float64",
    }
    grid_id = digest(grid)
    shape = values.shape
    columns = [
        pl.Series(
            spec["name"], (values * 1e6).ravel(), nan_to_null=True
        ).reshape(shape),
        pl.Series("qc_spectrum", flags.ravel(), dtype=pl.Int64).reshape(shape),
        pl.lit(grid_id).alias("grid_id"),
    ]
    return (
        {"id": "atom_amp_sd", "fields": [], "spectrum": spec},
        {grid_id: grid},
        columns,
    )


def _integrated(names, descriptions, comments, values, flags):
    """Convert AMP mode integrals and optical quantities to SI units."""
    if (
        "#/cm^3, um^2/cm^3, um^3/cm^3 at 1013 hPa and 0 Celsius"
        not in comments["DATA_INFO"]
        or "Mm^-1 for extinction" not in comments["DATA_INFO"]
    ):
        raise ValueError("Unsupported AMP integrated units or reference volume")
    fields = []
    columns = []
    for i, (name, description) in enumerate(
        zip(names, descriptions, strict=True)
    ):
        match = re.fullmatch(
            r"(N|S|V)_(nucl|aitken|accum|coarse|fine)_AMP", name
        )
        optical = re.fullmatch(r"(calc_ext|asymmetry)_(\d+)_AMP", name)
        if match:
            kind = match[1]
            context = {"diameter_range_nm": list(_MODES[match[2]])}
        elif optical:
            kind = optical[1]
            context = {"wavelength_nm": int(optical[2])}
        else:
            raise ValueError(f"Unsupported AMP field {name}")
        quantity, unit, output, factor = _QUANTITIES[kind]
        qc = "qc_" + name
        fields.append(
            {
                "name": name,
                "quantity": quantity,
                "source_unit": unit,
                "output_unit": output,
                "dtype": "float64",
                "qc_variable": qc,
                "source_description": description,
                **context,
            }
        )
        columns.extend(
            [
                pl.Series(name, values[:, i] * factor, nan_to_null=True),
                pl.Series(qc, flags[:, i], dtype=pl.Int64),
            ]
        )
    return {"id": "atom_amp_n", "fields": fields}, {}, columns


def read_atom_amp(path: str | Path) -> Measurement:
    """Read dry size spectra or integrated properties from one ATom flight.

    Args:
        path: Local AMP SDAerosol or NAerosol ICARTT file.

    Returns:
        An optical number spectrum in m⁻³ per decade of ammonium-sulfate
        equivalent diameter, or a scalar measurement with SI mode integrals
        and calculated optics. Both retain UTC scan times, detection flags
        and the reference air conditions (273.15 K and 101300 Pa).

    Raises:
        ValueError: The header, units, channels or diameter grid are
            incompatible with the supported AMP products.
    """
    table = read_flight_table(path)
    if (
        "ATom" not in table.manifest["campaign"]
        or table.manifest["time_axis"] != "Time_UTC_AMP, seconds since midnight"
    ):
        raise ValueError("Unrecognized ATom AMP flight header or UTC axis")
    decode = (
        _spectrum if table.names[0].startswith("dNdlogDp_") else _integrated
    )
    profile, grids, columns = decode(
        table.names,
        table.descriptions,
        table.comments,
        table.values,
        table.flags,
    )
    result = table.product(
        profile,
        grids,
        columns,
        parser_version="atom-amp-1",
        collection_id="C3012767955-ORNL_CLOUD",
        citation="https://doi.org/10.3334/ORNLDAAC/1671",
        reference_temperature_k=273.15,
        reference_pressure_pa=101300,
        diameter_calibration="dry ammonium sulfate optical equivalent",
    )
    if "spectrum" in profile:
        mark("instrument.amp.spectrum")
        mark("instrument.per_decade")
    else:
        mark("instrument.amp.integrated")
    return result
