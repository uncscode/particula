"""Independent crystalline pressure data for compounds sharing C7H6O4."""

import hashlib
from xml.etree import ElementTree

import numpy as np
import polars as pl
from sheridan import R

XML_SHA = "a81ca064c67be0f64a925421c76d57755b0bff81666e1d865b7630c3ce7f2eda"


def measured(path):
    """Monte et al. 2010, ThermoML pure data only, convert kPa to Pa."""
    content = path.read_bytes()
    assert hashlib.sha256(content).hexdigest() == XML_SHA
    tree = ElementTree.fromstring(content)
    for node in tree.iter():
        node.tag = node.tag.split("}")[-1]
    names = {
        el.findtext("RegNum/nOrgNum"): el.findtext("sCommonName")[:3]
        for el in tree.findall("Compound")
        if el.findtext("sFormulaMolec") == "C7H6O4"
    }
    rows = []
    fusion = []
    for block in tree.findall("PureOrMixtureData"):
        org = block.findtext("Component/RegNum/nOrgNum")
        group = block.findtext("nPureOrMixtureDataNumber")
        label = block.findtext(".//ePropName")
        for ix, r in enumerate(block.findall("NumValues")):
            value = float(r.findtext("PropertyValue/nPropValue"))
            u = float(
                r.findtext(
                    "PropertyValue/CombinedUncertainty/nCombExpandUncertValue"
                )
            )
            common = dict(isomer=names[org], group=int(group), row=ix + 1)
            if label == "Vapor or sublimation pressure, kPa":
                rows.append(
                    dict(
                        **common,
                        t=float(r.findtext("VariableValue/nVarValue")),
                        pa=value * 1000,
                        u_pa=u * 1000,
                    )
                )
            else:
                fusion.append(
                    dict(**common, property=label, value=value, expanded=u)
                )
    return {"crystals": pl.DataFrame(rows), "fusion": pl.DataFrame(fusion)}


def predictions(source):
    """Straight-line extrapolation, separate from heat-capacity corrections."""
    data = source["crystals"]
    fusion = source["fusion"]
    rows = []
    for (name,), block in data.partition_by("isomer", as_dict=True).items():
        melt = fusion.filter(pl.col("isomer") == name).sort("group")
        for grouped, points in [
            (False, block),
            (True, block.group_by("t").agg(pl.col("pa").mean()).sort("t")),
        ]:
            t, p = points["t"].to_numpy(), points["pa"].to_numpy()
            slope, offset = np.polyfit(1 / t, np.log(p), 1)
            for temp in (298.0, 360.0, 374.0, 389.0):
                predicted = np.exp(offset + slope / temp)
                k = predicted * 154.12e6 / (R * temp)
                liquid = None
                if len(melt) == 2:
                    h, tm = melt["value"]
                    liquid = k * np.exp(h * 1000 / R * (1 / temp - 1 / tm))
                rows.append(
                    dict(
                        isomer=name,
                        grouped=grouped,
                        n=len(t),
                        lo=t.min(),
                        hi=t.max(),
                        h=-slope * R / 1000,
                        temp=temp,
                        pa=predicted,
                        k=k,
                        hypothetical_liquid=liquid,
                    )
                )
    return pl.DataFrame(rows).sort("isomer", "grouped", "temp")
