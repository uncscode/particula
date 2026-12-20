"""Trace operator dependencies for exact decks without reading other rows.

A saved lock can contain just one reaction. References below describe the
pinned source, whether or not the referenced rows are in the selection.
"""

import re

from particula.dynamics.chemistry.catalog.camx import CB6R5, SR_CB05
from particula.dynamics.chemistry.catalog.readers import NUMBER, number

_CRACMM2 = "bc25a5641e2bf741dbc7cb75ec5fbef74324c894fe91be104a0531711ffbc300"
_CMAQ = {
    "url": (
        "https://raw.githubusercontent.com/USEPA/CMAQ/5.5/CCTM/src/MECHS/"
        "cracmm2/RXNS_FUNC_MODULE.F90"
    ),
    "sha256": (
        "bb5ba01136466e5f235a7be5ed95a8b29e8f26a521ea915a96a2766736344778"
    ),
    "pressure_unit": "atm",
}
_CAMX = {
    "url": (
        "https://raw.githubusercontent.com/wcd940816/camx7.2modified/"
        "dc4351b4dd5499cc53fc230317875ab831772473/src.v7.20/CAMx/exptbl.f"
    ),
    "sha256": (
        "8b90d20492b9ec10393025eb55c9962178aa4d2133a1889a9d589c426624cecc"
    ),
    "lines": "10-19, 88-152",
    "pressure_unit": "mb",
}
_PMCAMX = {
    "url": "https://zenodo.org/records/4071362",
    "member": "PMCAMx-SR_v1.0/PMCAMx-SR-CB05/exptbl.f",
    "sha256": (
        "246ce91ea4d09ceeb3faef66a38a4d08bac1647087cde0425e5757979c56fa9e"
    ),
    "lines": "10-18, 50-53, 74-126",
    "pressure_unit": "mb",
}


def _cmaq(row):
    """Trace CRACMM2 pressure, wet air and equilibrium references."""
    expr = row["raw_expression"]
    if row["label"] == "HAL_Ozone":
        return dict(
            **_CMAQ,
            name="%H",
            lines="148-160, 228-234, 271, 357-366",
            condition="LSUNLIGHT and SEAWATER > 0.001",
            direct_pressure=True,
            temperature=None,
            density=None,
            references=[],
        )
    reverse = re.search(r"\*E<(\w+)>", expr)
    if not reverse and "&" not in expr:
        return None
    # All four reverse rates refer to falloff reactions in this mechanism.
    name = row["equation"].partition("%")[2].strip()
    thermal = any(number(t) for t in re.findall(rf"[@^]\s*({NUMBER})", expr))
    return dict(
        **_CMAQ,
        name="*E" if reverse else "%" + name if name else "falloff",
        lines="228-252, 368-379, 403-511, 626-629, 697-712",
        direct_pressure=False,
        temperature="CMAQ thermal terms" if thermal else None,
        density="wet air number density CAIR",
        references=[reverse[1]] if reverse else [],
        reference_unit="1/ppm/min" if reverse else None,
    )


def _deck(row):
    """Separate source temperature terms from host table density scaling."""
    kind = row["metadata"].get("rate_type")
    if kind not in {"4", "5", "6", "7"}:
        return None
    pm = row["source"] == "pmcamx"
    values = row["raw_expression"].split()[3:]
    references = []
    density = True
    temperature = "temperature terms in pinned deck"
    if kind == "5":
        # The CB6r5 deck has only two nested references. All terminal
        # rows have nonzero temperature terms. Only 54 and 55 use falloff.
        first = str(int(number(values[0])))
        references = [first]
        if first in {"62", "63"}:
            references.append({"62": "54", "63": "55"}[first])
        density = references[-1] in {"54", "55"}
        temperature = "inherited from rate " + references[-1]
    elif kind == "7" and not any(number(values[i]) for i in (1, 2, 5, 6)):
        temperature = None
    # In this exact CAMx deck every type 5 reference has the same order
    # as its referring channel. The table basis differs from source units.
    order = row["metadata"]["kinetic_order"]
    return dict(
        **(_PMCAMX if pm else _CAMX),
        name=f"type {kind}",
        direct_pressure=pm and kind == "6",
        temperature=temperature,
        density="air number density in the host afm factor"
        if density
        else None,
        references=references,
        reference_unit={1: "1/h", 2: "1/ppm/h"}[order] if references else None,
        table="host ppm/hour table uses pressure (mb) and temperature (K)",
    )


def pinned_operator(row, digest):
    """Attach only evidence that belongs to the selected primary file."""
    source = row["source"]
    if source == "cmaq" and digest == _CRACMM2:
        return _cmaq(row)
    if (source, digest) in {("camx", CB6R5), ("pmcamx", SR_CB05)}:
        return _deck(row)
    return None
