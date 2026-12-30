"""Get selected thermodynamic properties at 298.15 K and 101325 Pa."""

from typing import Dict

from particula._citation_guard import seen_marks, unqualified

from . import thermo_import
from .thermo_import import Chemical


def get_chemical_stp_properties(identifier: str) -> Dict[str, float]:
    """Query Thermo at 298.15 K and 101325 Pa.

    Args:
        identifier: Name, formula or CAS number accepted by ``Chemical``.

    Returns:
        Molar mass (kg/mol), density (kg/m³), surface tension (N/m),
        vapor pressure (Pa) and identifying metadata. Some properties
        can be unavailable for the selected chemical.

    References:
        - [Thermo Chemical](https://thermo.readthedocs.io/thermo.chemical.html)
    """
    result = _properties(identifier)
    if (
        seen_marks() is not None
        and Chemical is thermo_import.Chemical
        and type(identifier) is str
    ):
        from particula.citations._collection import mark

        mark("util.chemical.properties")
    return result


@unqualified
def _properties(identifier):
    """Isolate backend evaluation until the complete record is returned."""
    if Chemical is None:
        raise ImportError(
            "The 'thermo' package is required. "
            'Please install it using pip install "particula[thermo]".'
        )

    chem = Chemical(identifier, T=298.15, P=101325)

    return {
        "molar_mass": chem.MW / 1e3,  # kg/mol
        "density": chem.rho,  # kg/m³
        "surface_tension": chem.sigma,  # N/m
        "pure_vapor_pressure": chem.Psat,  # Pa
        "cas_number": chem.CAS,  # CAS number
        "name": chem.name,  # Chemical name
        "smiles": chem.smiles,  # SMILES representation
        "formula": chem.formula,  # Chemical formula
        "pubchem_id": chem.PubChem,  # PubChem ID
    }  # type: ignore
