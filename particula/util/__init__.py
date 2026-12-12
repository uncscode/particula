"""
Import all the utility classes and functions, so they can be accessed from
'from particula import util'
"""

# pylint: disable=unused-import
# flake8: noqa
# pyright: basic

from importlib import import_module
from typing import TYPE_CHECKING

from particula.util.arbitrary_round import (
    get_arbitrary_round,
)
from particula.util import constants
from particula.util.machine_limit import (
    get_safe_exp,
    get_safe_log,
    get_safe_log10,
)
from particula.util.reduced_quantity import (
    get_reduced_self_broadcast,
    get_reduced_value,
)
from particula.util.refractive_index_mixing import (
    get_effective_refractive_index,
)
from particula.util.convert_dtypes import (
    get_coerced_type,
    get_dict_from_list,
    get_shape_check,
    get_values_of_dict,
)
from particula.util.convert_units import (
    get_unit_conversion,
)
from particula.util.colors import (
    TAILWIND,
)

from particula.util.validate_inputs import validate_inputs

if TYPE_CHECKING:
    from particula.util import chemical
    from particula.util.chemical import (
        get_chemical_search,
        get_chemical_surface_tension,
        get_chemical_vapor_pressure,
        get_chemical_stp_properties,
    )

__all__ = [
    "TAILWIND",
    "constants",
    "get_arbitrary_round",
    "get_chemical_search",
    "get_chemical_stp_properties",
    "get_chemical_surface_tension",
    "get_chemical_vapor_pressure",
    "get_coerced_type",
    "get_dict_from_list",
    "get_effective_refractive_index",
    "get_reduced_self_broadcast",
    "get_reduced_value",
    "get_safe_exp",
    "get_safe_log",
    "get_safe_log10",
    "get_shape_check",
    "get_unit_conversion",
    "get_values_of_dict",
    "validate_inputs",
]


def __getattr__(name: str):
    """Load external property backends only on chemical utility access."""
    if name == "chemical":
        return import_module("particula.util.chemical")
    if name in __all__ and name.startswith("get_chemical_"):
        return getattr(import_module("particula.util.chemical"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
