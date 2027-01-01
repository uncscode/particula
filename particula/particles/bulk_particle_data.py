"""Warm-cloud moments on a dry-air mass basis.

The Kessler (1969) layout carries cloud and rain water. The two-moment
layout of Seifert and Beheng (2001, doi:10.1016/S0169-8095(01)00126-0)
also carries drop numbers. Both store intensive values per kg of dry air.
Multiply a field by the box's dry air mass to recover kg or counts.
The layouts describe storage only. Process parameters such as a drop mass
cutoff belong to the scheme using the data.

Examples:
    >>> import numpy as np
    >>> from particula.particles.bulk_particle_data import (
    ...     BulkLayout, BulkParticleData,
    ... )
    >>> cloud = BulkParticleData(
    ...     layout=BulkLayout.for_profile("kessler1969"),
    ...     volume=np.array([0.5, 2.0]),
    ...     dry_air_mass=np.array([0.6, 1.8]),
    ...     values={("mass", "cloud"): np.array([0.001, 0.002]),
    ...             ("mass", "rain"): np.zeros(2)},
    ... )
    >>> ("number", "rain") in cloud.values
    False
    >>> cloud.values["mass", "rain"].tolist()
    [0.0, 0.0]
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import ClassVar, Literal

import numpy as np
from numpy.typing import NDArray

_FieldKey = tuple[str, str]
_Vector = NDArray[np.float64]
_CATEGORIES = ("cloud", "rain")
# Units and budget role for each predicted moment.
_METADATA = {
    "mass": ("kg/kg", "condensate"),
    "number": ("#/kg", "hydrometeor_number"),
}


@dataclass(frozen=True, slots=True)
class BulkFieldSpec:
    """Identify one predicted quantity and its contribution to a budget.

    Attributes:
        key: Pair of field type (mass or number) and category (cloud or rain).
        units: kg/kg of dry air for water, #/kg of dry air for drops.
        budget: Count water once in condensate, and predicted drops separately
            in hydrometeor_number.
    """

    key: _FieldKey
    units: str
    budget: str

    def __post_init__(self) -> None:
        """Reject unknown keys and inconsistent physical metadata."""
        if (
            type(self.key) is not tuple
            or len(self.key) != 2
            or any(type(part) is not str for part in self.key)
            or self.key[0] not in _METADATA
            or self.key[1] not in _CATEGORIES
        ):
            raise ValueError(f"Invalid bulk field key {self.key!r}")
        if (
            type(self.units) is not str
            or type(self.budget) is not str
            or (self.units, self.budget) != _METADATA[self.key[0]]
        ):
            raise ValueError(f"Invalid units or budget for {self.key}")


_MASS = tuple(
    BulkFieldSpec(("mass", c), *_METADATA["mass"]) for c in _CATEGORIES
)
_NUMBER = tuple(
    BulkFieldSpec(("number", c), *_METADATA["number"]) for c in _CATEGORIES
)
_PROFILES = {"kessler1969": _MASS, "sb2001": _MASS + _NUMBER}


def _profile_fields(profile_id: str) -> tuple[BulkFieldSpec, ...]:
    if type(profile_id) is not str or profile_id not in _PROFILES:
        raise ValueError(f"Unknown bulk profile {profile_id!r}")
    return _PROFILES[profile_id]


@dataclass(frozen=True, slots=True)
class BulkLayout:
    """Immutable identity of the predicted fields for a warm-cloud profile.

    Attributes:
        profile_id: Stable scheme name, either kessler1969 or sb2001.
        schema_version: Integer version of the storage contract, currently 1.
        fields: Ordered descriptors. Mass precedes number and cloud precedes
            rain within each moment. Kessler omits both number fields.
    """

    profile_id: str
    schema_version: int
    fields: tuple[BulkFieldSpec, ...]

    @classmethod
    def for_profile(cls, profile_id: str) -> "BulkLayout":
        """Return the canonical layout for a supported profile ID."""
        return cls(profile_id, 1, _profile_fields(profile_id))

    def __post_init__(self) -> None:
        """Check full profile identity, including order and metadata."""
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("Expected bulk schema version 1")
        if (
            type(self.fields) is not tuple
            or any(type(spec) is not BulkFieldSpec for spec in self.fields)
            or self.fields != _profile_fields(self.profile_id)
        ):
            raise ValueError(f"Expected canonical fields for {self.profile_id}")


def _detach(name: str, vector: _Vector) -> _Vector:
    """Reject implicit casts and masked arrays before copying."""
    if type(vector) is not np.ndarray or vector.dtype != np.float64:
        raise TypeError(f"{name} requires a float64 NumPy array")
    return vector.copy()


def _validate_vector(
    name: str, vector: _Vector, n_boxes: int, *, geometry: bool = False
) -> None:
    if vector.shape != (n_boxes,) or not n_boxes:
        raise ValueError(f"{name} requires shape (n_boxes,) with n_boxes > 0")
    if (
        vector.dtype != np.float64
        or not vector.flags.writeable
        or not vector.flags.c_contiguous
    ):
        raise ValueError(f"{name} requires writable contiguous float64 storage")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must be finite")
    if geometry and np.any(vector <= 0):
        raise ValueError(f"{name} must be positive")
    if np.any(vector < 0):
        raise ValueError(f"{name} must be nonnegative")


@dataclass(frozen=True, slots=True, eq=False)
class BulkParticleData:
    """Own writable warm-cloud moments for independent boxes.

    Supply plain float64 NumPy vectors of shape (n_boxes,) with at least
    one box. Construction copies every input separately in layout order.
    Bindings and keys are fixed. Edit array elements in place and call
    ``validate_representation()`` after coordinated edits.

    Attributes:
        layout: Immutable description of this state's fields.
        volume: Positive finite represented air volume (m³) per box.
        dry_air_mass: Positive finite dry air mass (kg) in the same sample.
        values: Finite nonnegative moments keyed by field type and category.
            For SB2001 a category has zero water exactly when it has zero
            drops in that box. An absent key means the moment is unavailable.
    """

    distribution_type: ClassVar[Literal["bulk_moment"]] = "bulk_moment"
    layout: BulkLayout
    volume: _Vector
    dry_air_mass: _Vector
    values: Mapping[_FieldKey, _Vector]

    def __post_init__(self) -> None:
        """Detach all inputs and check the complete state before use."""
        if type(self.layout) is not BulkLayout:
            raise TypeError("layout must be a BulkLayout")
        if not isinstance(self.values, Mapping):
            raise TypeError("values must be a mapping of bulk field keys")
        keys = tuple(spec.key for spec in self.layout.fields)
        supplied = tuple(self.values)
        if len(supplied) != len(keys) or set(supplied) != set(keys):
            raise ValueError(f"Expected exactly the bulk fields {keys}")
        owned = {key: _detach(str(key), self.values[key]) for key in keys}
        object.__setattr__(self, "values", MappingProxyType(owned))
        object.__setattr__(self, "volume", _detach("volume", self.volume))
        object.__setattr__(
            self, "dry_air_mass", _detach("dry_air_mass", self.dry_air_mass)
        )
        self.validate_representation()

    @property
    def n_boxes(self) -> int:
        """Number of independent represented samples."""
        return self.volume.size

    def validate_representation(self) -> None:
        """Raise ValueError for invalid geometry, moments or zero pairs."""
        _validate_vector("volume", self.volume, self.n_boxes, geometry=True)
        _validate_vector(
            "dry_air_mass", self.dry_air_mass, self.n_boxes, geometry=True
        )
        for key, vector in self.values.items():
            _validate_vector(str(key), vector, self.n_boxes)
        if self.layout.profile_id == "sb2001":
            for category in _CATEGORIES:
                mass = self.values["mass", category]
                number = self.values["number", category]
                if np.any((mass == 0) != (number == 0)):
                    raise ValueError(
                        f"Inconsistent {category} mass/number zeros"
                    )

    def _box_view(self, row: slice) -> "BulkParticleData":
        """Share a staged row without copying the public inputs."""
        view = object.__new__(BulkParticleData)
        object.__setattr__(view, "layout", self.layout)
        object.__setattr__(view, "volume", self.volume[row])
        object.__setattr__(view, "dry_air_mass", self.dry_air_mass[row])
        values = {key: vector[row] for key, vector in self.values.items()}
        object.__setattr__(view, "values", MappingProxyType(values))
        return view

    def copy(self) -> "BulkParticleData":
        """Return a validated state sharing only the immutable layout."""
        self.validate_representation()
        return BulkParticleData(
            self.layout, self.volume, self.dry_air_mass, self.values
        )

    def __deepcopy__(self, memo: dict[int, object]) -> "BulkParticleData":
        """Rebuild the read-only field mapping with independent vectors."""
        clone = self.copy()
        memo[id(self)] = clone
        return clone
