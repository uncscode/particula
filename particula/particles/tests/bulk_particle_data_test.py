"""Storage and physical boundaries of standalone warm-cloud moments."""

from dataclasses import FrozenInstanceError, replace
from itertools import permutations

import numpy as np
import pytest
from particula.particles.bulk_particle_data import (
    BulkFieldSpec,
    BulkLayout,
    BulkParticleData,
)

_CLOUD = ("mass", "cloud")
_RAIN = ("mass", "rain")
_CLOUD_COUNT = ("number", "cloud")
_RAIN_COUNT = ("number", "rain")
_KEYS = (_CLOUD, _RAIN, _CLOUD_COUNT, _RAIN_COUNT)


def _inputs(profile="sb2001"):
    """Supply reversed keys, unequal air densities and one rain-free box."""
    values = {_RAIN: np.array([0.0, 0.0005]), _CLOUD: np.array([0.001, 0.002])}
    if profile == "sb2001":
        values = {
            _RAIN_COUNT: np.array([0.0, 100.0]),
            _CLOUD_COUNT: np.array([2e8, 3e8]),
            **values,
        }
    return dict(
        layout=BulkLayout.for_profile(profile),
        volume=np.array([0.5, 2.0]),
        dry_air_mass=np.array([0.6, 1.8]),
        values=values,
    )


@pytest.mark.parametrize("profile", ["kessler1969", "sb2001"])
def test_two_box_storage_and_copy(profile):
    """Check field order, units, intensive values and independent inventories."""
    inputs = _inputs(profile)
    state = BulkParticleData(**inputs)
    clone = state.copy()
    keys = _KEYS if profile == "sb2001" else _KEYS[:2]
    assert (
        clone.layout
        == state.layout
        == BulkLayout(
            profile,
            1,
            tuple(
                BulkFieldSpec(key, "kg/kg", "condensate")
                if key[0] == "mass"
                else BulkFieldSpec(key, "#/kg", "hydrometeor_number")
                for key in keys
            ),
        )
    )
    for data in (state, clone):
        assert data.distribution_type == "bulk_moment"
        assert data.n_boxes == 2
        assert tuple(data.values) == keys
        np.testing.assert_array_equal(data.volume, [0.5, 2.0])
        np.testing.assert_array_equal(data.dry_air_mass, [0.6, 1.8])
        for key in keys:
            np.testing.assert_array_equal(
                data.values[key], inputs["values"][key]
            )
        np.testing.assert_allclose(
            data.values[_CLOUD] * data.dry_air_mass,
            [0.0006, 0.0036],
            rtol=1e-15,
            atol=0,
        )
        np.testing.assert_allclose(
            data.values[_RAIN] * data.dry_air_mass,
            [0.0, 0.0009],
            rtol=1e-15,
            atol=0,
        )
        if profile == "sb2001":
            np.testing.assert_array_equal(
                data.values[_RAIN_COUNT] * data.dry_air_mass, [0, 180]
            )
        else:
            with pytest.raises(KeyError):
                _ = data.values[_RAIN_COUNT]

    inputs["values"][_CLOUD][:] = 0
    inputs["values"].clear()
    inputs["dry_air_mass"][:] = 0
    inputs["volume"][:] = 0
    clone.volume[:] = 4
    clone.dry_air_mass[:] = 5
    for vector in clone.values.values():
        vector[:] = 1
    np.testing.assert_array_equal(state.volume, [0.5, 2.0])
    np.testing.assert_array_equal(state.dry_air_mass, [0.6, 1.8])
    np.testing.assert_array_equal(state.values[_CLOUD], [0.001, 0.002])
    np.testing.assert_array_equal(state.values[_RAIN], [0.0, 0.0005])
    state.validate_representation()


def test_shared_input_is_detached_per_field_and_per_copy():
    """One read-only strided source must yield distinct writable vectors."""
    source = np.arange(1, 5, dtype=np.float64)[::2]
    source.flags.writeable = False
    state = BulkParticleData(
        BulkLayout.for_profile("sb2001"),
        source,
        source,
        dict.fromkeys(_KEYS, source),
    )
    vectors = [source]
    for data in (state, state.copy()):
        for vector in (data.volume, data.dry_air_mass, *data.values.values()):
            assert vector.dtype == np.float64
            assert vector.flags.writeable
            assert vector.shape == (2,)
            assert not any(np.shares_memory(vector, other) for other in vectors)
            vectors.append(vector)
    state.values[_CLOUD][:] = 2
    for vector in vectors:
        if vector is not state.values[_CLOUD]:
            np.testing.assert_array_equal(vector, [1, 3])


def test_metadata_and_bindings_are_immutable():
    """Prevent in-place layout changes or replacement of owned vectors."""
    state = BulkParticleData(**_inputs())
    for obj, name, value in (
        (state.layout.fields[0], "units", "kg"),
        (state.layout, "fields", ()),
        (state, "layout", BulkLayout.for_profile("kessler1969")),
        (state, "values", {}),
        (state, "volume", state.dry_air_mass),
    ):
        with pytest.raises(FrozenInstanceError):
            setattr(obj, name, value)
    with pytest.raises(TypeError):
        state.values[_RAIN] = state.volume  # type: ignore[index]


@pytest.mark.parametrize(
    "key, units, budget",
    [
        (("mixing_ratio", "cloud"), "kg/kg", "condensate"),
        (("mass", "ice"), "kg/kg", "condensate"),
        (("mass",), "kg/kg", "condensate"),
        (["mass", "rain"], "kg/kg", "condensate"),
        (_CLOUD, "kg/m³", "condensate"),
        (_RAIN_COUNT, "#/m³", "hydrometeor_number"),
        (_CLOUD_COUNT, "#/kg", "condensate"),
        (_RAIN, "kg/kg", "hydrometeor_number"),
    ],
)
def test_invalid_descriptors(key, units, budget):
    """Reject malformed identifiers, volume units and incorrect budgets."""
    with pytest.raises(ValueError):
        BulkFieldSpec(key, units, budget)


@pytest.mark.parametrize("profile", ["kessler1969", "sb2001"])
def test_layout_identity_requires_full_ordered_schema(profile):
    """Reject same-width permutations, duplicates and version substitutions."""
    layout = BulkLayout.for_profile(profile)
    fields = layout.fields
    for other in permutations(fields):
        if other != fields:
            with pytest.raises(ValueError, match="canonical"):
                replace(layout, fields=other)
    for wrong in (fields[:-1] + fields[:1], fields[:-1], fields * 2):
        with pytest.raises(ValueError, match="canonical"):
            replace(layout, fields=wrong)
    with pytest.raises(ValueError, match="Unknown"):
        replace(layout, profile_id="other")
    with pytest.raises(ValueError, match="canonical"):
        replace(
            layout,
            profile_id="sb2001" if profile == "kessler1969" else "kessler1969",
        )


@pytest.mark.parametrize("version", [True, 1.0, 2])
def test_layout_requires_exact_version(version):
    """Reject values equal to one with the wrong type and unknown versions."""
    with pytest.raises(ValueError, match="version"):
        replace(BulkLayout.for_profile("sb2001"), schema_version=version)


def test_reject_mutable_field_sequence():
    """The ordered descriptors cannot be altered through an input list."""
    layout = BulkLayout.for_profile("sb2001")
    with pytest.raises(ValueError, match="canonical"):
        replace(layout, fields=list(layout.fields))  # type: ignore[arg-type]


def test_values_require_exact_key_set():
    """Reject missing, extra and substituted fields even at the same width."""
    inputs = _inputs("kessler1969")
    for keys in (
        (_CLOUD,),
        _KEYS,
        (_CLOUD, _RAIN_COUNT),
        (_RAIN, "mass.cloud"),
    ):
        inputs["values"] = dict.fromkeys(keys, np.zeros(2))
        with pytest.raises(ValueError, match="exactly"):
            BulkParticleData(**inputs)
    with pytest.raises(TypeError, match="mapping"):
        BulkParticleData(**{**inputs, "values": []})
    with pytest.raises(TypeError, match="layout"):
        BulkParticleData(**{**inputs, "layout": "sb2001"})


def test_repeated_mapping_key():
    """A repeated entry can evade a key-set comparison alone."""

    class DuplicateRain(dict):
        def __iter__(self):
            yield from super().__iter__()
            yield _RAIN

    inputs = _inputs()
    inputs["values"] = DuplicateRain(inputs["values"])
    with pytest.raises(ValueError, match="exactly"):
        BulkParticleData(**inputs)


@pytest.mark.parametrize("field", ["volume", "dry_air_mass", *_KEYS])
@pytest.mark.parametrize(
    "invalid, error",
    [
        (np.array(1.0), ValueError),
        (np.zeros((2, 1)), ValueError),
        (np.ones(1), ValueError),
        (np.array([1.0, -1.0]), ValueError),
        (np.array([1.0, np.nan]), ValueError),
        (np.array([1.0, np.inf]), ValueError),
        (np.ones(2, dtype=np.float32), TypeError),
        (np.ones(2, dtype=bool), TypeError),
        (np.ma.array([1.0, 2.0], mask=[True, False]), TypeError),
    ],
)
def test_invalid_vectors(field, invalid, error):
    """Reject invalid shapes, inventories and implicit casts on every axis."""
    inputs = _inputs()
    target = inputs if isinstance(field, str) else inputs["values"]
    target[field] = invalid
    with pytest.raises(error):
        BulkParticleData(**inputs)


def test_empty_boxes_and_zero_geometry():
    """Geometry is positive in every sample, including clear air."""
    layout = BulkLayout.for_profile("kessler1969")
    for vector in (np.empty(0), np.zeros(2)):
        with pytest.raises(ValueError):
            BulkParticleData(
                layout, vector, vector, dict.fromkeys(_KEYS[:2], vector)
            )
    for field in ("volume", "dry_air_mass"):
        inputs = _inputs()
        inputs[field][1] = 0
        with pytest.raises(ValueError, match=field):
            BulkParticleData(**inputs)


@pytest.mark.parametrize("field", _KEYS)
def test_exact_zero_boundary_after_writes(field):
    """Check each zero mismatch in isolation, including subnormal residuals."""
    inputs = _inputs()
    for vector in inputs["values"].values():
        vector[1] = 0
    state = BulkParticleData(**inputs)
    state.values[field][1] = np.nextafter(0.0, 1.0)
    for check in (state.validate_representation, state.copy):
        with pytest.raises(ValueError, match=field[1]):
            check()
    inputs["values"][field][1] = 1
    with pytest.raises(ValueError, match=field[1]):
        BulkParticleData(**inputs)


def test_revalidate_live_arrays():
    """Detect changes in shape, writability and physical values."""
    state = BulkParticleData(**_inputs())
    state.volume[0] = np.nan
    with pytest.raises(ValueError, match="volume"):
        state.validate_representation()
    state.volume[0] = 0.5
    state.dry_air_mass.resize((1, 2))
    with pytest.raises(ValueError, match="dry_air_mass"):
        state.validate_representation()
    state.dry_air_mass.resize((2,))
    state.values[_RAIN].flags.writeable = False
    with pytest.raises(ValueError, match="writable"):
        state.validate_representation()
