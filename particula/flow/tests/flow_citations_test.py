"""Observe only the forcing and atmosphere used by a successful flow query."""

import numpy as np
import pytest
from particula import citations
from particula.flow.fields import SoundingAir
from particula.flow.kinematic.kid import (
    HawaiianCumulus,
    KidColumn,
    KidField,
    KidStratocumulus,
)
from particula.flow.kinematic.kid_profile import KidProfile
from particula.flow.kinematic.kid_squall import KidSquallLine
from particula.flow.kinematic.mountain_wave import MountainWave
from particula.flow.kinematic.parcel_wind import CirrusWave
from particula.flow.kinematic.stratocumulus import StratocumulusEddy
from particula.flow.profiles import VocalsProfile
from particula.flow.sounding import Sounding


def observed(run):
    """Return direct scopes without inherited project or family membership."""
    return {
        scope
        for snapshot in run.cite().snapshots()
        for scope in snapshot.data()["observed"]
    }


def test_marine_roll_and_supplied_sounding():
    """Equal locations and times do not imply equal benchmark provenance."""
    point = [[375, 0, 750]]
    roll = KidStratocumulus()
    expected = roll.velocity(point, 1200)
    with citations.collect() as case:
        wind = roll.velocity(point, 1200)
    np.testing.assert_array_equal(wind, expected)
    assert wind[0, 2] == pytest.approx(0.221139274)
    assert observed(case) == {
        "flow.kid.stratocumulus",
        "flow.kid.stratocumulus.profile",
    }
    works = case.cite().data()["works"]
    assert "KiDStratocumulusProfile" in works
    assert "KiDA" in works
    assert "Arabas2015Cloud" not in works
    assert "Hill2023Rain" not in works

    with citations.collect() as supplied:
        air = SoundingAir(
            Sounding(
                [0, 1500],
                [295, 285],
                [100000, 85000],
                [0.01, 0.007],
                [1, 3],
                [0, 0],
            )
        )
        row = air.sample(point, 1200)
    np.testing.assert_allclose(row, [[2, 0, 0, 290, 92500, 0.0085]])
    assert not supplied.cite().data()["works"]


@pytest.mark.parametrize("device", ["cpu", "warp:cpu"])
@pytest.mark.parametrize(
    ("field", "case"),
    [
        (HawaiianCumulus(), "cumulus"),
        (KidStratocumulus(), "stratocumulus"),
        (KidSquallLine(), "squall"),
    ],
)
def test_kid_density_use(field, case, device):
    """Only the squall needs reference densities in the primitive itself."""
    if device != "cpu":
        pytest.importorskip("warp")
    scope = f"flow.kid.{case}"
    profile = f"{scope}.profile"
    with citations.collect() as primitive:
        field.streamfunction(375, 750, 900)
    assert observed(primitive) == (
        {scope, profile} if case == "squall" else {scope}
    )
    with citations.collect() as wind:
        field.velocity([[375, 0, 750]], 900, device=device)
    assert observed(wind) == {scope, profile}
    with citations.collect() as atmosphere:
        field.profile.sample(750)
    assert observed(atmosphere) == {profile}


def test_column_history_is_separate_from_its_profile():
    """The caller can use the pulse, RICO table or a saved history alone."""
    column = KidColumn()
    with citations.collect() as wind:
        history = column.history()
    assert observed(wind) == {"flow.kid.column"}
    assert "Hill2023Rain" in wind.cite().data()["works"]
    with citations.collect() as profile:
        assert column.profile.column_mass(0, 3000) == pytest.approx(3000)
    assert observed(profile) == {"flow.kid.column.profile"}
    with citations.collect() as replay:
        assert history.velocity(300) == pytest.approx(2)
    assert not observed(replay)


def test_no_inferred_benchmark():
    """Construction, failure, empty results and custom fields earn no use."""

    class Custom(KidField):
        name = "cumulus"
        depth = 3000
        duration = 3600

        def section(self, x, z, time):
            return x, np.ones_like(x), np.zeros_like(z)

    with citations.collect() as run:
        StratocumulusEddy()
        Custom().velocity([[375, 0, 750]], 900)
        HawaiianCumulus().velocity(np.empty((0, 3)), 0)
        with pytest.raises(ValueError, match="outside KiD sounding"):
            KidProfile("squall").column_mass(1000, 13000)
    assert not observed(run)


@pytest.mark.parametrize("device", ["cpu", "warp:cpu"])
def test_eddy_and_wave_sources(device):
    """Separate hydrostatics, steady eddy, terrain and parcel oscillation."""
    if device != "cpu":
        pytest.importorskip("warp")
    eddy = StratocumulusEddy()
    with citations.collect() as primitive:
        eddy.streamfunction(0, 750)
    assert observed(primitive) == {"flow.eddy"}
    with citations.collect() as wind:
        eddy.velocity([[375, 0, 750]], 0, device=device)
    assert observed(wind) == {"flow.eddy", "flow.vocals"}
    assert "KiDA" not in wind.cite().data()["works"]
    with citations.collect() as wave:
        MountainWave(10, 0.01, 5000, 1).velocity([[375, 0, 750]], device=device)
        CirrusWave().displacement(150)
    assert observed(wave) == {"flow.mountain", "flow.cirrus"}
    assert {
        "Lin1998Cirrus",
        "SmithBarstad2004Orographic",
    } <= wave.cite().data()["works"].keys()


def test_controls_and_replaced_table(monkeypatch):
    """Neither a nominal control nor a substituted table uses the shipped data."""
    field = HawaiianCumulus()
    with citations.collect() as controls:
        field.controls(950)
    assert observed(controls) == {"flow.kid.cumulus.controls"}
    replacement = field.profile.table.copy()
    replacement[:, 4] = 1
    monkeypatch.setitem(field.profile.__dict__, "table", replacement)
    with citations.collect() as wind:
        field.velocity([[4500, 0, 1700]], 950)
    assert observed(wind) == {"flow.kid.cumulus"}


@pytest.mark.parametrize("device", ["cpu", "warp:cpu"])
def test_cached_squall_normalization(monkeypatch, device):
    """An earlier reference maximum can outlive its source atmosphere."""
    if device != "cpu":
        pytest.importorskip("warp")
    cached, fresh = KidSquallLine(), KidSquallLine()
    scale = cached.normalization
    supplied = KidProfile("squall")
    replacement = supplied.table.copy()
    replacement[:, 4] = 1
    monkeypatch.setitem(supplied.__dict__, "table", replacement)
    for field in (cached, fresh):
        monkeypatch.setitem(field.__dict__, "profile", supplied)
    point = [[40000, 0, 5500]]
    with citations.collect() as old:
        assert cached.velocity(point, 0, device=device)[0, 2] == pytest.approx(
            10 / scale
        )
    with citations.collect() as new:
        assert fresh.velocity(point, 0, device=device)[0, 2] == pytest.approx(
            10
        )
    assert observed(old) == {"flow.kid.squall", "flow.kid.squall.profile"}
    assert observed(new) == {"flow.kid.squall"}


def test_supplied_thermodynamics():
    """Inheriting the density conversion does not prove hydrostatic inputs."""

    class Supplied(VocalsProfile):
        def sample(self, z):
            return 290.0, 97500.0, 0.01

    with citations.collect() as supplied:
        assert Supplied().density(500) > 0
        assert Supplied().column_mass(0, 100) > 0
    assert not observed(supplied)
    with citations.collect() as native:
        VocalsProfile().column_mass(0, 100)
    assert observed(native) == {"flow.vocals"}


def test_modified_density():
    """An in-place edit can replace the inputs without replacing the array."""
    profile = KidProfile("cumulus")
    profile.table.setflags(write=True)
    profile.table[:, 4] = 1
    profile.table.setflags(write=False)
    with citations.collect() as run:
        assert profile.density(500) == 1
    assert not observed(run)
    with citations.collect() as thermo:
        profile.sample(500)
    assert observed(thermo) == {"flow.kid.cumulus.profile"}


def test_composed_wind_and_density(monkeypatch):
    """An explicit density substitution changes the profile credit only."""
    point = [[375, 0, 750]]
    roll = StratocumulusEddy(profile=KidProfile("stratocumulus"))
    with citations.collect() as eddy:
        roll.velocity(point, 0)
    assert observed(eddy) == {"flow.eddy", "flow.kid.stratocumulus.profile"}
    field = HawaiianCumulus()
    monkeypatch.setitem(field.__dict__, "profile", VocalsProfile())
    with citations.collect() as shower:
        field.velocity(point, 900)
    assert observed(shower) == {"flow.kid.cumulus", "flow.vocals"}


def test_eddy_density_backend():
    """Warp evaluates hydrostatics directly even with custom CPU density."""
    pytest.importorskip("warp")

    class Supplied(VocalsProfile):
        def density(self, z):
            return np.ones_like(z)

    eddy = StratocumulusEddy(profile=Supplied())
    point = [[375, 0, 750]]
    with citations.collect() as cpu:
        assert eddy.velocity(point, 0)[0, 2] == pytest.approx(1.2)
    assert observed(cpu) == {"flow.eddy"}
    with citations.collect() as warp:
        assert eddy.velocity(point, 0, device="warp:cpu")[0, 2] < 1.1
    assert observed(warp) == {"flow.eddy", "flow.vocals"}


def test_overridden_equations():
    """Custom dispersion and controls need their own review."""

    class CustomWave(MountainWave):
        @property
        def vertical_wavenumber_squared(self):
            return 0.0

    class CustomCloud(HawaiianCumulus):
        @staticmethod
        def _controls(t):
            return 1.0, 0.0

    with citations.collect() as run:
        CustomWave(10, 0.01, 5000, 1).velocity([[375, 0, 750]])
        CustomCloud().controls(950)
    assert not observed(run)


def test_section_outside_benchmark():
    """Raw primitives can return values beyond the benchmark domain."""
    with citations.collect() as run:
        KidStratocumulus().section(0.0, 500.0, -1.0)
        KidSquallLine().section(0.0, 500.0, np.nan)
        HawaiianCumulus().section(0.0, 3100.0, 100.0)
    assert not observed(run)


def test_periodic_integer_easting():
    """A Python integer outside int64 can still be reduced by the period."""
    field = KidStratocumulus()
    expected = field.section(10**25, 200, 1500)
    with citations.collect() as run:
        np.testing.assert_array_equal(
            field.section(10**25, 200, 1500), expected
        )
    assert observed(run) == {"flow.kid.stratocumulus"}


def test_inherited_hydrostatics():
    """An unrelated layer integral override does not change point samples."""

    class CustomLayer(VocalsProfile):
        def column_mass(self, bottom, top):
            return top - bottom

    profile = CustomLayer()
    for query in (profile.sample, profile.density):
        with citations.collect() as run:
            query(500)
        assert observed(run) == {"flow.vocals"}


def test_profile_columns_used_by_query():
    """Only the relevant input columns establish the original data source."""
    field = HawaiianCumulus()
    table = field.profile.table
    table.setflags(write=True)
    table[:, 1] += 1
    with citations.collect() as wind:
        field.velocity([[4500, 0, 1700]], 900)
    assert "flow.kid.cumulus.profile" in observed(wind)
    with citations.collect() as thermo:
        field.profile.sample(500)
    assert not observed(thermo)


def test_layer_inputs_survive_a_point_value_override():
    """A supplied point value leaves the packaged layer data in use."""

    class SuppliedPoints(KidProfile):
        def _value(self, z, column):
            return np.ones_like(z, dtype=float)

    profile = SuppliedPoints("cumulus")
    with citations.collect() as point:
        assert profile.density(500) == 1
        profile.sample(500)
    assert not observed(point)
    with citations.collect() as slope:
        assert profile.density_gradient(500) != 0
    with citations.collect() as mass:
        assert profile.column_mass(0, 1000) == pytest.approx(1132.273885)
    assert observed(slope) == observed(mass) == {"flow.kid.cumulus.profile"}

    profile.table.setflags(write=True)
    profile.table[:, 4] = 1
    with citations.collect() as supplied:
        assert profile.density_gradient(500) == 0
        assert profile.column_mass(0, 1000) == 1000
    assert not observed(supplied)


def test_reinterpreted_table():
    """Identical storage bytes can represent different physical quantities."""
    profile = KidProfile("cumulus")
    table, original, case = profile._source_table
    # Seed the cache before the first table access so the live array and
    # the recorded source still share identity after reinterpretation.
    view = table.view(np.int64)
    profile.__dict__["_source_table"] = (view, original, case)
    assert profile.table is view
    with citations.collect() as run:
        profile.density(profile.table[0, 0])
    assert not observed(run)


def test_kid_warp_uses_table_instead_of_hydrostatic_density():
    """The CPU and device can select different inputs on the same field."""
    pytest.importorskip("warp")

    class WithTable(VocalsProfile):
        table = np.array([[0, 290, 1e5, 0, 1], [3000, 280, 7e4, 0, 1]])

    field = HawaiianCumulus()
    field.profile = WithTable()
    with citations.collect() as cpu:
        field.velocity([[4500, 0, 1700]], 900)
    with citations.collect() as device:
        field.velocity([[4500, 0, 1700]], 900, device="warp:cpu")
    assert observed(cpu) == {"flow.kid.cumulus", "flow.vocals"}
    assert observed(device) == {"flow.kid.cumulus"}


def test_squall_scale_uses_fixed_heights():
    """Only the density column supplies the scale on the fixed 250 m grid."""
    field = KidSquallLine()
    field.profile.table.setflags(write=True)
    field.profile.table[:, 0] += 1
    with citations.collect() as scale:
        assert field.normalization == KidSquallLine().normalization
    assert not observed(scale)
    with citations.collect() as run:
        field.velocity([[40000, 0, 5500]], 0)
    assert observed(run) == {"flow.kid.squall", "flow.kid.squall.profile"}


def test_substituted_section(monkeypatch):
    """The CPU still divides the supplied mass flux by packaged density."""
    field = HawaiianCumulus()
    monkeypatch.setattr(field, "section", lambda x, z, time: (0, x * 0, z * 0))
    with citations.collect() as run:
        wind = field.velocity([[4500, 0, 1700]], 950)
    np.testing.assert_array_equal(wind, np.zeros((1, 3)))
    assert observed(run) == {"flow.kid.cumulus.profile"}


def test_kid_warp_uses_inherited_table():
    """A host density override does not replace the device input table."""
    pytest.importorskip("warp")

    class CustomDensity(KidProfile):
        def density(self, z):
            return np.ones_like(z)

    field = HawaiianCumulus()
    field.profile = CustomDensity("cumulus")
    with citations.collect() as cpu:
        field.velocity([[4500, 0, 1700]], 900)
    with citations.collect() as device:
        field.velocity([[4500, 0, 1700]], 900, device="warp:cpu")
    assert observed(cpu) == {"flow.kid.cumulus"}
    assert observed(device) == {"flow.kid.cumulus", "flow.kid.cumulus.profile"}


def test_squall_gradient_is_an_independent_density_input():
    """Isolate the density slope by supplying the scale and point density."""

    class UnitDensity(KidProfile):
        def density(self, z):
            return np.ones_like(z)

    class Constant(UnitDensity):
        def density_gradient(self, z):
            return np.zeros_like(z)

    field = KidSquallLine()
    field.profile.table.setflags(write=True)
    field.profile.table[:, 4] = 1
    assert field.normalization == 1
    point = [[45000, 0, 5500]]
    field.profile = UnitDensity("squall")
    with citations.collect() as gradient:
        wind = field.velocity(point, 0)
    field.profile = Constant("squall")
    with citations.collect() as supplied:
        control = field.velocity(point, 0)
    assert wind[0, 0] - control[0, 0] == pytest.approx(5.221337187)
    assert observed(supplied) == {"flow.kid.squall"}
    assert observed(gradient) == {"flow.kid.squall", "flow.kid.squall.profile"}


def test_squall_streamfunction_discards_gradient():
    """Only the vertical derivative of the primitive uses the density slope."""

    class UnitDensity(KidProfile):
        def density(self, z):
            return np.ones_like(z)

    field = KidSquallLine()
    field.normalization = 1.0
    field.profile = UnitDensity("squall")
    with citations.collect() as primitive:
        value = field.streamfunction(45000, 5500, 0)
    with citations.collect() as section:
        assert field.section(45000, 5500, 0)[0] == value
    assert observed(primitive) == {"flow.kid.squall"}
    assert observed(section) == {"flow.kid.squall", "flow.kid.squall.profile"}


def test_squall_composes_hydrostatic_density_and_packaged_gradient():
    """The density and slope can come from independent sources."""

    class Hybrid(VocalsProfile, KidProfile):
        __init__ = KidProfile.__init__

    field = KidSquallLine()
    field.normalization = 1.0
    field.profile = Hybrid("squall")
    with citations.collect() as wind:
        field.velocity([[45000, 0, 5500]], 0)
    with citations.collect() as primitive:
        field.streamfunction(45000, 5500, 0)
    assert observed(primitive) == {"flow.kid.squall", "flow.vocals"}
    assert observed(wind) == {
        "flow.kid.squall",
        "flow.kid.squall.profile",
        "flow.vocals",
    }


def test_overloaded_clock_cannot_establish_a_kid_case():
    """Custom comparisons can admit values outside the forcing record."""

    class Clock(float):
        def __le__(self, other):
            return True

        def __ge__(self, other):
            return True

    field = HawaiianCumulus()
    time = Clock(5000)
    point = [[1000, 0, 500]]
    expected = field.velocity(point, time)
    with citations.collect() as run:
        field.controls(time)
        field.section(1000, 500, time)
        field.streamfunction(1000, 500, time=time)
        np.testing.assert_array_equal(field.velocity(point, time), expected)
    assert not observed(run)


def test_custom_steady_field_needs_no_benchmark_duration():
    """Capture must not impose the KiD clock on another implementation."""

    class Steady(KidField):
        depth = 3000.0
        name = "cumulus"

        def _check_time(self, time):
            pass

        def section(self, x, z, time):
            return x * 0, x * 0, z * 0

    field = Steady()
    with citations.collect() as run:
        assert field.streamfunction(1000, 500, 0) == 0
        wind = field.velocity([[1000, 0, 500]], 0)
    np.testing.assert_array_equal(wind, np.zeros((1, 3)))
    assert not observed(run)


def test_extending_an_instance_clock_does_not_extend_the_source():
    """An altered duration cannot expand the published forcing interval."""
    field = HawaiianCumulus()
    field.duration = 5000.0
    with citations.collect() as run:
        field.controls(5000)
        field.section(1000, 500, 5000)
        field.streamfunction(1000, 500, 5000)
        field.velocity([[1000, 0, 500]], 5000)
    assert not observed(run)


@pytest.mark.parametrize(
    "dimension, value, z", [("depth", 6000.0, 3030), ("width", 12000.0, 500)]
)
def test_replaced_geometry_is_not_the_published_spatial_case(
    dimension, value, z
):
    """Changing the domain cannot extend the audited spatial benchmark."""
    field = HawaiianCumulus()
    setattr(field, dimension, value)
    with citations.collect() as spatial:
        field.section(1000, z, 0)
        field.streamfunction(1000, z, 0)
        field.velocity([[1000, 0, z]], 0)
    assert not observed(spatial)
    with citations.collect() as clock:
        field.controls(0)
    assert observed(clock) == {"flow.kid.cumulus.controls"}
