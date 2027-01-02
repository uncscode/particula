"""Distinguish an evaluated coupling law from replay of its outputs."""

from dataclasses import replace

import numpy as np
import pytest
import warp as wp
from particula import citations
from particula.coupling.dispersion import gaussian_plume, puff_concentration
from particula.coupling.flow_replay import GridReplay, LiveGrid
from particula.coupling.flows import (
    DirectionalMixing,
    StabilityMixing,
    UniformFlow,
)
from particula.coupling.grid import FlowGrid
from particula.coupling.grid_inventory import InventoryLayout, Uptake
from particula.coupling.grid_run import GridRun, HostTransport, Release
from particula.coupling.particle_dispersion import ParticleDispersion
from particula.coupling.prescribed import DuneFlow, Sounding
from particula.coupling.surface_emission import (
    BedPatch,
    DustClass,
    SurfaceEmission,
)
from particula.dynamics.parcel_motion import Particle

GRID = FlowGrid((2, 1, 1), ((0, 2), (0, 1), (0, 1)))
WIND = UniformFlow((2, 0, 0), 290, 100000, 0.005)
LAYOUT = InventoryLayout((), ("dust",), ("soil",))
BED = BedPatch("bed", 0, 1.0, (1.0,))


def _record(mixing=None):
    return GridReplay.record(
        GRID, WIND, [0, 0.25], mixing, provenance="prescribed"
    )


def _source(
    forcing,
    patch=BED,
    mode="binned",
    capacity=None,
    *,
    flow=WIND,
    drag=1,
    source=SurfaceEmission,
):
    return source(
        forcing,
        flow,
        [patch],
        [DustClass("dust", 1, 1, 1e-6, 2500, (1,))],
        LAYOUT.materials,
        drag_coefficient=drag,
        reference_height=0.5,
        ejection_height=0.25,
        representation=mode,
        capacity=capacity,
    )


def _observed(run):
    return {
        scope
        for snapshot in run.cite().snapshots()
        for scope in snapshot.data()["observed"]
    }


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_emission_evaluation_and_replay(device, tmp_path):
    """Move half of the upwind mass with and without an integrated source."""
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    path = tmp_path / "wind.npz"
    _record().save(path)

    def advance(forcing, source=None):
        run = GridRun(
            forcing, LAYOUT, [[2, 1], [0, 0]], surface=source, device=device
        )
        run.advance()
        return run.snapshot()["state"]

    with citations.collect() as plain:
        forcing = GridReplay.load(path)
        state = advance(forcing)
    np.testing.assert_array_equal(state[:, 1], [0.5, 0.5])
    assert _observed(plain) == {"coupling.grid.exchange"}
    assert "ParticulaSurfaceEmission" not in plain.cite().data()["works"]

    with citations.collect() as emitting:
        source = _source(forcing)
        result = advance(forcing, source)
    # (2² / 1² - 1) kg m⁻² s⁻¹ over 1 m² for 0.25 s, injected before transport.
    np.testing.assert_array_equal(result[:, 1], [0.875, 0.875])
    assert _observed(emitting) == {
        "coupling.grid.exchange",
        "coupling.emission.excess",
    }
    assert "ParticulaSurfaceEmission" in emitting.cite().data()["works"]

    with citations.collect() as reused:
        np.testing.assert_array_equal(advance(forcing, source), result)
    assert _observed(reused) == _observed(plain)
    np.testing.assert_array_equal(advance(forcing, _source(forcing)), result)


def test_motion_and_capacity():
    """An evaluated zero flux counts, a rejected source does not."""
    forcing = _record()
    with citations.collect() as resting:
        source = _source(forcing, replace(BED, start_threshold=3), "resolved")
    assert not source.emitted.any()
    assert _observed(resting) == {
        "coupling.emission.excess",
        "coupling.emission.hysteresis",
    }
    assert "MartinKok2018Thresholds" in resting.cite().data()["works"]
    with citations.collect() as equal:
        _source(forcing, replace(BED, start_threshold=1), "resolved")
    assert _observed(equal) == {"coupling.emission.excess"}
    assert "MartinKok2018Thresholds" not in equal.cite().data()["works"]
    with citations.collect() as failed:
        with pytest.raises(ValueError, match="capacity"):
            _source(forcing, replace(BED, start_threshold=1.5), "resolved", 0)
    assert not _observed(failed)


def test_distinct_motion_thresholds_below_float_spacing():
    """A narrow band still evaluates hysteresis even without release."""
    if np.finfo(np.longdouble).nmant < 60:
        pytest.skip("requires extended precision")
    patch = replace(BED, start_threshold=np.longdouble(1) + 2.0**-60)
    forcing = _record()
    with citations.collect() as resting:
        surf = _source(forcing, patch, "resolved", 0, drag=0.25)
    assert not surf.moving.any()
    assert _observed(resting) == {
        "coupling.emission.excess",
        "coupling.emission.hysteresis",
    }


def test_host_fields_and_walk_coefficients():
    """Only actual coefficient calculations can accompany host inventories."""
    state = np.zeros((2, 2))
    host = HostTransport(0, 0.25, state, state, state)
    dispersion = ParticleDispersion(43, 0.1)
    grain = Particle("p", "0", (0.5, 0.5, 0.5), 1e-6, 2500, 1, (1e-14,), 0)
    forcing = _record(DirectionalMixing((0.1, 0, 0)))

    def run(f, releases=()):
        return GridRun(
            f,
            LAYOUT,
            state,
            releases=releases,
            dispersion=dispersion,
            owner="host",
        )

    with citations.collect() as empty:
        run(forcing).advance(host)
        run(_record(), [Release(grain, 0)]).advance(host)
    assert not _observed(empty)
    walk = run(forcing, [Release(grain, 0)])
    with citations.collect() as rejected:
        with pytest.raises(ValueError, match="endpoints"):
            walk.advance(replace(host, end=1))
    assert not _observed(rejected)
    with citations.collect() as accepted:
        walk.advance(host)
    assert _observed(accepted) == {"coupling.walk.cartesian"}
    assert "Visser1997RandomWalk" in accepted.cite().data()["works"]
    # Cell K disagrees with the shared face, forcing volume-based jumps.
    frame = forcing.frames[0]
    with citations.collect() as jumps:
        _, probabilities = dispersion.coefficients(
            GRID, replace(frame, diffusivity=frame.diffusivity * 2)
        )
    np.testing.assert_allclose(probabilities.sum(axis=1), [0.025, 0.025])
    assert _observed(jumps) == {"coupling.walk.faces"}
    assert "Visser1997RandomWalk" not in jumps.cite().data()["works"]


def test_reference_dispersion_and_mixing():
    """Separate a width query, a reflected plume and instantaneous puffs."""
    mix = StabilityMixing("D", -200)
    with citations.collect() as skipped:
        mix.coefficient(WIND, GRID, GRID.coordinates, 0)
        mix.coefficient(WIND, GRID, GRID.coordinates, 99)
        mix.coefficient(WIND, GRID, np.array([[-200, 0, 0]]), 1)
        mix.coefficient(WIND, GRID, np.array([[-201, 0, 0]]), 2)
        gaussian_plume(-1, 0, 1, rate=1, wind=2, height=1, stability="D")
    assert not _observed(skipped)
    with citations.collect() as width:
        mix.coefficient(WIND, GRID, GRID.coordinates, 1)
    assert _observed(width) == {"coupling.briggs"}
    with citations.collect() as plume:
        gaussian_plume(200, 0, 1, rate=1, wind=2, height=1, stability="D")
    assert _observed(plume) == {"coupling.plume", "coupling.briggs"}
    assert "Briggs1973Diffusion" in plume.cite().data()["works"]
    for shape in ("gaussian", "top_hat"):
        with citations.collect() as puff:
            puff_concentration(
                2,
                0,
                1,
                mass=1,
                age=1,
                wind=2,
                height=1,
                diffusivity=(1, 1, 1),
                shape=shape,
            )
        assert _observed(puff) == {f"coupling.puff.{shape}"}
        assert ("Hanna1982Diffusion" in puff.cite().data()["works"]) == (
            shape == "gaussian"
        )


def test_rejected_recording_discards_widths():
    """A rejected provider interval invalidates the entire recording."""

    class ReversingClock:
        def interval(self, grid, start, end, mixing, *, device):
            frame = WIND.interval(grid, start, end, mixing, device=device)
            return replace(frame, end=start) if start else frame

    mixing = StabilityMixing("D", -200)
    with citations.collect() as failed:
        with pytest.raises(ValueError, match="invalid accepted interval"):
            GridReplay.record(
                GRID, ReversingClock(), [0, 1, 2], mixing, provenance="invalid"
            )
    assert not _observed(failed)
    with citations.collect() as recorded:
        forcing = _record(mixing)
    assert _observed(recorded) == {"coupling.briggs"}
    with citations.collect() as replay:
        GridRun(forcing, LAYOUT, [[2, 1], [0, 0]]).advance()
    assert _observed(replay) == {"coupling.grid.exchange"}


def test_rejected_interval_discards_widths():
    """Direct interval construction can fail after transverse mixing."""

    class RejectVertical(StabilityMixing):
        def coefficient(self, flow, grid, ref, axis):
            result = super().coefficient(flow, grid, ref, axis)
            if axis == 2:
                raise ValueError("invalid vertical closure")
            return result

    with citations.collect() as failed:
        with pytest.raises(ValueError, match="vertical closure"):
            WIND.interval(GRID, 0, 1, RejectVertical("D", -200))
    assert not _observed(failed)


def test_inherited_exchange_and_motion():
    """Inheriting a numerical method preserves its evidence."""

    class Patch(BedPatch):
        pass

    class Run(GridRun):
        pass

    forcing = _record()
    patch = Patch("bed", 0, 1, (1,), start_threshold=3, initially_moving=True)
    with citations.collect() as emitted:
        schedule = _source(forcing, patch)
    assert schedule.emitted.item() == 0.75
    with citations.collect() as advanced:
        run = Run(forcing, LAYOUT, [[2, 1], [0, 0]])
        run.advance()
    np.testing.assert_array_equal(run.snapshot()["state"][:, 1], [0.5, 0.5])
    assert _observed(advanced) == {"coupling.grid.exchange"}
    assert "coupling.emission.hysteresis" in _observed(emitted)


def test_live_exchange_requires_completed_interval():
    """An error after the gather must discard its provisional evidence."""

    class FailingRun(GridRun):
        def _transport(self, *args):
            super()._transport(*args)
            raise RuntimeError("after transport")

    frame = _record().frames[0]
    live = LiveGrid(GRID, 0, "test")
    with citations.collect() as rejected:
        with pytest.raises(RuntimeError, match="after transport"):
            FailingRun(live, LAYOUT, [[2, 1], [0, 0]]).advance_interval(frame)
        with pytest.raises(RuntimeError, match="after transport"):
            FailingRun(_record(), LAYOUT, [[2, 1], [0, 0]])._advance_frame(
                frame, None
            )
    assert not _observed(rejected)
    with citations.collect() as accepted:
        GridRun(live, LAYOUT, [[2, 1], [0, 0]]).advance_interval(frame)
    assert _observed(accepted) == {"coupling.grid.exchange"}


def test_walk_selection_requires_forward_time_and_native_selector():
    """Exclude invalid direct intervals and replaced walk selection."""

    class ForcedJumps(ParticleDispersion):
        @staticmethod
        def _uniform_cartesian(grid, frame, k, active):
            return False

    frame = _record(DirectionalMixing((0.1, 0, 0))).frames[0]
    dry = replace(frame, dry_air_mass=np.ones(2), transfer=np.zeros((2, 6)))
    walk = ParticleDispersion(1, 1)
    with citations.collect() as skipped:
        walk.coefficients(GRID, replace(frame, end=frame.start))
        walk.coefficients(GRID, replace(dry, end=-1))
        for start, end in [
            (-1e308, 1e308),
            (np.int8(100), np.int8(-100)),
            (0, 2**1024),
        ]:
            k, jumps = walk.coefficients(
                GRID, replace(dry, start=start, end=end)
            )
            assert jumps is None and k[0] == 0.1
        ForcedJumps(1, 1).coefficients(GRID, frame)
    assert not _observed(skipped)
    with citations.collect() as accepted:
        k, jumps = walk.coefficients(GRID, dry)
    assert jumps is None and k[0] == 0.1
    assert _observed(accepted) == {"coupling.walk.cartesian"}
    # Both differences exceed the source integer range and fit in float64.
    for start, end in [(0, 2**64), (np.int8(-100), np.int8(100))]:
        with citations.collect() as promoted:
            k, jumps = walk.coefficients(
                GRID, replace(dry, start=start, end=end)
            )
        assert jumps is None and k[0] == 0.1
        assert _observed(promoted) == _observed(accepted)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_dry_walk_and_uptake_share_promoted_seconds(device):
    """An int8 clock spanning 200 seconds drives both uptake and a walk."""
    if device != "cpu" and not wp.is_cuda_available():
        pytest.skip("CUDA unavailable")
    start, end = np.int8(-100), np.int8(100)
    wind = UniformFlow((0, 0, 0), 290, 1e5, 0.005)
    frame = wind.interval(
        GRID, start, end, DirectionalMixing((0.001, 0, 0)), device=device
    )
    dry = replace(frame, dry_air_mass=np.ones(2))
    grain = Particle("p", "0", (0.5, 0.5, 0.5), 1e-6, 1000, 1, (1e-15,), 0)
    run = GridRun(
        GridReplay(GRID, [dry], "fixed dry mass"),
        InventoryLayout(("gas",), ("fine",), ("product",)),
        np.array([[1e-6, 1, 1e-15]] * 2),
        releases=[Release(grain, 0)],
        dispersion=ParticleDispersion(1, 200),
        uptake=Uptake("gas", "fine", "product", 0.01),
        device=device,
    )
    with citations.collect() as accepted:
        run.advance()
    assert "coupling.walk.cartesian" in _observed(accepted)
    np.testing.assert_allclose(
        run.snapshot()["state"][:, 0], 1e-6 * np.exp(-2), rtol=4e-15, atol=0
    )


def test_pending_pulse_and_uptake_remain_visible():
    """Neither unsourced calculation should select the finite-bed law."""
    column = Sounding([0, 100], [290, 285], [1e5, 9e4], [0, 0], [5, 5], [0, 0])
    dune = DuneFlow(column, 10, 10, 100)
    state = np.array([[2.0, 2.0, 1.0], [0.0, 0.0, 0.0]])
    zeros = np.zeros_like(state)
    run = GridRun(
        _record(),
        InventoryLayout(("gas",), ("dust",), ("soil",)),
        state,
        uptake=Uptake("gas", "dust", "soil", 1),
        owner="host",
    )
    with citations.collect() as pending:
        dune.pickup(
            0,
            reference_height=1,
            drag_coefficient=0.01,
            threshold=0.52,
            available_mass=0.001,
            pulse_mass=0.5,
        )
        run.advance(HostTransport(0, 0.25, state, zeros, zeros))
    expected = {"coupling.dune.pickup", "coupling.grid.uptake"}
    assert _observed(pending) == expected
    data = pending.cite().data()
    assert expected <= {
        gap["scope"] for gaps in data["unresolved"].values() for gap in gaps
    }
    assert "ParticulaSurfaceEmission" not in data["works"]


def test_pickup_requires_finite_friction_speed():
    """A capped mass can hide overflow in the horizontal speed."""
    wind = [1.5e308, 1.5e308]
    column = Sounding([0, 100], [290, 285], [1e5, 9e4], [0, 0], wind, wind)
    dune = DuneFlow(column, 0, 10, 100)

    def pickup():
        return dune.pickup(
            0,
            reference_height=1,
            drag_coefficient=1e-300,
            threshold=1e200,
            available_mass=1,
            pulse_mass=0.5,
        )

    with np.errstate(over="ignore"):
        baseline = pickup()
        with citations.collect() as run:
            assert pickup() == baseline
    assert "coupling.dune.pickup" not in _observed(run)


def test_source_requires_complete_finite_schedule():
    """Apply the same acceptance boundary to motion, flux and sampled wind."""

    class Inherited(SurfaceEmission):
        pass

    class CustomDiagnostic(SurfaceEmission):
        def _integrate(self, *args):
            super()._integrate(*args)
            self.remaining = self.remaining.astype(object)

    class Rejected(SurfaceEmission):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            raise ValueError("rejected after integration")

    forcing = _record()
    patch = replace(BED, start_threshold=1.5)
    with citations.collect() as accepted:
        _source(forcing, patch, source=Inherited)
    assert _observed(accepted) == {
        "coupling.emission.excess",
        "coupling.emission.hysteresis",
    }
    with citations.collect() as failed:
        with pytest.raises(ValueError, match="after integration"):
            _source(forcing, patch, source=Rejected)
    assert not _observed(failed)
    extreme = UniformFlow((1e155, 0, 0), 290, 1e5, 0.005)
    with citations.collect() as nonfinite:
        with np.errstate(over="ignore"):
            schedule = _source(forcing, patch, flow=extreme, drag=1e-4)
    assert np.isinf(schedule.friction_velocity).all()
    assert not _observed(nonfinite)
    with citations.collect() as custom:
        schedule = _source(forcing, patch, source=CustomDiagnostic)
    assert schedule.remaining.dtype == object
    assert not _observed(custom)
