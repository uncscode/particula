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
from particula.coupling.grid_inventory import InventoryLayout
from particula.coupling.grid_run import GridRun, HostTransport, Release
from particula.coupling.particle_dispersion import ParticleDispersion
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


def _source(forcing, patch=BED, mode="binned", capacity=None):
    return SurfaceEmission(
        forcing,
        WIND,
        [patch],
        [DustClass("dust", 1, 1, 1e-6, 2500, (1,))],
        LAYOUT.materials,
        drag_coefficient=1,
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
    assert not _observed(rejected)
    with citations.collect() as accepted:
        GridRun(live, LAYOUT, [[2, 1], [0, 0]]).advance_interval(frame)
    assert _observed(accepted) == {"coupling.grid.exchange"}
